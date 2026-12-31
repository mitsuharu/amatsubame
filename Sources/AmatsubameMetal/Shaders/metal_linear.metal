// Dense Linear (GEMV / Multi-Row / Fused Gate+Up+SiLU) Metal compute kernels for Apple Silicon.
// 全 256-elem スーパーブロック（Q4_K / Q5_K / Q6_K / IQ4_XS / IQ2_* / IQ3_*）を 32 レーン協調（8 要素/レーン）で処理し、
// inFeatures = 256 / 512 の小 K でも 100% SIMD 稼働率を達成する。

struct LinearParams {
  uint rows;
  uint outFeatures;
  uint inFeatures;
  uint rowByteSize;
  uint formatCode;
  uint xOffset;       // float element offset
  uint wByteOffset;   // byte offset into weight buffer
  uint yOffset;       // float element offset
};

// --- FP32 / FP16 / BF16 ---
kernel void linear_float_f32(
    device const float* xData [[buffer(0)]],
    device const uint8_t* wBytes [[buffer(1)]],
    device float* yData [[buffer(2)]],
    constant LinearParams& pc [[buffer(3)]],
    uint3 tgId [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint simdId [[simdgroup_index_in_threadgroup]]) {
  uint col = tgId.x * 4u + simdId;
  uint r0 = tgId.y * 4u;
  if (col >= pc.outFeatures || r0 >= pc.rows) return;

  uint rCount = min(4u, pc.rows - r0);
  device const uint8_t* wRow = wBytes + pc.wByteOffset + size_t(col) * size_t(pc.rowByteSize);
  device const float* x0 = xData + pc.xOffset + (r0 + 0u) * pc.inFeatures;
  device const float* x1 = xData + pc.xOffset + (r0 + min(1u, rCount - 1u)) * pc.inFeatures;
  device const float* x2 = xData + pc.xOffset + (r0 + min(2u, rCount - 1u)) * pc.inFeatures;
  device const float* x3 = xData + pc.xOffset + (r0 + min(3u, rCount - 1u)) * pc.inFeatures;

  float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
  if (pc.formatCode == 0u) { // F32
    device const float* wf = reinterpret_cast<device const float*>(wRow);
    uint k4 = pc.inFeatures >> 2u;
    for (uint i = lane; i < k4; i += 32u) {
      uint k = i << 2u;
      float4 wv = float4(*reinterpret_cast<device const packed_float4*>(wf + k));
      a0 += dot(wv, float4(*reinterpret_cast<device const packed_float4*>(x0 + k)));
      if (rCount > 1u) a1 += dot(wv, float4(*reinterpret_cast<device const packed_float4*>(x1 + k)));
      if (rCount > 2u) a2 += dot(wv, float4(*reinterpret_cast<device const packed_float4*>(x2 + k)));
      if (rCount > 3u) a3 += dot(wv, float4(*reinterpret_cast<device const packed_float4*>(x3 + k)));
    }
    for (uint k = (k4 << 2u) + lane; k < pc.inFeatures; k += 32u) {
      float wv = wf[k];
      a0 = fma(wv, x0[k], a0);
      if (rCount > 1u) a1 = fma(wv, x1[k], a1);
      if (rCount > 2u) a2 = fma(wv, x2[k], a2);
      if (rCount > 3u) a3 = fma(wv, x3[k], a3);
    }
  } else if (pc.formatCode == 1u) { // F16
    for (uint k = lane; k < pc.inFeatures; k += 32u) {
      float wv = read_f16_le(wRow + k * 2u);
      a0 = fma(wv, x0[k], a0);
      if (rCount > 1u) a1 = fma(wv, x1[k], a1);
      if (rCount > 2u) a2 = fma(wv, x2[k], a2);
      if (rCount > 3u) a3 = fma(wv, x3[k], a3);
    }
  } else { // BF16
    for (uint k = lane; k < pc.inFeatures; k += 32u) {
      float wv = read_bf16_le(wRow + k * 2u);
      a0 = fma(wv, x0[k], a0);
      if (rCount > 1u) a1 = fma(wv, x1[k], a1);
      if (rCount > 2u) a2 = fma(wv, x2[k], a2);
      if (rCount > 3u) a3 = fma(wv, x3[k], a3);
    }
  }
  a0 = simd_sum(a0);
  if (rCount > 1u) a1 = simd_sum(a1);
  if (rCount > 2u) a2 = simd_sum(a2);
  if (rCount > 3u) a3 = simd_sum(a3);
  if (lane == 0u) {
    yData[pc.yOffset + (r0 + 0u) * pc.outFeatures + col] = a0;
    if (rCount > 1u) yData[pc.yOffset + (r0 + 1u) * pc.outFeatures + col] = a1;
    if (rCount > 2u) yData[pc.yOffset + (r0 + 2u) * pc.outFeatures + col] = a2;
    if (rCount > 3u) yData[pc.yOffset + (r0 + 3u) * pc.outFeatures + col] = a3;
  }
}

// --- Q8_0 (34B / 32 elems): 4 レーン/ブロック（8 要素/レーン）+ Decode 2 列/SIMDgroup ---
// 1 simdgroup が 2 出力列（col0, col1）を同時に計算し、入力 x のロードを 2 列でレジスタ共有する。
kernel void linear_q8_0_f32(
    device const float* xData [[buffer(0)]],
    device const uint8_t* wBytes [[buffer(1)]],
    device float* yData [[buffer(2)]],
    constant LinearParams& pc [[buffer(3)]],
    uint3 tgId [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint simdId [[simdgroup_index_in_threadgroup]]) {
  uint r0 = tgId.y * 4u;
  if (r0 >= pc.rows) return;
  uint rCount = min(4u, pc.rows - r0);
  uint numBlocks = pc.inFeatures >> 5u;

  if (pc.rows == 1u) {
    // Decode 高速経路: 1 Threadgroup (4 simdgroups, 128 threads) = 8 出力列（各 simdgroup が 2 列並列）
    uint col0 = (tgId.x * 4u + simdId) * 2u;
    if (col0 >= pc.outFeatures) return;
    bool hasCol1 = (col0 + 1u) < pc.outFeatures;
    device const uint8_t* wRow0 = wBytes + pc.wByteOffset + size_t(col0) * size_t(pc.rowByteSize);
    device const uint8_t* wRow1 = hasCol1 ? (wRow0 + pc.rowByteSize) : wRow0;
    device const float* x0 = xData + pc.xOffset + r0 * pc.inFeatures;

    float a0 = 0.0f;
    float a1 = 0.0f;
    // 4 lanes/block（8 contiguous blocks = 272B ≈ 5 cache lines/SG で 1 block/lane 比 3.4× 高コアレス）
    // + 2B 整列 packed_ushort4 (8B 一括ロード) + float4 内積で 2 列を共有 x 計算。
    uint totalSub = numBlocks * 4u;
    for (uint s = lane; s < totalSub; s += 32u) {
      uint b = s >> 2u;
      uint off = (s & 3u) << 3u;
      device const float* xp = x0 + (b << 5u) + off;
      float4 xv0 = *reinterpret_cast<device const float4*>(xp);
      float4 xv1 = *reinterpret_cast<device const float4*>(xp + 4u);

      device const uint8_t* blk0 = wRow0 + b * 34u;
      float d0 = read_f16_le(blk0);
      ushort4 r0 = *reinterpret_cast<device const packed_ushort4*>(blk0 + 2u + off);
      a0 = fma(d0, dot(float4(as_type<char4>(r0.xy)), xv0) + dot(float4(as_type<char4>(r0.zw)), xv1), a0);

      if (hasCol1) {
        device const uint8_t* blk1 = wRow1 + b * 34u;
        float d1 = read_f16_le(blk1);
        ushort4 r1 = *reinterpret_cast<device const packed_ushort4*>(blk1 + 2u + off);
        a1 = fma(d1, dot(float4(as_type<char4>(r1.xy)), xv0) + dot(float4(as_type<char4>(r1.zw)), xv1), a1);
      }
    }
    a0 = simd_sum(a0);
    if (hasCol1) a1 = simd_sum(a1);
    if (lane == 0u) {
      yData[pc.yOffset + r0 * pc.outFeatures + col0] = a0;
      if (hasCol1) yData[pc.yOffset + r0 * pc.outFeatures + col0 + 1u] = a1;
    }
    return;
  }

  // Multi-row (MTP seqLen = 2..4 / fallback): 1 simdgroup = 1 出力列, 4 レーン/ブロック
  uint col = tgId.x * 4u + simdId;
  if (col >= pc.outFeatures) return;
  device const uint8_t* wRow = wBytes + pc.wByteOffset + size_t(col) * size_t(pc.rowByteSize);
  device const float* x0 = xData + pc.xOffset + (r0 + 0u) * pc.inFeatures;
  device const float* x1 = xData + pc.xOffset + (r0 + min(1u, rCount - 1u)) * pc.inFeatures;
  device const float* x2 = xData + pc.xOffset + (r0 + min(2u, rCount - 1u)) * pc.inFeatures;
  device const float* x3 = xData + pc.xOffset + (r0 + min(3u, rCount - 1u)) * pc.inFeatures;

  float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
  uint totalSub = numBlocks * 4u;
  for (uint s = lane; s < totalSub; s += 32u) {
    uint b = s >> 2u;
    uint sub4 = s & 3u;
    uint off = sub4 << 3u;
    uint kOff = b * 32u + off;
    device const uint8_t* blk = wRow + b * 34u;
    float d = read_f16_le(blk);
    device const int8_t* qs = reinterpret_cast<device const int8_t*>(blk + 2u + off);
    float4 q0 = float4(float(qs[0]), float(qs[1]), float(qs[2]), float(qs[3]));
    float4 q1 = float4(float(qs[4]), float(qs[5]), float(qs[6]), float(qs[7]));
    a0 = fma(d, dot(q0, float4(x0[kOff], x0[kOff+1u], x0[kOff+2u], x0[kOff+3u]))
              + dot(q1, float4(x0[kOff+4u], x0[kOff+5u], x0[kOff+6u], x0[kOff+7u])), a0);
    if (rCount > 1u) {
      a1 = fma(d, dot(q0, float4(x1[kOff], x1[kOff+1u], x1[kOff+2u], x1[kOff+3u]))
                + dot(q1, float4(x1[kOff+4u], x1[kOff+5u], x1[kOff+6u], x1[kOff+7u])), a1);
    }
    if (rCount > 2u) {
      a2 = fma(d, dot(q0, float4(x2[kOff], x2[kOff+1u], x2[kOff+2u], x2[kOff+3u]))
                + dot(q1, float4(x2[kOff+4u], x2[kOff+5u], x2[kOff+6u], x2[kOff+7u])), a2);
    }
    if (rCount > 3u) {
      a3 = fma(d, dot(q0, float4(x3[kOff], x3[kOff+1u], x3[kOff+2u], x3[kOff+3u]))
                + dot(q1, float4(x3[kOff+4u], x3[kOff+5u], x3[kOff+6u], x3[kOff+7u])), a3);
    }
  }
  a0 = simd_sum(a0);
  if (rCount > 1u) a1 = simd_sum(a1);
  if (rCount > 2u) a2 = simd_sum(a2);
  if (rCount > 3u) a3 = simd_sum(a3);
  if (lane == 0u) {
    yData[pc.yOffset + (r0 + 0u) * pc.outFeatures + col] = a0;
    if (rCount > 1u) yData[pc.yOffset + (r0 + 1u) * pc.outFeatures + col] = a1;
    if (rCount > 2u) yData[pc.yOffset + (r0 + 2u) * pc.outFeatures + col] = a2;
    if (rCount > 3u) yData[pc.yOffset + (r0 + 3u) * pc.outFeatures + col] = a3;
  }
}

// --- K-Quant / IQ / FP4 32-Lane-Per-Superblock GEMV / Multi-Row ---
kernel void linear_quant_f32(
    device const float* xData [[buffer(0)]],
    device const uint8_t* wBytes [[buffer(1)]],
    device float* yData [[buffer(2)]],
    device const uint32_t* iqGrid [[buffer(3)]],
    constant LinearParams& pc [[buffer(4)]],
    uint3 tgId [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint simdId [[simdgroup_index_in_threadgroup]]) {
  uint col = tgId.x * 4u + simdId;
  uint r0 = tgId.y * 4u;
  if (col >= pc.outFeatures || r0 >= pc.rows) return;

  uint rCount = min(4u, pc.rows - r0);
  device const uint8_t* wRow = wBytes + pc.wByteOffset + size_t(col) * size_t(pc.rowByteSize);
  device const float* xBase[4];
  for (uint r = 0u; r < 4u; ++r) {
    xBase[r] = xData + pc.xOffset + (r0 + min(r, rCount - 1u)) * pc.inFeatures;
  }

  float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  uint fmt = pc.formatCode;

  if (fmt == 4u) { // Q4_K (適応分割: 大 K は 1 subpair/lane でヘッダ重複排除、小 K は 32 lanes/blk)
    uint numBlocks = pc.inFeatures >> 8u;
    if (numBlocks >= 8u) {
      uint totalSub = numBlocks * 4u;
      for (uint s = lane; s < totalSub; s += 32u) {
        uint b = s >> 2u; uint sp = s & 3u;
        device const uint8_t* blk = wRow + b * 144u;
        uint kOff = b * 256u + sp * 64u;
        for (uint r = 0u; r < rCount; ++r) {
          acc[r] += dot_q4_k_subpair(blk, sp, xBase[r] + kOff);
        }
      }
    } else {
      for (uint b = 0u; b < numBlocks; ++b) {
        device const uint8_t* blk = wRow + b * 144u;
        uint kOff = b * 256u;
        for (uint r = 0u; r < rCount; ++r) {
          acc[r] += dot_q4_k_lane(blk, lane, xBase[r] + kOff);
        }
      }
    }
  } else if (fmt == 5u) { // Q5_K (適応分割)
    uint numBlocks = pc.inFeatures >> 8u;
    if (numBlocks >= 8u) {
      uint totalSub = numBlocks * 4u;
      for (uint s = lane; s < totalSub; s += 32u) {
        uint b = s >> 2u; uint sp = s & 3u;
        device const uint8_t* blk = wRow + b * 176u;
        uint kOff = b * 256u + sp * 64u;
        for (uint r = 0u; r < rCount; ++r) {
          acc[r] += dot_q5_k_subpair(blk, sp, xBase[r] + kOff);
        }
      }
    } else {
      for (uint b = 0u; b < numBlocks; ++b) {
        device const uint8_t* blk = wRow + b * 176u;
        uint kOff = b * 256u;
        for (uint r = 0u; r < rCount; ++r) {
          acc[r] += dot_q5_k_lane(blk, lane, xBase[r] + kOff);
        }
      }
    }
  } else if (fmt == 6u) { // Q6_K (32 lanes/superblock)
    uint numBlocks = pc.inFeatures >> 8u;
    for (uint b = 0u; b < numBlocks; ++b) {
      device const uint8_t* blk = wRow + b * 210u;
      uint kOff = b * 256u;
      for (uint r = 0u; r < rCount; ++r) {
        acc[r] += dot_q6_k_lane(blk, lane, xBase[r] + kOff);
      }
    }
  } else if (fmt == 7u) { // Q2_K
    uint numBlocks = pc.inFeatures >> 8u;
    for (uint b = lane; b < numBlocks; b += 32u) {
      device const uint8_t* blk = wRow + b * 84u;
      for (uint r = 0u; r < rCount; ++r) {
        acc[r] += dot_q2_k_block(blk, xBase[r] + b * 256u);
      }
    }
  } else if (fmt == 8u) { // Q3_K
    uint numBlocks = pc.inFeatures >> 8u;
    for (uint b = lane; b < numBlocks; b += 32u) {
      device const uint8_t* blk = wRow + b * 110u;
      for (uint r = 0u; r < rCount; ++r) {
        acc[r] += dot_q3_k_block(blk, xBase[r] + b * 256u);
      }
    }
  } else if (fmt == 9u) { // IQ4_NL (32 elems/blk)
    uint numBlocks = pc.inFeatures >> 5u;
    for (uint b = lane; b < numBlocks; b += 32u) {
      device const uint8_t* blk = wRow + b * 18u;
      for (uint r = 0u; r < rCount; ++r) {
        acc[r] += dot_iq4_nl_block(blk, xBase[r] + b * 32u);
      }
    }
  } else if (fmt == 10u) { // IQ4_XS (32 lanes/superblock)
    uint numBlocks = pc.inFeatures >> 8u;
    for (uint b = 0u; b < numBlocks; ++b) {
      device const uint8_t* blk = wRow + b * 136u;
      uint kOff = b * 256u;
      for (uint r = 0u; r < rCount; ++r) {
        acc[r] += dot_iq4_xs_lane(blk, lane, xBase[r] + kOff);
      }
    }
  } else if (fmt == 11u) { // IQ2_XXS (32 lanes/superblock)
    uint numBlocks = pc.inFeatures >> 8u;
    for (uint b = 0u; b < numBlocks; ++b) {
      device const uint8_t* blk = wRow + b * 66u;
      uint kOff = b * 256u;
      for (uint r = 0u; r < rCount; ++r) {
        acc[r] += dot_iq2_xxs_lane(blk, lane, xBase[r] + kOff, iqGrid);
      }
    }
  } else if (fmt == 12u) { // IQ2_XS (32 lanes/superblock)
    uint numBlocks = pc.inFeatures >> 8u;
    for (uint b = 0u; b < numBlocks; ++b) {
      device const uint8_t* blk = wRow + b * 74u;
      uint kOff = b * 256u;
      for (uint r = 0u; r < rCount; ++r) {
        acc[r] += dot_iq2_xs_lane(blk, lane, xBase[r] + kOff, iqGrid);
      }
    }
  } else if (fmt == 13u) { // IQ2_S (32 lanes/superblock)
    uint numBlocks = pc.inFeatures >> 8u;
    for (uint b = 0u; b < numBlocks; ++b) {
      device const uint8_t* blk = wRow + b * 82u;
      uint kOff = b * 256u;
      for (uint r = 0u; r < rCount; ++r) {
        acc[r] += dot_iq2_s_lane(blk, lane, xBase[r] + kOff, iqGrid);
      }
    }
  } else if (fmt == 14u) { // IQ3_XXS (32 lanes/superblock)
    uint numBlocks = pc.inFeatures >> 8u;
    for (uint b = 0u; b < numBlocks; ++b) {
      device const uint8_t* blk = wRow + b * 98u;
      uint kOff = b * 256u;
      for (uint r = 0u; r < rCount; ++r) {
        acc[r] += dot_iq3_xxs_lane(blk, lane, xBase[r] + kOff, iqGrid);
      }
    }
  } else if (fmt == 15u) { // IQ3_S (32 lanes/superblock)
    uint numBlocks = pc.inFeatures >> 8u;
    for (uint b = 0u; b < numBlocks; ++b) {
      device const uint8_t* blk = wRow + b * 110u;
      uint kOff = b * 256u;
      for (uint r = 0u; r < rCount; ++r) {
        acc[r] += dot_iq3_s_lane(blk, lane, xBase[r] + kOff, iqGrid);
      }
    }
  } else if (fmt == 16u) { // MXFP4
    uint numBlocks = pc.inFeatures >> 5u;
    for (uint b = lane; b < numBlocks; b += 32u) {
      device const uint8_t* blk = wRow + b * 17u;
      for (uint r = 0u; r < rCount; ++r) {
        acc[r] += dot_mxfp4_block(blk, xBase[r] + b * 32u);
      }
    }
  } else if (fmt == 17u) { // NVFP4
    uint numBlocks = pc.inFeatures >> 6u;
    for (uint b = lane; b < numBlocks; b += 32u) {
      device const uint8_t* blk = wRow + b * 36u;
      for (uint r = 0u; r < rCount; ++r) {
        acc[r] += dot_nvfp4_block(blk, xBase[r] + b * 64u);
      }
    }
  }

  for (uint r = 0u; r < rCount; ++r) {
    float total = simd_sum(acc[r]);
    if (lane == 0u) {
      yData[pc.yOffset + (r0 + r) * pc.outFeatures + col] = total;
    }
  }
}

// --- 特殊化 Decode 4-Col/Simdgroup 高速 GEMV (Q8_0 / Q4_K / Q5_K / Q6_K / F32) ---
// 1 Threadgroup (4 simdgroups) = 16 出力列（大 outFeatures 時）。
// 入力ベクトル x を 4 列でレジスタ共有し、メモリレベル並列性（MLP）で M5 DRAM 帯域を飽和させる。

// Decode 特化 BF16 2-Col/Simdgroup ベクトル化 GEMV (64 threads = 2 SGs = 4 cols/TG):
// 8B ushort4 一括ロード + float4 x 共有で PLE / Engram / Attention BF16 射影 (12×/tok) を ~3× 高速化する。
kernel void linear_bf16_decode_f32(
    device const float* xData [[buffer(0)]],
    device const uint8_t* wBytes [[buffer(1)]],
    device float* yData [[buffer(2)]],
    constant LinearParams& pc [[buffer(3)]],
    uint tgX [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint simdId [[simdgroup_index_in_threadgroup]]) {
  uint col0 = (tgX * 2u + simdId) * 2u;
  if (col0 >= pc.outFeatures) return;
  bool hasCol1 = (col0 + 1u) < pc.outFeatures;
  device const uint8_t* w0 = wBytes + pc.wByteOffset + size_t(col0) * size_t(pc.rowByteSize);
  device const uint8_t* w1 = hasCol1 ? (w0 + pc.rowByteSize) : w0;
  device const float* x0 = xData + pc.xOffset;
  float a0 = 0.0f, a1 = 0.0f;
  uint k4 = pc.inFeatures >> 2u;
  for (uint i = lane; i < k4; i += 32u) {
    uint k = i << 2u;
    float4 xv = *reinterpret_cast<device const float4*>(x0 + k);
    ushort4 b0 = *reinterpret_cast<device const packed_ushort4*>(w0 + k * 2u);
    a0 += dot(as_type<float4>(uint4(b0) << 16u), xv);
    if (hasCol1) {
      ushort4 b1 = *reinterpret_cast<device const packed_ushort4*>(w1 + k * 2u);
      a1 += dot(as_type<float4>(uint4(b1) << 16u), xv);
    }
  }
  for (uint k = (k4 << 2u) + lane; k < pc.inFeatures; k += 32u) {
    float xv = x0[k];
    a0 = fma(read_bf16_le(w0 + k * 2u), xv, a0);
    if (hasCol1) a1 = fma(read_bf16_le(w1 + k * 2u), xv, a1);
  }
  a0 = simd_sum(a0);
  if (hasCol1) a1 = simd_sum(a1);
  if (lane == 0u) {
    yData[pc.yOffset + col0] = a0;
    if (hasCol1) yData[pc.yOffset + col0 + 1u] = a1;
  }
}

// 細長高 K (outFeatures <= 512, inFeatures >= 4096: hc_down [260x8192] 等) 向け 2 列/SG (1 SG = 32 threads/TG):
// 130 TG を維持して M5 10 コアのウェーブテールを解消しつつ、x (32 KiB) 読出を半減・2 列 MLP で帯域を飽和させる。
// Decode 専用 Q8_0 (rows == 1): 64 threads = 2 SGs × 2 cols/SG = 4 cols/TG, 4 lanes/block (8 elems/lane)
// (linear_q4_k_decode_f32 / linear_q5_k_decode_f32 と同一構成: 2× 多い TG・5 cache lines/SG 高コアレス・ゼロレジスタスピル)。
kernel void linear_q8_0_decode_f32(
    device const float* xData [[buffer(0)]],
    device const uint8_t* wBytes [[buffer(1)]],
    device float* yData [[buffer(2)]],
    constant LinearParams& pc [[buffer(3)]],
    uint tgX [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint simdId [[simdgroup_index_in_threadgroup]]) {
  uint col0 = (tgX * 2u + simdId) * 2u;
  if (col0 >= pc.outFeatures) return;
  bool hasCol1 = (col0 + 1u) < pc.outFeatures;
  device const uint8_t* wRow0 = wBytes + pc.wByteOffset + size_t(col0) * size_t(pc.rowByteSize);
  device const uint8_t* wRow1 = hasCol1 ? (wRow0 + pc.rowByteSize) : wRow0;
  device const float* x0 = xData + pc.xOffset;
  uint totalSub = (pc.inFeatures >> 5u) * 4u;
  float a0 = 0.0f, a1 = 0.0f;
  if (hasCol1) {
    for (uint s = lane; s < totalSub; s += 32u) {
      uint b = s >> 2u;
      uint off = (s & 3u) << 3u;
      device const float* xp = x0 + (b << 5u) + off;
      float4 xv0 = *reinterpret_cast<device const float4*>(xp);
      float4 xv1 = *reinterpret_cast<device const float4*>(xp + 4u);
      uint bo = b * 34u;
      ushort4 r0 = *reinterpret_cast<device const packed_ushort4*>(wRow0 + bo + 2u + off);
      a0 = fma(read_f16_le(wRow0 + bo), dot(float4(as_type<char4>(r0.xy)), xv0) + dot(float4(as_type<char4>(r0.zw)), xv1), a0);
      ushort4 r1 = *reinterpret_cast<device const packed_ushort4*>(wRow1 + bo + 2u + off);
      a1 = fma(read_f16_le(wRow1 + bo), dot(float4(as_type<char4>(r1.xy)), xv0) + dot(float4(as_type<char4>(r1.zw)), xv1), a1);
    }
    a0 = simd_sum(a0);
    a1 = simd_sum(a1);
    if (lane == 0u) {
      yData[pc.yOffset + col0] = a0;
      yData[pc.yOffset + col0 + 1u] = a1;
    }
  } else {
    for (uint s = lane; s < totalSub; s += 32u) {
      uint b = s >> 2u;
      uint off = (s & 3u) << 3u;
      device const float* xp = x0 + (b << 5u) + off;
      float4 xv0 = *reinterpret_cast<device const float4*>(xp);
      float4 xv1 = *reinterpret_cast<device const float4*>(xp + 4u);
      uint bo = b * 34u;
      ushort4 r0 = *reinterpret_cast<device const packed_ushort4*>(wRow0 + bo + 2u + off);
      a0 = fma(read_f16_le(wRow0 + bo), dot(float4(as_type<char4>(r0.xy)), xv0) + dot(float4(as_type<char4>(r0.zw)), xv1), a0);
    }
    a0 = simd_sum(a0);
    if (lane == 0u) yData[pc.yOffset + col0] = a0;
  }
}

// 狭幅・長 K Decode 専用 Q8_0 (hc_down [260x8192]):
// 130 TGs × 128 threads (4 SGs が K 方向を協調分割 = 520 SGs = 52 SGs/core) + 2 lanes/block (16B/lane)。
kernel void linear_q8_0_decode_1col_f32(
    device const float* xData [[buffer(0)]],
    device const uint8_t* wBytes [[buffer(1)]],
    device float* yData [[buffer(2)]],
    constant LinearParams& pc [[buffer(3)]],
    uint tgX [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint simdId [[simdgroup_index_in_threadgroup]]) {
  uint col0 = tgX * 2u;
  if (col0 >= pc.outFeatures) return;
  bool hasCol1 = (col0 + 1u) < pc.outFeatures;
  device const uint8_t* wRow0 = wBytes + pc.wByteOffset + size_t(col0) * size_t(pc.rowByteSize);
  device const uint8_t* wRow1 = hasCol1 ? (wRow0 + pc.rowByteSize) : wRow0;
  device const float* x0 = xData + pc.xOffset;
  uint totalHalf = (pc.inFeatures >> 5u) * 2u;
  float a0 = 0.0f, a1 = 0.0f;
  if (hasCol1) {
    for (uint h = tid; h < totalHalf; h += 128u) {
      uint b = h >> 1u;
      uint off = (h & 1u) << 4u;
      device const float* xp = x0 + (b << 5u) + off;
      uint blkOff = b * 34u;
      uint qo = blkOff + 2u + off;
      float4 xv0 = *reinterpret_cast<device const float4*>(xp);
      float4 xv1 = *reinterpret_cast<device const float4*>(xp + 4u);
      ushort4 r0a = *reinterpret_cast<device const packed_ushort4*>(wRow0 + qo);
      ushort4 r1a = *reinterpret_cast<device const packed_ushort4*>(wRow1 + qo);
      float s0 = dot(float4(as_type<char4>(r0a.xy)), xv0) + dot(float4(as_type<char4>(r0a.zw)), xv1);
      float s1 = dot(float4(as_type<char4>(r1a.xy)), xv0) + dot(float4(as_type<char4>(r1a.zw)), xv1);
      float4 xv2 = *reinterpret_cast<device const float4*>(xp + 8u);
      float4 xv3 = *reinterpret_cast<device const float4*>(xp + 12u);
      ushort4 r0b = *reinterpret_cast<device const packed_ushort4*>(wRow0 + qo + 8u);
      ushort4 r1b = *reinterpret_cast<device const packed_ushort4*>(wRow1 + qo + 8u);
      s0 += dot(float4(as_type<char4>(r0b.xy)), xv2) + dot(float4(as_type<char4>(r0b.zw)), xv3);
      s1 += dot(float4(as_type<char4>(r1b.xy)), xv2) + dot(float4(as_type<char4>(r1b.zw)), xv3);
      a0 = fma(read_f16_le(wRow0 + blkOff), s0, a0);
      a1 = fma(read_f16_le(wRow1 + blkOff), s1, a1);
    }
  } else {
    for (uint h = tid; h < totalHalf; h += 128u) {
      uint b = h >> 1u;
      uint off = (h & 1u) << 4u;
      device const float* xp = x0 + (b << 5u) + off;
      uint blkOff = b * 34u;
      uint qo = blkOff + 2u + off;
      float4 xv0 = *reinterpret_cast<device const float4*>(xp);
      float4 xv1 = *reinterpret_cast<device const float4*>(xp + 4u);
      ushort4 r0a = *reinterpret_cast<device const packed_ushort4*>(wRow0 + qo);
      float s0 = dot(float4(as_type<char4>(r0a.xy)), xv0) + dot(float4(as_type<char4>(r0a.zw)), xv1);
      float4 xv2 = *reinterpret_cast<device const float4*>(xp + 8u);
      float4 xv3 = *reinterpret_cast<device const float4*>(xp + 12u);
      ushort4 r0b = *reinterpret_cast<device const packed_ushort4*>(wRow0 + qo + 8u);
      s0 += dot(float4(as_type<char4>(r0b.xy)), xv2) + dot(float4(as_type<char4>(r0b.zw)), xv3);
      a0 = fma(read_f16_le(wRow0 + blkOff), s0, a0);
    }
  }
  a0 = simd_sum(a0);
  if (hasCol1) a1 = simd_sum(a1);
  threadgroup float sPart0[4];
  threadgroup float sPart1[4];
  if (lane == 0u) {
    sPart0[simdId] = a0;
    if (hasCol1) sPart1[simdId] = a1;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0u) {
    yData[pc.yOffset + col0] = (sPart0[0] + sPart0[1]) + (sPart0[2] + sPart0[3]);
    if (hasCol1) {
      yData[pc.yOffset + col0 + 1u] = (sPart1[0] + sPart1[1]) + (sPart1[2] + sPart1[3]);
    }
  }
}

kernel void linear_f32_decode_f32(
    device const float* xData [[buffer(0)]],
    device const uint8_t* wBytes [[buffer(1)]],
    device float* yData [[buffer(2)]],
    constant LinearParams& pc [[buffer(3)]],
    uint tgX [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint simdId [[simdgroup_index_in_threadgroup]]) {
  uint col0 = (tgX * 2u + simdId) * 2u;
  if (col0 >= pc.outFeatures) return;
  bool hasCol1 = (col0 + 1u) < pc.outFeatures;
  device const float* w0 = reinterpret_cast<device const float*>(wBytes + pc.wByteOffset + size_t(col0) * size_t(pc.rowByteSize));
  device const float* w1 = hasCol1 ? reinterpret_cast<device const float*>(wBytes + pc.wByteOffset + size_t(col0 + 1u) * size_t(pc.rowByteSize)) : w0;
  device const float* x0 = xData + pc.xOffset;
  float a0 = 0.0f, a1 = 0.0f;
  uint k4 = pc.inFeatures >> 2u;
  for (uint i = lane; i < k4; i += 32u) {
    uint k = i << 2u;
    float4 xv = float4(*reinterpret_cast<device const packed_float4*>(x0 + k));
    a0 += dot(float4(*reinterpret_cast<device const packed_float4*>(w0 + k)), xv);
    if (hasCol1) a1 += dot(float4(*reinterpret_cast<device const packed_float4*>(w1 + k)), xv);
  }
  for (uint k = (k4 << 2u) + lane; k < pc.inFeatures; k += 32u) {
    float xv = x0[k];
    a0 = fma(w0[k], xv, a0);
    if (hasCol1) a1 = fma(w1[k], xv, a1);
  }
  a0 = simd_sum(a0);
  if (hasCol1) a1 = simd_sum(a1);
  if (lane == 0u) {
    yData[pc.yOffset + col0] = a0;
    if (hasCol1) yData[pc.yOffset + col0 + 1u] = a1;
  }
}

// Fused Decode F32 Router ([256x2048]) + Shared Expert Gate ([1x2048]) (64 threads = 2 SGs = 4 cols/TG):
// 最終 TG (tgX == routerGridX) の simdId == 0 で sharedExpertGate を並列実行し、40 回の 1-TG ディスパッチを完全排除。
struct LinearF32DualParams {
  uint outFeatures;
  uint inFeatures;
  uint routerGridX;
  uint xOffset;
  uint w0ByteOffset;
  uint w1ByteOffset;
  uint y0Offset;
  uint y1Offset;
};

kernel void linear_f32_decode_router_sgate_f32(
    device const float* xData [[buffer(0)]],
    device const uint8_t* w0Bytes [[buffer(1)]],
    device const uint8_t* w1Bytes [[buffer(2)]],
    device float* y0Data [[buffer(3)]],
    device float* y1Data [[buffer(4)]],
    constant LinearF32DualParams& pc [[buffer(5)]],
    uint tgX [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint simdId [[simdgroup_index_in_threadgroup]]) {
  device const float* x0 = xData + pc.xOffset;
  uint k4 = pc.inFeatures >> 2u;
  if (tgX == pc.routerGridX) {
    if (simdId != 0u) return;
    device const float* ws = reinterpret_cast<device const float*>(w1Bytes + pc.w1ByteOffset);
    float acc = 0.0f;
    for (uint i = lane; i < k4; i += 32u) {
      uint k = i << 2u;
      acc += dot(*reinterpret_cast<device const float4*>(ws + k), *reinterpret_cast<device const float4*>(x0 + k));
    }
    for (uint k = (k4 << 2u) + lane; k < pc.inFeatures; k += 32u) {
      acc = fma(ws[k], x0[k], acc);
    }
    acc = simd_sum(acc);
    if (lane == 0u) y1Data[pc.y1Offset] = acc;
    return;
  }
  uint col0 = (tgX * 2u + simdId) * 2u;
  if (col0 >= pc.outFeatures) return;
  bool hasCol1 = (col0 + 1u) < pc.outFeatures;
  size_t rowBytes = size_t(pc.inFeatures) * 4u;
  device const float* w0 = reinterpret_cast<device const float*>(w0Bytes + pc.w0ByteOffset + size_t(col0) * rowBytes);
  device const float* w1 = hasCol1 ? reinterpret_cast<device const float*>(w0Bytes + pc.w0ByteOffset + size_t(col0 + 1u) * rowBytes) : w0;
  float a0 = 0.0f, a1 = 0.0f;
  if (hasCol1 && (k4 & 63u) == 0u) {
    for (uint i = lane; i < k4; i += 64u) {
      uint k0 = i << 2u;
      uint k1 = (i + 32u) << 2u;
      float4 xv0 = *reinterpret_cast<device const float4*>(x0 + k0);
      float4 xv1 = *reinterpret_cast<device const float4*>(x0 + k1);
      float4 w00 = *reinterpret_cast<device const float4*>(w0 + k0);
      float4 w10 = *reinterpret_cast<device const float4*>(w1 + k0);
      float4 w01 = *reinterpret_cast<device const float4*>(w0 + k1);
      float4 w11 = *reinterpret_cast<device const float4*>(w1 + k1);
      a0 += dot(w00, xv0) + dot(w01, xv1);
      a1 += dot(w10, xv0) + dot(w11, xv1);
    }
  } else {
    for (uint i = lane; i < k4; i += 32u) {
      uint k = i << 2u;
      float4 xv = *reinterpret_cast<device const float4*>(x0 + k);
      a0 += dot(*reinterpret_cast<device const float4*>(w0 + k), xv);
      if (hasCol1) a1 += dot(*reinterpret_cast<device const float4*>(w1 + k), xv);
    }
  }
  for (uint k = (k4 << 2u) + lane; k < pc.inFeatures; k += 32u) {
    float xv = x0[k];
    a0 = fma(w0[k], xv, a0);
    if (hasCol1) a1 = fma(w1[k], xv, a1);
  }
  a0 = simd_sum(a0);
  if (hasCol1) a1 = simd_sum(a1);
  if (lane == 0u) {
    y0Data[pc.y0Offset + col0] = a0;
    if (hasCol1) y0Data[pc.y0Offset + col0 + 1u] = a1;
  }
}

kernel void linear_q8_0_decode4_f32(
    device const float* xData [[buffer(0)]],
    device const uint8_t* wBytes [[buffer(1)]],
    device float* yData [[buffer(2)]],
    constant LinearParams& pc [[buffer(3)]],
    uint tgX [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint simdId [[simdgroup_index_in_threadgroup]]) {
  uint col0 = (tgX * 2u + simdId) * 4u;
  if (col0 >= pc.outFeatures) return;
  uint nCols = min(4u, pc.outFeatures - col0);
  device const uint8_t* w0 = wBytes + pc.wByteOffset + size_t(col0) * size_t(pc.rowByteSize);
  device const uint8_t* w1 = (nCols > 1u) ? (w0 + pc.rowByteSize) : w0;
  device const uint8_t* w2 = (nCols > 2u) ? (w1 + pc.rowByteSize) : w0;
  device const uint8_t* w3 = (nCols > 3u) ? (w2 + pc.rowByteSize) : w0;
  device const float* x0 = xData + pc.xOffset;
  uint numBlocks = pc.inFeatures >> 5u;
  float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
  for (uint b = lane; b < numBlocks; b += 32u) {
    device const float* xp = x0 + b * 32u;
    uint bo = b * 34u;
    float d0 = read_f16_le(w0 + bo);
    float d1 = read_f16_le(w1 + bo);
    float d2 = read_f16_le(w2 + bo);
    float d3 = read_f16_le(w3 + bo);
    device const uint8_t* q0 = w0 + bo + 2u;
    device const uint8_t* q1 = w1 + bo + 2u;
    device const uint8_t* q2 = w2 + bo + 2u;
    device const uint8_t* q3 = w3 + bo + 2u;
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    for (uint i = 0u; i < 32u; i += 4u) {
      float4 xv = float4(*reinterpret_cast<device const packed_float4*>(xp + i));
      s0 += dot(float4(char4(*reinterpret_cast<device const packed_char4*>(q0 + i))), xv);
      s1 += dot(float4(char4(*reinterpret_cast<device const packed_char4*>(q1 + i))), xv);
      s2 += dot(float4(char4(*reinterpret_cast<device const packed_char4*>(q2 + i))), xv);
      s3 += dot(float4(char4(*reinterpret_cast<device const packed_char4*>(q3 + i))), xv);
    }
    a0 = fma(d0, s0, a0);
    a1 = fma(d1, s1, a1);
    a2 = fma(d2, s2, a2);
    a3 = fma(d3, s3, a3);
  }
  a0 = simd_sum(a0);
  if (nCols > 1u) a1 = simd_sum(a1);
  if (nCols > 2u) a2 = simd_sum(a2);
  if (nCols > 3u) a3 = simd_sum(a3);
  if (lane == 0u) {
    yData[pc.yOffset + col0 + 0u] = a0;
    if (nCols > 1u) yData[pc.yOffset + col0 + 1u] = a1;
    if (nCols > 2u) yData[pc.yOffset + col0 + 2u] = a2;
    if (nCols > 3u) yData[pc.yOffset + col0 + 3u] = a3;
  }
}

kernel void linear_q4_k_decode4_f32(
    device const float* xData [[buffer(0)]],
    device const uint8_t* wBytes [[buffer(1)]],
    device float* yData [[buffer(2)]],
    constant LinearParams& pc [[buffer(3)]],
    uint tgX [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint simdId [[simdgroup_index_in_threadgroup]]) {
  uint col0 = (tgX * 4u + simdId) * 4u;
  if (col0 >= pc.outFeatures) return;
  uint nCols = min(4u, pc.outFeatures - col0);
  device const uint8_t* w0 = wBytes + pc.wByteOffset + size_t(col0) * size_t(pc.rowByteSize);
  device const uint8_t* w1 = (nCols > 1u) ? (w0 + pc.rowByteSize) : w0;
  device const uint8_t* w2 = (nCols > 2u) ? (w1 + pc.rowByteSize) : w0;
  device const uint8_t* w3 = (nCols > 3u) ? (w2 + pc.rowByteSize) : w0;
  device const float* x0 = xData + pc.xOffset;
  uint numBlocks = pc.inFeatures >> 8u;
  uint totalSub = numBlocks * 4u;
  float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
  for (uint s = lane; s < totalSub; s += 32u) {
    uint b = s >> 2u; uint sp = s & 3u;
    device const float* xp = x0 + b * 256u + sp * 64u;
    uint bo = b * 144u;
    device const uint8_t* b0 = w0 + bo;
    device const uint8_t* b1 = w1 + bo;
    device const uint8_t* b2 = w2 + bo;
    device const uint8_t* b3 = w3 + bo;
    uint sc10, m10, sc20, m20, sc11, m11, sc21, m21, sc12, m12, sc22, m22, sc13, m13, sc23, m23;
    get_scale_min_k4(sp * 2u, b0 + 4u, sc10, m10); get_scale_min_k4(sp * 2u + 1u, b0 + 4u, sc20, m20);
    get_scale_min_k4(sp * 2u, b1 + 4u, sc11, m11); get_scale_min_k4(sp * 2u + 1u, b1 + 4u, sc21, m21);
    get_scale_min_k4(sp * 2u, b2 + 4u, sc12, m12); get_scale_min_k4(sp * 2u + 1u, b2 + 4u, sc22, m22);
    get_scale_min_k4(sp * 2u, b3 + 4u, sc13, m13); get_scale_min_k4(sp * 2u + 1u, b3 + 4u, sc23, m23);
    device const uint32_t* q0 = reinterpret_cast<device const uint32_t*>(b0 + 16u + sp * 32u);
    device const uint32_t* q1 = reinterpret_cast<device const uint32_t*>(b1 + 16u + sp * 32u);
    device const uint32_t* q2 = reinterpret_cast<device const uint32_t*>(b2 + 16u + sp * 32u);
    device const uint32_t* q3 = reinterpret_cast<device const uint32_t*>(b3 + 16u + sp * 32u);
    float sq10 = 0.0f, sq20 = 0.0f, sq11 = 0.0f, sq21 = 0.0f;
    float sq12 = 0.0f, sq22 = 0.0f, sq13 = 0.0f, sq23 = 0.0f;
    float sx1 = 0.0f, sx2 = 0.0f;
    for (uint i = 0u; i < 8u; ++i) {
      uint l = i << 2u;
      float4 x1 = float4(*reinterpret_cast<device const packed_float4*>(xp + l));
      float4 x2 = float4(*reinterpret_cast<device const packed_float4*>(xp + 32u + l));
      sx1 += (x1.x + x1.y) + (x1.z + x1.w);
      sx2 += (x2.x + x2.y) + (x2.z + x2.w);
      uint32_t wv0 = q0[i], wv1 = q1[i], wv2 = q2[i], wv3 = q3[i];
      sq10 += dot(float4(float(wv0 & 0x0Fu), float((wv0 >> 8u) & 0x0Fu), float((wv0 >> 16u) & 0x0Fu), float((wv0 >> 24u) & 0x0Fu)), x1);
      sq20 += dot(float4(float((wv0 >> 4u) & 0x0Fu), float((wv0 >> 12u) & 0x0Fu), float((wv0 >> 20u) & 0x0Fu), float((wv0 >> 28u) & 0x0Fu)), x2);
      sq11 += dot(float4(float(wv1 & 0x0Fu), float((wv1 >> 8u) & 0x0Fu), float((wv1 >> 16u) & 0x0Fu), float((wv1 >> 24u) & 0x0Fu)), x1);
      sq21 += dot(float4(float((wv1 >> 4u) & 0x0Fu), float((wv1 >> 12u) & 0x0Fu), float((wv1 >> 20u) & 0x0Fu), float((wv1 >> 28u) & 0x0Fu)), x2);
      sq12 += dot(float4(float(wv2 & 0x0Fu), float((wv2 >> 8u) & 0x0Fu), float((wv2 >> 16u) & 0x0Fu), float((wv2 >> 24u) & 0x0Fu)), x1);
      sq22 += dot(float4(float((wv2 >> 4u) & 0x0Fu), float((wv2 >> 12u) & 0x0Fu), float((wv2 >> 20u) & 0x0Fu), float((wv2 >> 28u) & 0x0Fu)), x2);
      sq13 += dot(float4(float(wv3 & 0x0Fu), float((wv3 >> 8u) & 0x0Fu), float((wv3 >> 16u) & 0x0Fu), float((wv3 >> 24u) & 0x0Fu)), x1);
      sq23 += dot(float4(float((wv3 >> 4u) & 0x0Fu), float((wv3 >> 12u) & 0x0Fu), float((wv3 >> 20u) & 0x0Fu), float((wv3 >> 28u) & 0x0Fu)), x2);
    }
    float d0 = read_f16_le(b0), dm0 = read_f16_le(b0 + 2u);
    float d1 = read_f16_le(b1), dm1 = read_f16_le(b1 + 2u);
    float d2 = read_f16_le(b2), dm2 = read_f16_le(b2 + 2u);
    float d3 = read_f16_le(b3), dm3 = read_f16_le(b3 + 2u);
    a0 += fma(d0 * float(sc10), sq10, -(dm0 * float(m10)) * sx1) + fma(d0 * float(sc20), sq20, -(dm0 * float(m20)) * sx2);
    a1 += fma(d1 * float(sc11), sq11, -(dm1 * float(m11)) * sx1) + fma(d1 * float(sc21), sq21, -(dm1 * float(m21)) * sx2);
    a2 += fma(d2 * float(sc12), sq12, -(dm2 * float(m12)) * sx1) + fma(d2 * float(sc22), sq22, -(dm2 * float(m22)) * sx2);
    a3 += fma(d3 * float(sc13), sq13, -(dm3 * float(m13)) * sx1) + fma(d3 * float(sc23), sq23, -(dm3 * float(m23)) * sx2);
  }
  a0 = simd_sum(a0);
  if (nCols > 1u) a1 = simd_sum(a1);
  if (nCols > 2u) a2 = simd_sum(a2);
  if (nCols > 3u) a3 = simd_sum(a3);
  if (lane == 0u) {
    yData[pc.yOffset + col0 + 0u] = a0;
    if (nCols > 1u) yData[pc.yOffset + col0 + 1u] = a1;
    if (nCols > 2u) yData[pc.yOffset + col0 + 2u] = a2;
    if (nCols > 3u) yData[pc.yOffset + col0 + 3u] = a3;
  }
}

kernel void linear_q5_k_decode4_f32(
    device const float* xData [[buffer(0)]],
    device const uint8_t* wBytes [[buffer(1)]],
    device float* yData [[buffer(2)]],
    constant LinearParams& pc [[buffer(3)]],
    uint tgX [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint simdId [[simdgroup_index_in_threadgroup]]) {
  uint col0 = (tgX * 4u + simdId) * 4u;
  if (col0 >= pc.outFeatures) return;
  uint nCols = min(4u, pc.outFeatures - col0);
  device const uint8_t* w0 = wBytes + pc.wByteOffset + size_t(col0) * size_t(pc.rowByteSize);
  device const uint8_t* w1 = (nCols > 1u) ? (w0 + pc.rowByteSize) : w0;
  device const uint8_t* w2 = (nCols > 2u) ? (w1 + pc.rowByteSize) : w0;
  device const uint8_t* w3 = (nCols > 3u) ? (w2 + pc.rowByteSize) : w0;
  device const float* x0 = xData + pc.xOffset;
  uint numBlocks = pc.inFeatures >> 8u;
  uint totalSub = numBlocks * 4u;
  float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
  for (uint s = lane; s < totalSub; s += 32u) {
    uint b = s >> 2u; uint sp = s & 3u;
    device const float* xp = x0 + b * 256u + sp * 64u;
    uint bo = b * 176u;
    a0 += dot_q5_k_subpair(w0 + bo, sp, xp);
    if (nCols > 1u) a1 += dot_q5_k_subpair(w1 + bo, sp, xp);
    if (nCols > 2u) a2 += dot_q5_k_subpair(w2 + bo, sp, xp);
    if (nCols > 3u) a3 += dot_q5_k_subpair(w3 + bo, sp, xp);
  }
  a0 = simd_sum(a0);
  if (nCols > 1u) a1 = simd_sum(a1);
  if (nCols > 2u) a2 = simd_sum(a2);
  if (nCols > 3u) a3 = simd_sum(a3);
  if (lane == 0u) {
    yData[pc.yOffset + col0 + 0u] = a0;
    if (nCols > 1u) yData[pc.yOffset + col0 + 1u] = a1;
    if (nCols > 2u) yData[pc.yOffset + col0 + 2u] = a2;
    if (nCols > 3u) yData[pc.yOffset + col0 + 3u] = a3;
  }
}

// (dot_q4_k_subpair_2col / dot_q5_k_subpair_2col / dot_q6_k_lane_2col は metal_common.h で共有定義)

kernel void linear_q4_k_decode_f32(
    device const float* xData [[buffer(0)]],
    device const uint8_t* wBytes [[buffer(1)]],
    device float* yData [[buffer(2)]],
    constant LinearParams& pc [[buffer(3)]],
    uint tgX [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint simdId [[simdgroup_index_in_threadgroup]]) {
  uint col0 = (tgX * 2u + simdId) * 2u;
  if (col0 >= pc.outFeatures) return;
  bool hasCol1 = (col0 + 1u) < pc.outFeatures;
  device const uint8_t* wRow0 = wBytes + pc.wByteOffset + size_t(col0) * size_t(pc.rowByteSize);
  device const uint8_t* wRow1 = hasCol1 ? (wRow0 + pc.rowByteSize) : wRow0;
  device const float* x0 = xData + pc.xOffset;
  uint numBlocks = pc.inFeatures >> 8u;
  float a0 = 0.0f, a1 = 0.0f;
  if (numBlocks >= 8u) {
    uint totalSub = numBlocks * 4u;
    for (uint s = lane; s < totalSub; s += 32u) {
      uint b = s >> 2u; uint sp = s & 3u;
      device const float* xp = x0 + b * 256u + sp * 64u;
      if (hasCol1) {
        dot_q4_k_subpair_2col(wRow0 + b * 144u, wRow1 + b * 144u, sp, xp, a0, a1);
      } else {
        a0 += dot_q4_k_subpair(wRow0 + b * 144u, sp, xp);
      }
    }
  } else {
    for (uint b = 0u; b < numBlocks; ++b) {
      device const float* xp = x0 + b * 256u;
      a0 += dot_q4_k_lane(wRow0 + b * 144u, lane, xp);
      if (hasCol1) a1 += dot_q4_k_lane(wRow1 + b * 144u, lane, xp);
    }
  }
  a0 = simd_sum(a0);
  if (hasCol1) a1 = simd_sum(a1);
  if (lane == 0u) {
    yData[pc.yOffset + col0] = a0;
    if (hasCol1) yData[pc.yOffset + col0 + 1u] = a1;
  }
}

kernel void linear_q5_k_decode_f32(
    device const float* xData [[buffer(0)]],
    device const uint8_t* wBytes [[buffer(1)]],
    device float* yData [[buffer(2)]],
    constant LinearParams& pc [[buffer(3)]],
    uint tgX [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint simdId [[simdgroup_index_in_threadgroup]]) {
  uint col0 = (tgX * 2u + simdId) * 2u;
  if (col0 >= pc.outFeatures) return;
  bool hasCol1 = (col0 + 1u) < pc.outFeatures;
  device const uint8_t* wRow0 = wBytes + pc.wByteOffset + size_t(col0) * size_t(pc.rowByteSize);
  device const uint8_t* wRow1 = hasCol1 ? (wRow0 + pc.rowByteSize) : wRow0;
  device const float* x0 = xData + pc.xOffset;
  uint numBlocks = pc.inFeatures >> 8u;
  float a0 = 0.0f, a1 = 0.0f;
  if (numBlocks >= 8u) {
    uint totalSub = numBlocks * 4u;
    for (uint s = lane; s < totalSub; s += 32u) {
      uint b = s >> 2u; uint sp = s & 3u;
      device const float* xp = x0 + b * 256u + sp * 64u;
      if (hasCol1) {
        dot_q5_k_subpair_2col(wRow0 + b * 176u, wRow1 + b * 176u, sp, xp, a0, a1);
      } else {
        a0 += dot_q5_k_subpair(wRow0 + b * 176u, sp, xp);
      }
    }
  } else {
    for (uint b = 0u; b < numBlocks; ++b) {
      device const float* xp = x0 + b * 256u;
      a0 += dot_q5_k_lane(wRow0 + b * 176u, lane, xp);
      if (hasCol1) a1 += dot_q5_k_lane(wRow1 + b * 176u, lane, xp);
    }
  }
  a0 = simd_sum(a0);
  if (hasCol1) a1 = simd_sum(a1);
  if (lane == 0u) {
    yData[pc.yOffset + col0] = a0;
    if (hasCol1) yData[pc.yOffset + col0 + 1u] = a1;
  }
}

kernel void linear_q6_k_decode_f32(
    device const float* xData [[buffer(0)]],
    device const uint8_t* wBytes [[buffer(1)]],
    device float* yData [[buffer(2)]],
    constant LinearParams& pc [[buffer(3)]],
    uint tgX [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint simdId [[simdgroup_index_in_threadgroup]]) {
  uint col0 = (tgX * 2u + simdId) * 2u;
  if (col0 >= pc.outFeatures) return;
  bool hasCol1 = (col0 + 1u) < pc.outFeatures;
  device const uint8_t* wRow0 = wBytes + pc.wByteOffset + size_t(col0) * size_t(pc.rowByteSize);
  device const uint8_t* wRow1 = hasCol1 ? (wRow0 + pc.rowByteSize) : wRow0;
  device const float* x0 = xData + pc.xOffset;
  uint numBlocks = pc.inFeatures >> 8u;
  float a0 = 0.0f, a1 = 0.0f;
  // 32 lanes/block (1 block = 4 cache lines) + half4 内積で高コアレスかつゼロレジスタスピルを実現。
  if (hasCol1) {
    for (uint b = 0u; b < numBlocks; ++b) {
      dot_q6_k_lane_2col(wRow0 + b * 210u, wRow1 + b * 210u, lane, x0 + b * 256u, a0, a1);
    }
  } else {
    for (uint b = 0u; b < numBlocks; ++b) {
      a0 += dot_q6_k_lane(wRow0 + b * 210u, lane, x0 + b * 256u);
    }
  }
  a0 = simd_sum(a0);
  if (hasCol1) a1 = simd_sum(a1);
  if (lane == 0u) {
    yData[pc.yOffset + col0] = a0;
    if (hasCol1) yData[pc.yOffset + col0 + 1u] = a1;
  }
}

// --- Fused Dense Gate + Up + SiLU (Shared Expert Decode / MTP 用) ---
struct DenseGateUpParams {
  uint rows;
  uint outFeatures;
  uint inFeatures;
  uint gateRowByteSize;
  uint upRowByteSize;
  uint gateFormatCode;
  uint upFormatCode;
  uint xOffset;
  uint gateByteOffset;
  uint upByteOffset;
  uint yOffset;
};

template <typename XPtr>
inline float eval_quant_dot_32lane(
    device const uint8_t* wRow,
    XPtr xRow,
    device const uint32_t* iqGrid,
    uint inFeatures,
    uint fmt,
    uint lane) {
  float acc = 0.0f;
  if (fmt == 0u) { // F32
    device const float* wf = reinterpret_cast<device const float*>(wRow);
    for (uint k = lane; k < inFeatures; k += 32u) acc = fma(wf[k], xRow[k], acc);
  } else if (fmt == 1u) { // F16
    for (uint k = lane; k < inFeatures; k += 32u) acc = fma(read_f16_le(wRow + k * 2u), xRow[k], acc);
  } else if (fmt == 2u) { // BF16
    for (uint k = lane; k < inFeatures; k += 32u) acc = fma(read_bf16_le(wRow + k * 2u), xRow[k], acc);
  } else if (fmt == 3u) { // Q8_0 (4 lanes/blk)
    uint totalSub = (inFeatures >> 5u) * 4u;
    for (uint s = lane; s < totalSub; s += 32u) {
      uint b = s >> 2u;
      acc += dot_q8_0_lane4(wRow + b * 34u, s & 3u, xRow + b * 32u);
    }
  } else if (fmt == 4u) { // Q4_K (32 lanes/blk)
    uint numBlocks = inFeatures >> 8u;
    for (uint b = 0u; b < numBlocks; ++b) acc += dot_q4_k_lane(wRow + b * 144u, lane, xRow + b * 256u);
  } else if (fmt == 5u) { // Q5_K (32 lanes/blk)
    uint numBlocks = inFeatures >> 8u;
    for (uint b = 0u; b < numBlocks; ++b) acc += dot_q5_k_lane(wRow + b * 176u, lane, xRow + b * 256u);
  } else if (fmt == 6u) { // Q6_K (32 lanes/blk)
    uint numBlocks = inFeatures >> 8u;
    for (uint b = 0u; b < numBlocks; ++b) acc += dot_q6_k_lane(wRow + b * 210u, lane, xRow + b * 256u);
  } else if (fmt == 7u) { // Q2_K
    uint numBlocks = inFeatures >> 8u;
    for (uint b = lane; b < numBlocks; b += 32u) acc += dot_q2_k_block(wRow + b * 84u, xRow + b * 256u);
  } else if (fmt == 8u) { // Q3_K
    uint numBlocks = inFeatures >> 8u;
    for (uint b = lane; b < numBlocks; b += 32u) acc += dot_q3_k_block(wRow + b * 110u, xRow + b * 256u);
  } else if (fmt == 9u) { // IQ4_NL
    uint numBlocks = inFeatures >> 5u;
    for (uint b = lane; b < numBlocks; b += 32u) acc += dot_iq4_nl_block(wRow + b * 18u, xRow + b * 32u);
  } else if (fmt == 10u) { // IQ4_XS (32 lanes/blk)
    uint numBlocks = inFeatures >> 8u;
    for (uint b = 0u; b < numBlocks; ++b) acc += dot_iq4_xs_lane(wRow + b * 136u, lane, xRow + b * 256u);
  } else if (fmt == 11u) { // IQ2_XXS
    uint numBlocks = inFeatures >> 8u;
    for (uint b = 0u; b < numBlocks; ++b) acc += dot_iq2_xxs_lane(wRow + b * 66u, lane, xRow + b * 256u, iqGrid);
  } else if (fmt == 12u) { // IQ2_XS
    uint numBlocks = inFeatures >> 8u;
    for (uint b = 0u; b < numBlocks; ++b) acc += dot_iq2_xs_lane(wRow + b * 74u, lane, xRow + b * 256u, iqGrid);
  } else if (fmt == 13u) { // IQ2_S
    uint numBlocks = inFeatures >> 8u;
    for (uint b = 0u; b < numBlocks; ++b) acc += dot_iq2_s_lane(wRow + b * 82u, lane, xRow + b * 256u, iqGrid);
  } else if (fmt == 14u) { // IQ3_XXS
    uint numBlocks = inFeatures >> 8u;
    for (uint b = 0u; b < numBlocks; ++b) acc += dot_iq3_xxs_lane(wRow + b * 98u, lane, xRow + b * 256u, iqGrid);
  } else if (fmt == 15u) { // IQ3_S
    uint numBlocks = inFeatures >> 8u;
    for (uint b = 0u; b < numBlocks; ++b) acc += dot_iq3_s_lane(wRow + b * 110u, lane, xRow + b * 256u, iqGrid);
  } else if (fmt == 16u) { // MXFP4
    uint numBlocks = inFeatures >> 5u;
    for (uint b = lane; b < numBlocks; b += 32u) acc += dot_mxfp4_block(wRow + b * 17u, xRow + b * 32u);
  } else if (fmt == 17u) { // NVFP4
    uint numBlocks = inFeatures >> 6u;
    for (uint b = lane; b < numBlocks; b += 32u) acc += dot_nvfp4_block(wRow + b * 36u, xRow + b * 64u);
  }
  return simd_sum(acc);
}

kernel void linear_gate_up_silu_f32(
    device const float* xData [[buffer(0)]],
    device const uint8_t* gateBytes [[buffer(1)]],
    device const uint8_t* upBytes [[buffer(2)]],
    device float* yData [[buffer(3)]],
    device const uint32_t* iqGrid [[buffer(4)]],
    constant DenseGateUpParams& pc [[buffer(5)]],
    uint2 tgId [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint simdId [[simdgroup_index_in_threadgroup]]) {
  uint col = tgId.x * 4u + simdId;
  uint r = tgId.y;
  if (col >= pc.outFeatures || r >= pc.rows) return;
  device const float* xRow = xData + pc.xOffset + size_t(r) * size_t(pc.inFeatures);
  device const uint8_t* gRow = gateBytes + size_t(pc.gateByteOffset) + size_t(col) * size_t(pc.gateRowByteSize);
  device const uint8_t* uRow = upBytes + size_t(pc.upByteOffset) + size_t(col) * size_t(pc.upRowByteSize);
  float g = eval_quant_dot_32lane(gRow, xRow, iqGrid, pc.inFeatures, pc.gateFormatCode, lane);
  float u = eval_quant_dot_32lane(uRow, xRow, iqGrid, pc.inFeatures, pc.upFormatCode, lane);
  if (lane == 0u) {
    yData[pc.yOffset + size_t(r) * size_t(pc.outFeatures) + col] = (g / (1.0f + exp(-g))) * u;
  }
}

// 特殊化 Shared Expert Gate + Up + SiLU (Q8_0 / Q4_K / Q5_K / Q6_K):
// 2 出力列 × (Gate + Up) = 4 重み行を 1 回の x ロードで同時積和し、18 分岐スピルを排除。
template <uint kFmt>
kernel void linear_gate_up_silu_t(
    device const float* xData [[buffer(0)]],
    device const uint8_t* gateBytes [[buffer(1)]],
    device const uint8_t* upBytes [[buffer(2)]],
    device float* yData [[buffer(3)]],
    constant DenseGateUpParams& pc [[buffer(4)]],
    uint2 tgId [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint simdId [[simdgroup_index_in_threadgroup]]) {
  uint col0 = (tgId.x * 4u + simdId) * 2u;
  uint r = tgId.y;
  if (col0 >= pc.outFeatures || r >= pc.rows) return;
  bool hasCol1 = (col0 + 1u) < pc.outFeatures;
  device const float* xRow = xData + pc.xOffset + size_t(r) * size_t(pc.inFeatures);
  device const uint8_t* g0 = gateBytes + size_t(pc.gateByteOffset) + size_t(col0) * size_t(pc.gateRowByteSize);
  device const uint8_t* u0 = upBytes + size_t(pc.upByteOffset) + size_t(col0) * size_t(pc.upRowByteSize);
  device const uint8_t* g1 = hasCol1 ? (g0 + pc.gateRowByteSize) : g0;
  device const uint8_t* u1 = hasCol1 ? (u0 + pc.upRowByteSize) : u0;
  float ag0 = 0.0f, au0 = 0.0f, ag1 = 0.0f, au1 = 0.0f;
  if (kFmt == 3u) { // Q8_0 (4 lanes/block コアレス + packed_ushort4 + float4)
    uint totalSub = (pc.inFeatures >> 5u) * 4u;
    for (uint s = lane; s < totalSub; s += 32u) {
      uint b = s >> 2u;
      uint off = (s & 3u) << 3u;
      device const float* xp = xRow + (b << 5u) + off;
      float4 xv0 = *reinterpret_cast<device const float4*>(xp);
      float4 xv1 = *reinterpret_cast<device const float4*>(xp + 4u);
      uint bo = b * 34u;
      uint qo = bo + 2u + off;
      ushort4 rg0 = *reinterpret_cast<device const packed_ushort4*>(g0 + qo);
      ushort4 ru0 = *reinterpret_cast<device const packed_ushort4*>(u0 + qo);
      ag0 = fma(read_f16_le(g0 + bo), dot(float4(as_type<char4>(rg0.xy)), xv0) + dot(float4(as_type<char4>(rg0.zw)), xv1), ag0);
      au0 = fma(read_f16_le(u0 + bo), dot(float4(as_type<char4>(ru0.xy)), xv0) + dot(float4(as_type<char4>(ru0.zw)), xv1), au0);
      if (hasCol1) {
        ushort4 rg1 = *reinterpret_cast<device const packed_ushort4*>(g1 + qo);
        ushort4 ru1 = *reinterpret_cast<device const packed_ushort4*>(u1 + qo);
        ag1 = fma(read_f16_le(g1 + bo), dot(float4(as_type<char4>(rg1.xy)), xv0) + dot(float4(as_type<char4>(rg1.zw)), xv1), ag1);
        au1 = fma(read_f16_le(u1 + bo), dot(float4(as_type<char4>(ru1.xy)), xv0) + dot(float4(as_type<char4>(ru1.zw)), xv1), au1);
      }
    }
  } else if (kFmt == 4u) { // Q4_K (SWAR uchar4 + 2-row 共有 x)
    uint numBlocks = pc.inFeatures >> 8u;
    if (numBlocks >= 8u) {
      uint totalSub = numBlocks * 4u;
      for (uint s = lane; s < totalSub; s += 32u) {
        uint b = s >> 2u; uint sp = s & 3u;
        device const float* xp = xRow + b * 256u + sp * 64u;
        uint bo = b * 144u;
        dot_q4_k_subpair_2col(g0 + bo, u0 + bo, sp, xp, ag0, au0);
        if (hasCol1) dot_q4_k_subpair_2col(g1 + bo, u1 + bo, sp, xp, ag1, au1);
      }
    } else {
      for (uint b = 0u; b < numBlocks; ++b) {
        device const float* xp = xRow + b * 256u;
        ag0 += dot_q4_k_lane(g0 + b * 144u, lane, xp);
        au0 += dot_q4_k_lane(u0 + b * 144u, lane, xp);
        if (hasCol1) {
          ag1 += dot_q4_k_lane(g1 + b * 144u, lane, xp);
          au1 += dot_q4_k_lane(u1 + b * 144u, lane, xp);
        }
      }
    }
  } else if (kFmt == 5u) { // Q5_K (SWAR uchar4 + 2-row 共有 x)
    uint numBlocks = pc.inFeatures >> 8u;
    if (numBlocks >= 8u) {
      uint totalSub = numBlocks * 4u;
      for (uint s = lane; s < totalSub; s += 32u) {
        uint b = s >> 2u; uint sp = s & 3u;
        device const float* xp = xRow + b * 256u + sp * 64u;
        uint bo = b * 176u;
        dot_q5_k_subpair_2col(g0 + bo, u0 + bo, sp, xp, ag0, au0);
        if (hasCol1) dot_q5_k_subpair_2col(g1 + bo, u1 + bo, sp, xp, ag1, au1);
      }
    } else {
      for (uint b = 0u; b < numBlocks; ++b) {
        device const float* xp = xRow + b * 256u;
        ag0 += dot_q5_k_lane(g0 + b * 176u, lane, xp);
        au0 += dot_q5_k_lane(u0 + b * 176u, lane, xp);
        if (hasCol1) {
          ag1 += dot_q5_k_lane(g1 + b * 176u, lane, xp);
          au1 += dot_q5_k_lane(u1 + b * 176u, lane, xp);
        }
      }
    }
  } else if (kFmt == 6u) { // Q6_K (32 lanes/block + half4 + 2-row 共有 x)
    uint numBlocks = pc.inFeatures >> 8u;
    for (uint b = 0u; b < numBlocks; ++b) {
      device const float* xp = xRow + b * 256u;
      uint bo = b * 210u;
      dot_q6_k_lane_2col(g0 + bo, u0 + bo, lane, xp, ag0, au0);
      if (hasCol1) dot_q6_k_lane_2col(g1 + bo, u1 + bo, lane, xp, ag1, au1);
    }
  }
  ag0 = simd_sum(ag0); au0 = simd_sum(au0);
  if (hasCol1) { ag1 = simd_sum(ag1); au1 = simd_sum(au1); }
  if (lane == 0u) {
    yData[pc.yOffset + size_t(r) * size_t(pc.outFeatures) + col0] = (ag0 / (1.0f + exp(-ag0))) * au0;
    if (hasCol1) {
      yData[pc.yOffset + size_t(r) * size_t(pc.outFeatures) + col0 + 1u] = (ag1 / (1.0f + exp(-ag1))) * au1;
    }
  }
}

#define INSTANTIATE_DENSE_GU(FMT_ID, NAME) \
  template [[host_name(NAME)]] kernel void linear_gate_up_silu_t<FMT_ID>( \
    device const float*, device const uint8_t*, device const uint8_t*, \
    device float*, constant DenseGateUpParams&, uint2, uint, uint);

INSTANTIATE_DENSE_GU(3u, "linear_gu_silu_q8_0")
INSTANTIATE_DENSE_GU(4u, "linear_gu_silu_q4_k")
INSTANTIATE_DENSE_GU(5u, "linear_gu_silu_q5_k")
INSTANTIATE_DENSE_GU(6u, "linear_gu_silu_q6_k")
