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
      float4 wv = float4(wf[k], wf[k + 1u], wf[k + 2u], wf[k + 3u]);
      a0 += dot(wv, float4(x0[k], x0[k + 1u], x0[k + 2u], x0[k + 3u]));
      if (rCount > 1u) a1 += dot(wv, float4(x1[k], x1[k + 1u], x1[k + 2u], x1[k + 3u]));
      if (rCount > 2u) a2 += dot(wv, float4(x2[k], x2[k + 1u], x2[k + 2u], x2[k + 3u]));
      if (rCount > 3u) a3 += dot(wv, float4(x3[k], x3[k + 1u], x3[k + 2u], x3[k + 3u]));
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
    // Decode 高速経路: 1 Threadgroup (4 simdgroups) = 8 出力列（各 simdgroup が 2 列並列）
    uint col0 = (tgId.x * 4u + simdId) * 2u;
    if (col0 >= pc.outFeatures) return;
    bool hasCol1 = (col0 + 1u) < pc.outFeatures;
    device const uint8_t* wRow0 = wBytes + pc.wByteOffset + size_t(col0) * size_t(pc.rowByteSize);
    device const uint8_t* wRow1 = hasCol1 ? (wRow0 + pc.rowByteSize) : wRow0;
    device const float* x0 = xData + pc.xOffset + r0 * pc.inFeatures;

    float a0 = 0.0f;
    float a1 = 0.0f;
    if (numBlocks >= 32u) {
      // 大 K (inFeatures >= 1024): 1 block/lane で d ヘッダ読出重複を排除しつつ 2 列で x を共有
      for (uint b = lane; b < numBlocks; b += 32u) {
        device const float* xp = x0 + b * 32u;
        device const uint8_t* blk0 = wRow0 + b * 34u;
        float d0 = read_f16_le(blk0);
        device const int8_t* qs0 = reinterpret_cast<device const int8_t*>(blk0 + 2u);
        float s0 = 0.0f;
        if (hasCol1) {
          device const uint8_t* blk1 = wRow1 + b * 34u;
          float d1 = read_f16_le(blk1);
          device const int8_t* qs1 = reinterpret_cast<device const int8_t*>(blk1 + 2u);
          float s1 = 0.0f;
          for (uint i = 0u; i < 32u; i += 4u) {
            float4 xv = float4(xp[i], xp[i + 1u], xp[i + 2u], xp[i + 3u]);
            s0 += dot(float4(float(qs0[i]), float(qs0[i + 1u]), float(qs0[i + 2u]), float(qs0[i + 3u])), xv);
            s1 += dot(float4(float(qs1[i]), float(qs1[i + 1u]), float(qs1[i + 2u]), float(qs1[i + 3u])), xv);
          }
          a0 = fma(d0, s0, a0);
          a1 = fma(d1, s1, a1);
        } else {
          for (uint i = 0u; i < 32u; i += 4u) {
            float4 xv = float4(xp[i], xp[i + 1u], xp[i + 2u], xp[i + 3u]);
            s0 += dot(float4(float(qs0[i]), float(qs0[i + 1u]), float(qs0[i + 2u]), float(qs0[i + 3u])), xv);
          }
          a0 = fma(d0, s0, a0);
        }
      }
    } else {
      // 小 K (inFeatures < 1024): 4 lanes/block で全 32 レーンを稼働
      uint totalSub = numBlocks * 4u;
      for (uint s = lane; s < totalSub; s += 32u) {
        uint b = s >> 2u;
        uint sub4 = s & 3u;
        uint off = sub4 << 3u;
        device const float* xp = x0 + b * 32u + off;
        float4 xv0 = float4(xp[0], xp[1], xp[2], xp[3]);
        float4 xv1 = float4(xp[4], xp[5], xp[6], xp[7]);

        device const uint8_t* blk0 = wRow0 + b * 34u;
        float d0 = read_f16_le(blk0);
        device const int8_t* qs0 = reinterpret_cast<device const int8_t*>(blk0 + 2u + off);
        float4 q00 = float4(float(qs0[0]), float(qs0[1]), float(qs0[2]), float(qs0[3]));
        float4 q01 = float4(float(qs0[4]), float(qs0[5]), float(qs0[6]), float(qs0[7]));
        a0 = fma(d0, dot(q00, xv0) + dot(q01, xv1), a0);

        if (hasCol1) {
          device const uint8_t* blk1 = wRow1 + b * 34u;
          float d1 = read_f16_le(blk1);
          device const int8_t* qs1 = reinterpret_cast<device const int8_t*>(blk1 + 2u + off);
          float4 q10 = float4(float(qs1[0]), float(qs1[1]), float(qs1[2]), float(qs1[3]));
          float4 q11 = float4(float(qs1[4]), float(qs1[5]), float(qs1[6]), float(qs1[7]));
          a1 = fma(d1, dot(q10, xv0) + dot(q11, xv1), a1);
        }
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

// --- 特殊化 Decode 2-Col/Simdgroup 高速 GEMV (Q4_K / Q5_K / Q6_K) ---
// 1 Threadgroup (4 simdgroups) = 8 出力列、入力 x を 2 出力列で共有しつつ動的分岐ゼロでレジスタ圧を最小化。
kernel void linear_q4_k_decode_f32(
    device const float* xData [[buffer(0)]],
    device const uint8_t* wBytes [[buffer(1)]],
    device float* yData [[buffer(2)]],
    constant LinearParams& pc [[buffer(3)]],
    uint tgX [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint simdId [[simdgroup_index_in_threadgroup]]) {
  uint col0 = (tgX * 4u + simdId) * 2u;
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
      a0 += dot_q4_k_subpair(wRow0 + b * 144u, sp, xp);
      if (hasCol1) a1 += dot_q4_k_subpair(wRow1 + b * 144u, sp, xp);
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
  uint col0 = (tgX * 4u + simdId) * 2u;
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
      a0 += dot_q5_k_subpair(wRow0 + b * 176u, sp, xp);
      if (hasCol1) a1 += dot_q5_k_subpair(wRow1 + b * 176u, sp, xp);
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
  uint col0 = (tgX * 4u + simdId) * 2u;
  if (col0 >= pc.outFeatures) return;
  bool hasCol1 = (col0 + 1u) < pc.outFeatures;
  device const uint8_t* wRow0 = wBytes + pc.wByteOffset + size_t(col0) * size_t(pc.rowByteSize);
  device const uint8_t* wRow1 = hasCol1 ? (wRow0 + pc.rowByteSize) : wRow0;
  device const float* x0 = xData + pc.xOffset;
  uint numBlocks = pc.inFeatures >> 8u;
  float a0 = 0.0f, a1 = 0.0f;
  for (uint b = 0u; b < numBlocks; ++b) {
    device const float* xp = x0 + b * 256u;
    a0 += dot_q6_k_lane(wRow0 + b * 210u, lane, xp);
    if (hasCol1) a1 += dot_q6_k_lane(wRow1 + b * 210u, lane, xp);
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
