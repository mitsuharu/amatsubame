// Dense Linear (GEMV / Multi-Row GEMM) Metal compute kernels for Apple Silicon.
// 1 Threadgroup = 4 simdgroups (128 threads), 1 simdgroup = 1 output column (N),
// 32 lanes stride across K blocks and reduce via hardware `simd_sum`.
// 複数行（Prefill / MTP: rows <= 4 per Z-tile）は重みロードをレジスタ共有して帯域効率を最大化する。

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

// --- Q8_0 (34B / 32 elems): 最頻出密重みフォーマット ---
kernel void linear_q8_0_f32(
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
  uint numBlocks = pc.inFeatures >> 5u;
  device const uint8_t* wRow = wBytes + pc.wByteOffset + size_t(col) * size_t(pc.rowByteSize);
  device const float* x0 = xData + pc.xOffset + (r0 + 0u) * pc.inFeatures;
  device const float* x1 = xData + pc.xOffset + (r0 + min(1u, rCount - 1u)) * pc.inFeatures;
  device const float* x2 = xData + pc.xOffset + (r0 + min(2u, rCount - 1u)) * pc.inFeatures;
  device const float* x3 = xData + pc.xOffset + (r0 + min(3u, rCount - 1u)) * pc.inFeatures;

  float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
  if (rCount == 1u) {
    for (uint b = lane; b < numBlocks; b += 32u) {
      a0 += dot_q8_0_block(wRow + b * 34u, x0 + b * 32u);
    }
    a0 = simd_sum(a0);
    if (lane == 0u) {
      yData[pc.yOffset + r0 * pc.outFeatures + col] = a0;
    }
    return;
  }

  for (uint b = lane; b < numBlocks; b += 32u) {
    device const uint8_t* blk = wRow + b * 34u;
    float d = read_f16_le(blk);
    device const int8_t* qs = reinterpret_cast<device const int8_t*>(blk + 2u);
    uint kBase = b * 32u;
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    for (uint i = 0u; i < 32u; i += 4u) {
      float4 qv = float4(float(qs[i]), float(qs[i + 1u]), float(qs[i + 2u]), float(qs[i + 3u]));
      s0 += dot(qv, float4(x0[kBase + i], x0[kBase + i + 1u], x0[kBase + i + 2u], x0[kBase + i + 3u]));
      if (rCount > 1u) s1 += dot(qv, float4(x1[kBase + i], x1[kBase + i + 1u], x1[kBase + i + 2u], x1[kBase + i + 3u]));
      if (rCount > 2u) s2 += dot(qv, float4(x2[kBase + i], x2[kBase + i + 1u], x2[kBase + i + 2u], x2[kBase + i + 3u]));
      if (rCount > 3u) s3 += dot(qv, float4(x3[kBase + i], x3[kBase + i + 1u], x3[kBase + i + 2u], x3[kBase + i + 3u]));
    }
    a0 = fma(d, s0, a0);
    if (rCount > 1u) a1 = fma(d, s1, a1);
    if (rCount > 2u) a2 = fma(d, s2, a2);
    if (rCount > 3u) a3 = fma(d, s3, a3);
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

// --- K-Quant / IQ / FP4 汎用ディスパッチ GEMV・4 行共有 GEMM ---
// 1 simdgroup = 1 出力列。32 レーンをサブブロック並列（Q4_K/Q5_K: 4 subPairs/blk, Q6_K: 2 halves/blk,
// IQ4_XS & IQ2/IQ3: 8 sub32/blk, IQ4_NL/MXFP4/NVFP4/Q2_K/Q3_K: block-strided）に分配し
// 小 K（inFeatures=512 = 2 superblocks）でも全 32 レーンを稼働させる。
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

  if (fmt == 4u) { // Q4_K (4 subPairs per 256-elem block)
    uint totalSub = (pc.inFeatures >> 8u) * 4u;
    for (uint s = lane; s < totalSub; s += 32u) {
      uint b = s >> 2u;
      uint sp = s & 3u;
      device const uint8_t* blk = wRow + b * 144u;
      uint kOff = b * 256u + sp * 64u;
      for (uint r = 0u; r < rCount; ++r) {
        acc[r] += dot_q4_k_subpair(blk, sp, xBase[r] + kOff);
      }
    }
  } else if (fmt == 5u) { // Q5_K (4 subPairs per 256-elem block)
    uint totalSub = (pc.inFeatures >> 8u) * 4u;
    for (uint s = lane; s < totalSub; s += 32u) {
      uint b = s >> 2u;
      uint sp = s & 3u;
      device const uint8_t* blk = wRow + b * 176u;
      uint kOff = b * 256u + sp * 64u;
      for (uint r = 0u; r < rCount; ++r) {
        acc[r] += dot_q5_k_subpair(blk, sp, xBase[r] + kOff);
      }
    }
  } else if (fmt == 6u) { // Q6_K (2 halves per 256-elem block)
    uint totalHalf = (pc.inFeatures >> 8u) * 2u;
    for (uint h = lane; h < totalHalf; h += 32u) {
      uint b = h >> 1u;
      uint hi = h & 1u;
      device const uint8_t* blk = wRow + b * 210u;
      uint kOff = b * 256u + hi * 128u;
      for (uint r = 0u; r < rCount; ++r) {
        acc[r] += dot_q6_k_half(blk, hi, xBase[r] + kOff);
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
  } else if (fmt == 10u) { // IQ4_XS (8 sub32 per 256-elem block)
    uint totalSub = (pc.inFeatures >> 8u) * 8u;
    for (uint s = lane; s < totalSub; s += 32u) {
      uint b = s >> 3u;
      uint ib = s & 7u;
      device const uint8_t* blk = wRow + b * 136u;
      uint kOff = b * 256u + ib * 32u;
      for (uint r = 0u; r < rCount; ++r) {
        acc[r] += dot_iq4_xs_sub(blk, ib, xBase[r] + kOff);
      }
    }
  } else if (fmt == 11u) { // IQ2_XXS
    uint totalSub = (pc.inFeatures >> 8u) * 8u;
    for (uint s = lane; s < totalSub; s += 32u) {
      uint b = s >> 3u;
      uint ib = s & 7u;
      device const uint8_t* blk = wRow + b * 66u;
      uint kOff = b * 256u + ib * 32u;
      for (uint r = 0u; r < rCount; ++r) {
        acc[r] += dot_iq2_xxs_sub(blk, ib, xBase[r] + kOff, iqGrid);
      }
    }
  } else if (fmt == 12u) { // IQ2_XS
    uint totalSub = (pc.inFeatures >> 8u) * 8u;
    for (uint s = lane; s < totalSub; s += 32u) {
      uint b = s >> 3u;
      uint ib = s & 7u;
      device const uint8_t* blk = wRow + b * 74u;
      uint kOff = b * 256u + ib * 32u;
      for (uint r = 0u; r < rCount; ++r) {
        acc[r] += dot_iq2_xs_sub(blk, ib, xBase[r] + kOff, iqGrid);
      }
    }
  } else if (fmt == 13u) { // IQ2_S
    uint totalSub = (pc.inFeatures >> 8u) * 8u;
    for (uint s = lane; s < totalSub; s += 32u) {
      uint b = s >> 3u;
      uint ib = s & 7u;
      device const uint8_t* blk = wRow + b * 82u;
      uint kOff = b * 256u + ib * 32u;
      for (uint r = 0u; r < rCount; ++r) {
        acc[r] += dot_iq2_s_sub(blk, ib, xBase[r] + kOff, iqGrid);
      }
    }
  } else if (fmt == 14u) { // IQ3_XXS
    uint totalSub = (pc.inFeatures >> 8u) * 8u;
    for (uint s = lane; s < totalSub; s += 32u) {
      uint b = s >> 3u;
      uint ib = s & 7u;
      device const uint8_t* blk = wRow + b * 98u;
      uint kOff = b * 256u + ib * 32u;
      for (uint r = 0u; r < rCount; ++r) {
        acc[r] += dot_iq3_xxs_sub(blk, ib, xBase[r] + kOff, iqGrid);
      }
    }
  } else if (fmt == 15u) { // IQ3_S
    uint totalSub = (pc.inFeatures >> 8u) * 8u;
    for (uint s = lane; s < totalSub; s += 32u) {
      uint b = s >> 3u;
      uint ib = s & 7u;
      device const uint8_t* blk = wRow + b * 110u;
      uint kOff = b * 256u + ib * 32u;
      for (uint r = 0u; r < rCount; ++r) {
        acc[r] += dot_iq3_s_sub(blk, ib, xBase[r] + kOff, iqGrid);
      }
    }
  } else if (fmt == 16u) { // MXFP4 (32 elems/blk, 17B)
    uint numBlocks = pc.inFeatures >> 5u;
    for (uint b = lane; b < numBlocks; b += 32u) {
      device const uint8_t* blk = wRow + b * 17u;
      for (uint r = 0u; r < rCount; ++r) {
        acc[r] += dot_mxfp4_block(blk, xBase[r] + b * 32u);
      }
    }
  } else if (fmt == 17u) { // NVFP4 (64 elems/blk, 36B)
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
