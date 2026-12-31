// Indirect MoE Metal compute kernels:
// - moe_router_topk_f32: 1-pass Softmax + Top-K + optional normalize -> outPacked [seqLen, 2 * topK]
// - linear_indirect_experts_f32: GPU-resident indirect expert projection (all quant formats)
// - linear_indirect_gate_up_silu_f32: fused Gate + Up + SiLU across all (seqLen * topK) slots
// - moe_reduce_weighted_id_f32: weighted accumulation across topK slots into accum

struct MoERouterParams {
  uint seqLen;
  uint numExperts;
  uint topK;
  uint normalizeWeights;
  uint logitsOffset;
};

kernel void moe_router_topk_f32(
    device const float* logitsData [[buffer(0)]],
    device uint32_t* outPacked [[buffer(1)]],
    constant MoERouterParams& pc [[buffer(2)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simdLane [[thread_index_in_simdgroup]],
    uint simdId [[simdgroup_index_in_threadgroup]]) {
  if (row >= pc.seqLen) return;
  uint base = pc.logitsOffset + row * pc.numExperts;

  threadgroup float sVal[256];
  threadgroup uint sIdx[256];
  threadgroup uint sPickedIdx[16];
  threadgroup float sPickedProb[16];
  threadgroup float warpBuf[8];

  float localMax = -3.402823466e38f;
  for (uint e = tid; e < pc.numExperts; e += 256u) {
    float v = logitsData[base + e];
    if (!isnan(v)) localMax = max(localMax, v);
  }
  localMax = simd_max(localMax);
  if (simdLane == 0u) warpBuf[simdId] = localMax;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float maxVal = max(
    max(max(warpBuf[0], warpBuf[1]), max(warpBuf[2], warpBuf[3])),
    max(max(warpBuf[4], warpBuf[5]), max(warpBuf[6], warpBuf[7]))
  );

  float localSum = 0.0f;
  for (uint e = tid; e < pc.numExperts; e += 256u) {
    float v = logitsData[base + e];
    if (!isnan(v)) localSum += exp(v - maxVal);
  }
  localSum = simd_sum(localSum);
  if (simdLane == 0u) warpBuf[simdId] = localSum;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float sumExp = (warpBuf[0] + warpBuf[1]) + (warpBuf[2] + warpBuf[3])
    + (warpBuf[4] + warpBuf[5]) + (warpBuf[6] + warpBuf[7]);
  float invSum = (sumExp > 0.0f) ? (1.0f / sumExp) : 0.0f;

  uint kLimit = min(pc.topK, min(pc.numExperts, 16u));
  for (uint k = 0u; k < kLimit; ++k) {
    float bestVal = -3.402823466e38f;
    uint bestIdx = 0xFFFFFFFFu;
    for (uint e = tid; e < pc.numExperts; e += 256u) {
      bool used = false;
      for (uint p = 0u; p < k; ++p) {
        if (sPickedIdx[p] == e) { used = true; break; }
      }
      if (!used) {
        float v = logitsData[base + e];
        if (!isnan(v) && (bestIdx == 0xFFFFFFFFu || v > bestVal || (v == bestVal && e < bestIdx))) {
          bestVal = v;
          bestIdx = e;
        }
      }
    }
    sVal[tid] = bestVal;
    sIdx[tid] = bestIdx;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint st = 128u; st > 0u; st >>= 1u) {
      if (tid < st) {
        uint oi = sIdx[tid + st];
        float ov = sVal[tid + st];
        uint ci = sIdx[tid];
        float cv = sVal[tid];
        if (oi != 0xFFFFFFFFu && (ci == 0xFFFFFFFFu || ov > cv || (ov == cv && oi < ci))) {
          sVal[tid] = ov;
          sIdx[tid] = oi;
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0u) {
      uint picked = sIdx[0];
      if (picked == 0xFFFFFFFFu) {
        uint fb = 0u;
        for (uint cand = 0u; cand < pc.numExperts; ++cand) {
          bool used = false;
          for (uint p = 0u; p < k; ++p) if (sPickedIdx[p] == cand) { used = true; break; }
          if (!used) { fb = cand; break; }
        }
        sPickedIdx[k] = fb;
        sPickedProb[k] = 0.0f;
      } else {
        sPickedIdx[k] = picked;
        sPickedProb[k] = exp(sVal[0] - maxVal) * invSum;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  if (tid == 0u) {
    float normScale = 1.0f;
    if (pc.normalizeWeights != 0u) {
      float sumW = 0.0f;
      for (uint k = 0u; k < kLimit; ++k) sumW += sPickedProb[k];
      if (sumW > 0.0f) normScale = 1.0f / sumW;
    }
    uint outBase = row * (2u * pc.topK);
    for (uint k = 0u; k < kLimit; ++k) {
      outPacked[outBase + k] = sPickedIdx[k];
      outPacked[outBase + pc.topK + k] = as_type<uint32_t>(sPickedProb[k] * normScale);
    }
  }
}

inline float eval_quant_dot_lane(
    device const uint8_t* wRow,
    device const float* xRow,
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
  } else if (fmt == 3u) { // Q8_0
    uint numBlocks = inFeatures >> 5u;
    for (uint b = lane; b < numBlocks; b += 32u) acc += dot_q8_0_block(wRow + b * 34u, xRow + b * 32u);
  } else if (fmt == 4u) { // Q4_K
    uint totalSub = (inFeatures >> 8u) * 4u;
    for (uint s = lane; s < totalSub; s += 32u) {
      uint b = s >> 2u; uint sp = s & 3u;
      acc += dot_q4_k_subpair(wRow + b * 144u, sp, xRow + b * 256u + sp * 64u);
    }
  } else if (fmt == 5u) { // Q5_K
    uint totalSub = (inFeatures >> 8u) * 4u;
    for (uint s = lane; s < totalSub; s += 32u) {
      uint b = s >> 2u; uint sp = s & 3u;
      acc += dot_q5_k_subpair(wRow + b * 176u, sp, xRow + b * 256u + sp * 64u);
    }
  } else if (fmt == 6u) { // Q6_K
    uint totalHalf = (inFeatures >> 8u) * 2u;
    for (uint h = lane; h < totalHalf; h += 32u) {
      uint b = h >> 1u; uint hi = h & 1u;
      acc += dot_q6_k_half(wRow + b * 210u, hi, xRow + b * 256u + hi * 128u);
    }
  } else if (fmt == 7u) { // Q2_K
    uint numBlocks = inFeatures >> 8u;
    for (uint b = lane; b < numBlocks; b += 32u) acc += dot_q2_k_block(wRow + b * 84u, xRow + b * 256u);
  } else if (fmt == 8u) { // Q3_K
    uint numBlocks = inFeatures >> 8u;
    for (uint b = lane; b < numBlocks; b += 32u) acc += dot_q3_k_block(wRow + b * 110u, xRow + b * 256u);
  } else if (fmt == 9u) { // IQ4_NL
    uint numBlocks = inFeatures >> 5u;
    for (uint b = lane; b < numBlocks; b += 32u) acc += dot_iq4_nl_block(wRow + b * 18u, xRow + b * 32u);
  } else if (fmt == 10u) { // IQ4_XS
    uint totalSub = (inFeatures >> 8u) * 8u;
    for (uint s = lane; s < totalSub; s += 32u) {
      uint b = s >> 3u; uint ib = s & 7u;
      acc += dot_iq4_xs_sub(wRow + b * 136u, ib, xRow + b * 256u + ib * 32u);
    }
  } else if (fmt == 11u) { // IQ2_XXS
    uint totalSub = (inFeatures >> 8u) * 8u;
    for (uint s = lane; s < totalSub; s += 32u) {
      uint b = s >> 3u; uint ib = s & 7u;
      acc += dot_iq2_xxs_sub(wRow + b * 66u, ib, xRow + b * 256u + ib * 32u, iqGrid);
    }
  } else if (fmt == 12u) { // IQ2_XS
    uint totalSub = (inFeatures >> 8u) * 8u;
    for (uint s = lane; s < totalSub; s += 32u) {
      uint b = s >> 3u; uint ib = s & 7u;
      acc += dot_iq2_xs_sub(wRow + b * 74u, ib, xRow + b * 256u + ib * 32u, iqGrid);
    }
  } else if (fmt == 13u) { // IQ2_S
    uint totalSub = (inFeatures >> 8u) * 8u;
    for (uint s = lane; s < totalSub; s += 32u) {
      uint b = s >> 3u; uint ib = s & 7u;
      acc += dot_iq2_s_sub(wRow + b * 82u, ib, xRow + b * 256u + ib * 32u, iqGrid);
    }
  } else if (fmt == 14u) { // IQ3_XXS
    uint totalSub = (inFeatures >> 8u) * 8u;
    for (uint s = lane; s < totalSub; s += 32u) {
      uint b = s >> 3u; uint ib = s & 7u;
      acc += dot_iq3_xxs_sub(wRow + b * 98u, ib, xRow + b * 256u + ib * 32u, iqGrid);
    }
  } else if (fmt == 15u) { // IQ3_S
    uint totalSub = (inFeatures >> 8u) * 8u;
    for (uint s = lane; s < totalSub; s += 32u) {
      uint b = s >> 3u; uint ib = s & 7u;
      acc += dot_iq3_s_sub(wRow + b * 110u, ib, xRow + b * 256u + ib * 32u, iqGrid);
    }
  } else if (fmt == 16u) { // MXFP4
    uint numBlocks = inFeatures >> 5u;
    for (uint b = lane; b < numBlocks; b += 32u) acc += dot_mxfp4_block(wRow + b * 17u, xRow + b * 32u);
  } else if (fmt == 17u) { // NVFP4
    uint numBlocks = inFeatures >> 6u;
    for (uint b = lane; b < numBlocks; b += 32u) acc += dot_nvfp4_block(wRow + b * 36u, xRow + b * 64u);
  }
  return simd_sum(acc);
}

struct IndirectLinearParams {
  uint seqLen;
  uint topK;
  uint outFeatures;
  uint inFeatures;
  uint rowByteSize;
  uint expertStrideBytes;
  uint formatCode;
  uint perSlotInput;
  uint xOffset;
  uint wByteOffset;
  uint yOffset;
};

// Grid: (ceil(outFeatures / 4), seqLen * topK), Threadgroup: 128 threads (4 simdgroups).
kernel void linear_indirect_experts_f32(
    device const float* xData [[buffer(0)]],
    device const uint8_t* wBytes [[buffer(1)]],
    device const uint32_t* topkPacked [[buffer(2)]],
    device float* yData [[buffer(3)]],
    device const uint32_t* iqGrid [[buffer(4)]],
    constant IndirectLinearParams& pc [[buffer(5)]],
    uint2 tgId [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint simdId [[simdgroup_index_in_threadgroup]]) {
  uint col = tgId.x * 4u + simdId;
  uint slot = tgId.y;
  uint totalSlots = pc.seqLen * pc.topK;
  if (col >= pc.outFeatures || slot >= totalSlots) return;

  uint tok = slot / pc.topK;
  uint kSlot = slot % pc.topK;
  uint expertIdx = topkPacked[tok * (2u * pc.topK) + kSlot];
  uint xRowIdx = (pc.perSlotInput != 0u) ? slot : tok;
  device const float* xRow = xData + pc.xOffset + size_t(xRowIdx) * size_t(pc.inFeatures);
  device const uint8_t* wRow = wBytes
    + size_t(pc.wByteOffset)
    + size_t(expertIdx) * size_t(pc.expertStrideBytes)
    + size_t(col) * size_t(pc.rowByteSize);

  float sum = eval_quant_dot_lane(wRow, xRow, iqGrid, pc.inFeatures, pc.formatCode, lane);
  if (lane == 0u) {
    yData[pc.yOffset + size_t(slot) * size_t(pc.outFeatures) + col] = sum;
  }
}

struct IndirectGateUpParams {
  uint seqLen;
  uint topK;
  uint outFeatures;
  uint inFeatures;
  uint gateRowByteSize;
  uint upRowByteSize;
  uint gateExpertStride;
  uint upExpertStride;
  uint gateFormatCode;
  uint upFormatCode;
  uint xOffset;
  uint gateByteOffset;
  uint upByteOffset;
  uint yOffset;
};

// 融合 Indirect Gate + Up + SiLU: 1 ディスパッチで全 (seqLen * topK) スロットの gate_up_silu を完結。
kernel void linear_indirect_gate_up_silu_f32(
    device const float* xData [[buffer(0)]],
    device const uint8_t* gateBytes [[buffer(1)]],
    device const uint8_t* upBytes [[buffer(2)]],
    device const uint32_t* topkPacked [[buffer(3)]],
    device float* yData [[buffer(4)]],
    device const uint32_t* iqGrid [[buffer(5)]],
    constant IndirectGateUpParams& pc [[buffer(6)]],
    uint2 tgId [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint simdId [[simdgroup_index_in_threadgroup]]) {
  uint col = tgId.x * 4u + simdId;
  uint slot = tgId.y;
  uint totalSlots = pc.seqLen * pc.topK;
  if (col >= pc.outFeatures || slot >= totalSlots) return;

  uint tok = slot / pc.topK;
  uint kSlot = slot % pc.topK;
  uint expertIdx = topkPacked[tok * (2u * pc.topK) + kSlot];
  device const float* xRow = xData + pc.xOffset + size_t(tok) * size_t(pc.inFeatures);
  device const uint8_t* gRow = gateBytes
    + size_t(pc.gateByteOffset)
    + size_t(expertIdx) * size_t(pc.gateExpertStride)
    + size_t(col) * size_t(pc.gateRowByteSize);
  device const uint8_t* uRow = upBytes
    + size_t(pc.upByteOffset)
    + size_t(expertIdx) * size_t(pc.upExpertStride)
    + size_t(col) * size_t(pc.upRowByteSize);

  float g = eval_quant_dot_lane(gRow, xRow, iqGrid, pc.inFeatures, pc.gateFormatCode, lane);
  float u = eval_quant_dot_lane(uRow, xRow, iqGrid, pc.inFeatures, pc.upFormatCode, lane);
  if (lane == 0u) {
    float act = (g / (1.0f + exp(-g))) * u;
    yData[pc.yOffset + size_t(slot) * size_t(pc.outFeatures) + col] = act;
  }
}

struct MoEReduceIdParams {
  uint seqLen;
  uint topK;
  uint hiddenSize;
  uint accumOffset;
  uint expOutOffset;
};

kernel void moe_reduce_weighted_id_f32(
    device float* accum [[buffer(0)]],
    device const float* expOut [[buffer(1)]],
    device const uint32_t* topkPacked [[buffer(2)]],
    constant MoEReduceIdParams& pc [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]) {
  uint d = gid.x;
  uint tok = gid.y;
  if (d >= pc.hiddenSize || tok >= pc.seqLen) return;
  float acc = accum[pc.accumOffset + tok * pc.hiddenSize + d];
  uint packedBase = tok * (2u * pc.topK) + pc.topK;
  for (uint k = 0u; k < pc.topK; ++k) {
    float w = as_type<float>(topkPacked[packedBase + k]);
    if (w != 0.0f) {
      uint slot = tok * pc.topK + k;
      acc = fma(expOut[pc.expOutOffset + slot * pc.hiddenSize + d], w, acc);
    }
  }
  accum[pc.accumOffset + tok * pc.hiddenSize + d] = acc;
}
