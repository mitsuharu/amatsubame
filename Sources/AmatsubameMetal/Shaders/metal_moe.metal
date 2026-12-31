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

// ゼロバリア 1-simdgroup (32 threads) 高速 Router Softmax + Top-K（numExperts <= 256, topK <= 16）:
// 256 要素を 32 レーン × 8 要素でレジスタへ常駐させ、64 回の threadgroup_barrier を完全撤廃する。
kernel void moe_router_topk_32_f32(
    device const float* logitsData [[buffer(0)]],
    device uint32_t* outPacked [[buffer(1)]],
    constant MoERouterParams& pc [[buffer(2)]],
    uint row [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
  if (row >= pc.seqLen) return;
  uint base = pc.logitsOffset + row * pc.numExperts;

  float vals[8];
  uint idxs[8];
  float localMax = -3.402823466e38f;
  for (uint i = 0u; i < 8u; ++i) {
    uint e = lane + i * 32u;
    if (e < pc.numExperts) {
      float v = logitsData[base + e];
      if (!isnan(v)) {
        vals[i] = v;
        idxs[i] = e;
        localMax = max(localMax, v);
      } else {
        vals[i] = -3.402823466e38f;
        idxs[i] = 0xFFFFFFFFu;
      }
    } else {
      vals[i] = -3.402823466e38f;
      idxs[i] = 0xFFFFFFFFu;
    }
  }
  float maxVal = simd_max(localMax);

  float localSum = 0.0f;
  for (uint i = 0u; i < 8u; ++i) {
    if (idxs[i] != 0xFFFFFFFFu) {
      localSum += exp(vals[i] - maxVal);
    }
  }
  float sumExp = simd_sum(localSum);
  float invSum = (sumExp > 0.0f) ? (1.0f / sumExp) : 0.0f;

  uint kLimit = min(pc.topK, min(pc.numExperts, 16u));
  uint pickedIdx[16];
  float pickedProb[16];
  for (uint k = 0u; k < kLimit; ++k) {
    float bestVal = -3.402823466e38f;
    uint bestIdx = 0xFFFFFFFFu;
    for (uint i = 0u; i < 8u; ++i) {
      if (idxs[i] != 0xFFFFFFFFu) {
        float v = vals[i];
        if (bestIdx == 0xFFFFFFFFu || v > bestVal || (v == bestVal && idxs[i] < bestIdx)) {
          bestVal = v;
          bestIdx = idxs[i];
        }
      }
    }
    float gMax = simd_max(bestVal);
    uint candIdx = (bestIdx != 0xFFFFFFFFu && bestVal == gMax) ? bestIdx : 0xFFFFFFFFu;
    uint winIdx = simd_min(candIdx);
    if (winIdx == 0xFFFFFFFFu) {
      pickedIdx[k] = k;
      pickedProb[k] = 0.0f;
    } else {
      pickedIdx[k] = winIdx;
      pickedProb[k] = exp(gMax - maxVal) * invSum;
      for (uint i = 0u; i < 8u; ++i) {
        if (idxs[i] == winIdx) {
          idxs[i] = 0xFFFFFFFFu;
          vals[i] = -3.402823466e38f;
        }
      }
    }
  }

  if (lane == 0u) {
    float normScale = 1.0f;
    if (pc.normalizeWeights != 0u) {
      float sumW = 0.0f;
      for (uint k = 0u; k < kLimit; ++k) sumW += pickedProb[k];
      if (sumW > 0.0f) normScale = 1.0f / sumW;
    }
    uint outBase = row * (2u * pc.topK);
    for (uint k = 0u; k < kLimit; ++k) {
      outPacked[outBase + k] = pickedIdx[k];
      outPacked[outBase + pc.topK + k] = as_type<uint32_t>(pickedProb[k] * normScale);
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
  } else if (fmt == 3u) { // Q8_0 (4 lanes/blk)
    uint totalSub = (inFeatures >> 5u) * 4u;
    for (uint s = lane; s < totalSub; s += 32u) {
      uint b = s >> 2u;
      acc += dot_q8_0_lane4(wRow + b * 34u, s & 3u, xRow + b * 32u);
    }
  } else if (fmt == 4u) { // Q4_K (適応分割)
    uint numBlocks = inFeatures >> 8u;
    if (numBlocks >= 8u) {
      uint totalSub = numBlocks * 4u;
      for (uint s = lane; s < totalSub; s += 32u) {
        uint b = s >> 2u; uint sp = s & 3u;
        acc += dot_q4_k_subpair(wRow + b * 144u, sp, xRow + b * 256u + sp * 64u);
      }
    } else {
      for (uint b = 0u; b < numBlocks; ++b) acc += dot_q4_k_lane(wRow + b * 144u, lane, xRow + b * 256u);
    }
  } else if (fmt == 5u) { // Q5_K (適応分割)
    uint numBlocks = inFeatures >> 8u;
    if (numBlocks >= 8u) {
      uint totalSub = numBlocks * 4u;
      for (uint s = lane; s < totalSub; s += 32u) {
        uint b = s >> 2u; uint sp = s & 3u;
        acc += dot_q5_k_subpair(wRow + b * 176u, sp, xRow + b * 256u + sp * 64u);
      }
    } else {
      for (uint b = 0u; b < numBlocks; ++b) acc += dot_q5_k_lane(wRow + b * 176u, lane, xRow + b * 256u);
    }
  } else if (fmt == 6u) { // Q6_K (32 lanes/superblock)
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
  } else if (fmt == 10u) { // IQ4_XS (適応分割)
    uint numBlocks = inFeatures >> 8u;
    if (numBlocks >= 4u) {
      uint totalSub = numBlocks * 8u;
      for (uint s = lane; s < totalSub; s += 32u) {
        uint b = s >> 3u; uint ib = s & 7u;
        acc += dot_iq4_xs_sub(wRow + b * 136u, ib, xRow + b * 256u + ib * 32u);
      }
    } else {
      for (uint b = 0u; b < numBlocks; ++b) acc += dot_iq4_xs_lane(wRow + b * 136u, lane, xRow + b * 256u);
    }
  } else if (fmt == 11u) { // IQ2_XXS
    uint numBlocks = inFeatures >> 8u;
    if (numBlocks >= 4u) {
      uint totalSub = numBlocks * 8u;
      for (uint s = lane; s < totalSub; s += 32u) {
        uint b = s >> 3u; uint ib = s & 7u;
        acc += dot_iq2_xxs_sub(wRow + b * 66u, ib, xRow + b * 256u + ib * 32u, iqGrid);
      }
    } else {
      for (uint b = 0u; b < numBlocks; ++b) acc += dot_iq2_xxs_lane(wRow + b * 66u, lane, xRow + b * 256u, iqGrid);
    }
  } else if (fmt == 12u) { // IQ2_XS
    uint numBlocks = inFeatures >> 8u;
    if (numBlocks >= 4u) {
      uint totalSub = numBlocks * 8u;
      for (uint s = lane; s < totalSub; s += 32u) {
        uint b = s >> 3u; uint ib = s & 7u;
        acc += dot_iq2_xs_sub(wRow + b * 74u, ib, xRow + b * 256u + ib * 32u, iqGrid);
      }
    } else {
      for (uint b = 0u; b < numBlocks; ++b) acc += dot_iq2_xs_lane(wRow + b * 74u, lane, xRow + b * 256u, iqGrid);
    }
  } else if (fmt == 13u) { // IQ2_S
    uint numBlocks = inFeatures >> 8u;
    if (numBlocks >= 4u) {
      uint totalSub = numBlocks * 8u;
      for (uint s = lane; s < totalSub; s += 32u) {
        uint b = s >> 3u; uint ib = s & 7u;
        acc += dot_iq2_s_sub(wRow + b * 82u, ib, xRow + b * 256u + ib * 32u, iqGrid);
      }
    } else {
      for (uint b = 0u; b < numBlocks; ++b) acc += dot_iq2_s_lane(wRow + b * 82u, lane, xRow + b * 256u, iqGrid);
    }
  } else if (fmt == 14u) { // IQ3_XXS
    uint numBlocks = inFeatures >> 8u;
    if (numBlocks >= 4u) {
      uint totalSub = numBlocks * 8u;
      for (uint s = lane; s < totalSub; s += 32u) {
        uint b = s >> 3u; uint ib = s & 7u;
        acc += dot_iq3_xxs_sub(wRow + b * 98u, ib, xRow + b * 256u + ib * 32u, iqGrid);
      }
    } else {
      for (uint b = 0u; b < numBlocks; ++b) acc += dot_iq3_xxs_lane(wRow + b * 98u, lane, xRow + b * 256u, iqGrid);
    }
  } else if (fmt == 15u) { // IQ3_S
    uint numBlocks = inFeatures >> 8u;
    if (numBlocks >= 4u) {
      uint totalSub = numBlocks * 8u;
      for (uint s = lane; s < totalSub; s += 32u) {
        uint b = s >> 3u; uint ib = s & 7u;
        acc += dot_iq3_s_sub(wRow + b * 110u, ib, xRow + b * 256u + ib * 32u, iqGrid);
      }
    } else {
      for (uint b = 0u; b < numBlocks; ++b) acc += dot_iq3_s_lane(wRow + b * 110u, lane, xRow + b * 256u, iqGrid);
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

// 融合 MoE Decode Down + Weighted Reduce + Shared Expert Down + Sigmoid Gate Add:
// [seqLen] の各トークン・各出力列 d について、全 topK Routed Expert の Down 射影・重み付き和と
// Shared Expert の Down 射影・sigmoid(sharedGateLogit) 乗算を 1 ディスパッチで完結し、
// 中間 [topK, hiddenSize] バッファ・reduce・sigmoidScaleRows・add の 4 回のメモリ往復を完全排除する。
struct MoEDownReduceSharedParams {
  uint seqLen;
  uint topK;
  uint hiddenSize;
  uint routedInterDim;
  uint sharedInterDim;
  uint routedRowByteSize;
  uint routedExpertStride;
  uint routedFormatCode;
  uint sharedRowByteSize;
  uint sharedFormatCode;
  uint routedActOffset;
  uint routedWByteOffset;
  uint sharedActOffset;
  uint sharedWByteOffset;
  uint sharedGateLogitOffset;
  uint outOffset;
};

kernel void moe_down_reduce_shared_f32(
    device const float* routedAct [[buffer(0)]],
    device const uint8_t* routedWBytes [[buffer(1)]],
    device const uint32_t* topkPacked [[buffer(2)]],
    device const float* sharedAct [[buffer(3)]],
    device const uint8_t* sharedWBytes [[buffer(4)]],
    device const float* sharedGateLogits [[buffer(5)]],
    device float* outData [[buffer(6)]],
    device const uint32_t* iqGrid [[buffer(7)]],
    constant MoEDownReduceSharedParams& pc [[buffer(8)]],
    uint2 tgId [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint simdId [[simdgroup_index_in_threadgroup]]) {
  uint col = tgId.x * 4u + simdId;
  uint tok = tgId.y;
  if (col >= pc.hiddenSize || tok >= pc.seqLen) return;

  uint packedBase = tok * (2u * pc.topK);
  float total = 0.0f;
  for (uint k = 0u; k < pc.topK; ++k) {
    float w = as_type<float>(topkPacked[packedBase + pc.topK + k]);
    if (w == 0.0f) continue;
    uint expertIdx = topkPacked[packedBase + k];
    uint slot = tok * pc.topK + k;
    device const float* xRow = routedAct + pc.routedActOffset + size_t(slot) * size_t(pc.routedInterDim);
    device const uint8_t* wRow = routedWBytes
      + size_t(pc.routedWByteOffset)
      + size_t(expertIdx) * size_t(pc.routedExpertStride)
      + size_t(col) * size_t(pc.routedRowByteSize);
    float val = eval_quant_dot_lane(wRow, xRow, iqGrid, pc.routedInterDim, pc.routedFormatCode, lane);
    if (lane == 0u) total = fma(val, w, total);
  }

  device const float* sxRow = sharedAct + pc.sharedActOffset + size_t(tok) * size_t(pc.sharedInterDim);
  device const uint8_t* swRow = sharedWBytes + size_t(pc.sharedWByteOffset) + size_t(col) * size_t(pc.sharedRowByteSize);
  float sVal = eval_quant_dot_lane(swRow, sxRow, iqGrid, pc.sharedInterDim, pc.sharedFormatCode, lane);
  if (lane == 0u) {
    float sGate = 1.0f / (1.0f + exp(-sharedGateLogits[pc.sharedGateLogitOffset + tok]));
    outData[pc.outOffset + size_t(tok) * size_t(pc.hiddenSize) + col] = fma(sVal, sGate, total);
  }
}

// --- テンプレート特殊化 Decode MoE カーネル（threadgroup SRAM IQ LUT キャッシュ・共有入力・単一 simd_sum）---

template <uint kFmt>
inline float eval_quant_dot_lane_nosum_t(
    device const uint8_t* wRow,
    device const float* xRow,
    device const uint32_t* iqGrid,
    uint inFeatures,
    uint lane) {
  float acc = 0.0f;
  if (kFmt == 3u) { // Q8_0
    uint numBlocks = inFeatures >> 5u;
    if (numBlocks >= 32u) {
      for (uint b = lane; b < numBlocks; b += 32u) acc += dot_q8_0_block(wRow + b * 34u, xRow + b * 32u);
    } else {
      uint totalSub = numBlocks * 4u;
      for (uint s = lane; s < totalSub; s += 32u) acc += dot_q8_0_lane4(wRow + (s >> 2u) * 34u, s & 3u, xRow + (s >> 2u) * 32u);
    }
  } else if (kFmt == 4u) { // Q4_K
    uint numBlocks = inFeatures >> 8u;
    if (numBlocks >= 8u) {
      uint totalSub = numBlocks * 4u;
      for (uint s = lane; s < totalSub; s += 32u) {
        uint b = s >> 2u; uint sp = s & 3u;
        acc += dot_q4_k_subpair(wRow + b * 144u, sp, xRow + b * 256u + sp * 64u);
      }
    } else {
      for (uint b = 0u; b < numBlocks; ++b) acc += dot_q4_k_lane(wRow + b * 144u, lane, xRow + b * 256u);
    }
  } else if (kFmt == 5u) { // Q5_K
    uint numBlocks = inFeatures >> 8u;
    if (numBlocks >= 8u) {
      uint totalSub = numBlocks * 4u;
      for (uint s = lane; s < totalSub; s += 32u) {
        uint b = s >> 2u; uint sp = s & 3u;
        acc += dot_q5_k_subpair(wRow + b * 176u, sp, xRow + b * 256u + sp * 64u);
      }
    } else {
      for (uint b = 0u; b < numBlocks; ++b) acc += dot_q5_k_lane(wRow + b * 176u, lane, xRow + b * 256u);
    }
  } else if (kFmt == 6u) { // Q6_K
    uint numBlocks = inFeatures >> 8u;
    for (uint b = 0u; b < numBlocks; ++b) acc += dot_q6_k_lane(wRow + b * 210u, lane, xRow + b * 256u);
  } else if (kFmt == 10u) { // IQ4_XS
    uint numBlocks = inFeatures >> 8u;
    if (numBlocks >= 4u) {
      uint totalSub = numBlocks * 8u;
      for (uint s = lane; s < totalSub; s += 32u) {
        uint b = s >> 3u; uint ib = s & 7u;
        acc += dot_iq4_xs_sub(wRow + b * 136u, ib, xRow + b * 256u + ib * 32u);
      }
    } else {
      for (uint b = 0u; b < numBlocks; ++b) acc += dot_iq4_xs_lane(wRow + b * 136u, lane, xRow + b * 256u);
    }
  } else if (kFmt == 13u) { // IQ2_S
    uint numBlocks = inFeatures >> 8u;
    if (numBlocks >= 4u) {
      uint totalSub = numBlocks * 8u;
      for (uint s = lane; s < totalSub; s += 32u) {
        uint b = s >> 3u; uint ib = s & 7u;
        acc += dot_iq2_s_sub(wRow + b * 82u, ib, xRow + b * 256u + ib * 32u, iqGrid);
      }
    } else {
      for (uint b = 0u; b < numBlocks; ++b) acc += dot_iq2_s_lane(wRow + b * 82u, lane, xRow + b * 256u, iqGrid);
    }
  } else if (kFmt == 14u) { // IQ3_XXS
    uint numBlocks = inFeatures >> 8u;
    if (numBlocks >= 4u) {
      uint totalSub = numBlocks * 8u;
      for (uint s = lane; s < totalSub; s += 32u) {
        uint b = s >> 3u; uint ib = s & 7u;
        acc += dot_iq3_xxs_sub(wRow + b * 98u, ib, xRow + b * 256u + ib * 32u, iqGrid);
      }
    } else {
      for (uint b = 0u; b < numBlocks; ++b) acc += dot_iq3_xxs_lane(wRow + b * 98u, lane, xRow + b * 256u, iqGrid);
    }
  } else if (kFmt == 15u) { // IQ3_S
    uint numBlocks = inFeatures >> 8u;
    if (numBlocks >= 4u) {
      uint totalSub = numBlocks * 8u;
      for (uint s = lane; s < totalSub; s += 32u) {
        uint b = s >> 3u; uint ib = s & 7u;
        acc += dot_iq3_s_sub(wRow + b * 110u, ib, xRow + b * 256u + ib * 32u, iqGrid);
      }
    } else {
      for (uint b = 0u; b < numBlocks; ++b) acc += dot_iq3_s_lane(wRow + b * 110u, lane, xRow + b * 256u, iqGrid);
    }
  }
  return acc;
}

// 2 重み行同時積和（1 出力列の Gate + Up で入力 x を 1 回ロード共有、2 行は Apple M5 レジスタ占有率最適点）
template <uint kFmt, typename GridPtr>
inline void eval_quant_dot_2row_nosum_t(
    device const uint8_t* w0,
    device const uint8_t* w1,
    device const float* xRow,
    GridPtr iqGrid,
    uint gridBase,
    uint inFeatures,
    uint lane,
    thread float& a0,
    thread float& a1) {
  uint numBlocks = inFeatures >> 8u;
  if (kFmt == 14u) { // IQ3_XXS (2 列共有入力 x)
    if (numBlocks >= 4u) {
      uint totalSub = numBlocks * 8u;
      for (uint s = lane; s < totalSub; s += 32u) {
        uint b = s >> 3u; uint ib = s & 7u;
        device const float* xp = xRow + b * 256u + ib * 32u;
        uint bo = b * 98u;
        dot_iq3_xxs_sub_2col(w0 + bo, w1 + bo, ib, xp, iqGrid, gridBase, a0, a1);
      }
    } else {
      uint ib32 = lane >> 2u; uint l = lane & 3u;
      for (uint b = 0u; b < numBlocks; ++b) {
        device const float* xp = xRow + b * 256u + ib32 * 32u + l * 8u;
        float4 x0 = float4(*reinterpret_cast<device const packed_float4*>(xp));
        float4 x1 = float4(*reinterpret_cast<device const packed_float4*>(xp + 4u));
        a0 += dot_iq3_xxs_lane_vec(w0 + b * 98u, lane, x0, x1, iqGrid, gridBase);
        a1 += dot_iq3_xxs_lane_vec(w1 + b * 98u, lane, x0, x1, iqGrid, gridBase);
      }
    }
    return;
  }
  if (kFmt == 15u) { // IQ3_S
    if (numBlocks >= 4u) {
      uint totalSub = numBlocks * 8u;
      for (uint s = lane; s < totalSub; s += 32u) {
        uint b = s >> 3u; uint ib = s & 7u;
        device const float* xp = xRow + b * 256u + ib * 32u;
        uint bo = b * 110u;
        a0 += dot_iq3_s_sub(w0 + bo, ib, xp, iqGrid, gridBase);
        a1 += dot_iq3_s_sub(w1 + bo, ib, xp, iqGrid, gridBase);
      }
    } else {
      uint ib32 = lane >> 2u; uint l = lane & 3u;
      for (uint b = 0u; b < numBlocks; ++b) {
        device const float* xp = xRow + b * 256u + ib32 * 32u + l * 8u;
        float4 x0 = float4(*reinterpret_cast<device const packed_float4*>(xp));
        float4 x1 = float4(*reinterpret_cast<device const packed_float4*>(xp + 4u));
        a0 += dot_iq3_s_lane_vec(w0 + b * 110u, lane, x0, x1, iqGrid, gridBase);
        a1 += dot_iq3_s_lane_vec(w1 + b * 110u, lane, x0, x1, iqGrid, gridBase);
      }
    }
    return;
  }
  if (kFmt == 4u) { // Q4_K (2 列共有入力 x)
    if (numBlocks >= 8u) {
      uint totalSub = numBlocks * 4u;
      for (uint s = lane; s < totalSub; s += 32u) {
        uint b = s >> 2u; uint sp = s & 3u;
        device const float* xp = xRow + b * 256u + sp * 64u;
        uint bo = b * 144u;
        dot_q4_k_subpair_2col(w0 + bo, w1 + bo, sp, xp, a0, a1);
      }
    } else {
      uint sp = lane >> 3u; uint j = (lane & 7u) << 2u;
      for (uint b = 0u; b < numBlocks; ++b) {
        device const float* xp = xRow + b * 256u + sp * 64u + j;
        float4 xLo = float4(*reinterpret_cast<device const packed_float4*>(xp));
        float4 xHi = float4(*reinterpret_cast<device const packed_float4*>(xp + 32u));
        a0 += dot_q4_k_lane_vec(w0 + b * 144u, lane, xLo, xHi);
        a1 += dot_q4_k_lane_vec(w1 + b * 144u, lane, xLo, xHi);
      }
    }
    return;
  }
  if (kFmt == 5u) { // Q5_K (2 列共有入力 x)
    if (numBlocks >= 8u) {
      uint totalSub = numBlocks * 4u;
      for (uint s = lane; s < totalSub; s += 32u) {
        uint b = s >> 2u; uint sp = s & 3u;
        device const float* xp = xRow + b * 256u + sp * 64u;
        uint bo = b * 176u;
        dot_q5_k_subpair_2col(w0 + bo, w1 + bo, sp, xp, a0, a1);
      }
    } else {
      uint sp = lane >> 3u; uint j = (lane & 7u) << 2u;
      for (uint b = 0u; b < numBlocks; ++b) {
        device const float* xp = xRow + b * 256u + sp * 64u + j;
        float4 xLo = float4(*reinterpret_cast<device const packed_float4*>(xp));
        float4 xHi = float4(*reinterpret_cast<device const packed_float4*>(xp + 32u));
        a0 += dot_q5_k_lane_vec(w0 + b * 176u, lane, xLo, xHi);
        a1 += dot_q5_k_lane_vec(w1 + b * 176u, lane, xLo, xHi);
      }
    }
    return;
  }
  if (kFmt == 10u) { // IQ4_XS
    if (numBlocks >= 4u) {
      uint totalSub = numBlocks * 8u;
      for (uint s = lane; s < totalSub; s += 32u) {
        uint b = s >> 3u; uint ib = s & 7u;
        device const float* xp = xRow + b * 256u + ib * 32u;
        uint bo = b * 136u;
        a0 += dot_iq4_xs_sub(w0 + bo, ib, xp);
        a1 += dot_iq4_xs_sub(w1 + bo, ib, xp);
      }
    } else {
      uint ib = lane >> 2u; uint qOff = (lane & 3u) << 2u;
      for (uint b = 0u; b < numBlocks; ++b) {
        device const float* xp = xRow + b * 256u + ib * 32u + qOff;
        float4 xLo = float4(*reinterpret_cast<device const packed_float4*>(xp));
        float4 xHi = float4(*reinterpret_cast<device const packed_float4*>(xp + 16u));
        a0 += dot_iq4_xs_lane_vec(w0 + b * 136u, lane, xLo, xHi);
        a1 += dot_iq4_xs_lane_vec(w1 + b * 136u, lane, xLo, xHi);
      }
    }
    return;
  }
  if (kFmt == 6u) { // Q6_K (2 列共有入力 x)
    for (uint b = 0u; b < numBlocks; ++b) {
      device const float* xp = xRow + b * 256u;
      dot_q6_k_lane_2col(w0 + b * 210u, w1 + b * 210u, lane, xp, a0, a1);
    }
    return;
  }
}

// 4 重み行同時積和（moe_down_reduce_shared_t 向け: x をレジスタへ 1 回ロードして 4 列再利用、simd_sum なし）
template <uint kFmt, typename GridPtr>
inline void eval_quant_dot_4row_nosum_t(
    device const uint8_t* w0,
    device const uint8_t* w1,
    device const uint8_t* w2,
    device const uint8_t* w3,
    device const float* xRow,
    GridPtr iqGrid,
    uint gridBase,
    uint inFeatures,
    uint lane,
    float scale,
    thread float& a0,
    thread float& a1,
    thread float& a2,
    thread float& a3) {
  if (kFmt == 3u) { // Q8_0 (inFeatures=512 -> 16 blocks -> 4 lanes/blk = 64 subs -> 2 iters)
    uint numBlocks = inFeatures >> 5u;
    if (numBlocks >= 32u) {
      for (uint b = lane; b < numBlocks; b += 32u) {
        device const float* xp = xRow + b * 32u;
        uint bo = b * 34u;
        float d0 = read_f16_le(w0 + bo), d1 = read_f16_le(w1 + bo), d2 = read_f16_le(w2 + bo), d3 = read_f16_le(w3 + bo);
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        for (uint i = 0u; i < 32u; i += 8u) {
          float4 xv0 = *reinterpret_cast<device const float4*>(xp + i);
          float4 xv1 = *reinterpret_cast<device const float4*>(xp + i + 4u);
          ushort4 r0 = *reinterpret_cast<device const packed_ushort4*>(w0 + bo + 2u + i);
          ushort4 r1 = *reinterpret_cast<device const packed_ushort4*>(w1 + bo + 2u + i);
          ushort4 r2 = *reinterpret_cast<device const packed_ushort4*>(w2 + bo + 2u + i);
          ushort4 r3 = *reinterpret_cast<device const packed_ushort4*>(w3 + bo + 2u + i);
          s0 += dot(float4(as_type<char4>(r0.xy)), xv0) + dot(float4(as_type<char4>(r0.zw)), xv1);
          s1 += dot(float4(as_type<char4>(r1.xy)), xv0) + dot(float4(as_type<char4>(r1.zw)), xv1);
          s2 += dot(float4(as_type<char4>(r2.xy)), xv0) + dot(float4(as_type<char4>(r2.zw)), xv1);
          s3 += dot(float4(as_type<char4>(r3.xy)), xv0) + dot(float4(as_type<char4>(r3.zw)), xv1);
        }
        a0 = fma(scale * d0, s0, a0); a1 = fma(scale * d1, s1, a1);
        a2 = fma(scale * d2, s2, a2); a3 = fma(scale * d3, s3, a3);
      }
    } else {
      uint totalSub = numBlocks * 4u;
      for (uint s = lane; s < totalSub; s += 32u) {
        uint b = s >> 2u; uint off = (s & 3u) << 3u;
        device const float* xp = xRow + b * 32u + off;
        float4 xv0 = float4(*reinterpret_cast<device const packed_float4*>(xp));
        float4 xv1 = float4(*reinterpret_cast<device const packed_float4*>(xp + 4u));
        uint bo = b * 34u;
        uint qo = bo + 2u + off;
        ushort4 r0 = *reinterpret_cast<device const packed_ushort4*>(w0 + qo);
        ushort4 r1 = *reinterpret_cast<device const packed_ushort4*>(w1 + qo);
        ushort4 r2 = *reinterpret_cast<device const packed_ushort4*>(w2 + qo);
        ushort4 r3 = *reinterpret_cast<device const packed_ushort4*>(w3 + qo);
        a0 = fma(scale * read_f16_le(w0 + bo), dot(float4(as_type<char4>(r0.xy)), xv0) + dot(float4(as_type<char4>(r0.zw)), xv1), a0);
        a1 = fma(scale * read_f16_le(w1 + bo), dot(float4(as_type<char4>(r1.xy)), xv0) + dot(float4(as_type<char4>(r1.zw)), xv1), a1);
        a2 = fma(scale * read_f16_le(w2 + bo), dot(float4(as_type<char4>(r2.xy)), xv0) + dot(float4(as_type<char4>(r2.zw)), xv1), a2);
        a3 = fma(scale * read_f16_le(w3 + bo), dot(float4(as_type<char4>(r3.xy)), xv0) + dot(float4(as_type<char4>(r3.zw)), xv1), a3);
      }
    }
    return;
  }
  uint numBlocks = inFeatures >> 8u;
  if (kFmt == 5u && numBlocks < 8u) { // Q5_K (routedInter=512 -> 2 blocks, x 1 回ロード 4 列再利用!)
    uint sp = lane >> 3u;
    uint j = (lane & 7u) << 2u;
    for (uint b = 0u; b < numBlocks; ++b) {
      device const float* xp = xRow + b * 256u + sp * 64u + j;
      float4 xLo = float4(*reinterpret_cast<device const packed_float4*>(xp));
      float4 xHi = float4(*reinterpret_cast<device const packed_float4*>(xp + 32u));
      uint bo = b * 176u;
      a0 = fma(scale, dot_q5_k_lane_vec(w0 + bo, lane, xLo, xHi), a0);
      a1 = fma(scale, dot_q5_k_lane_vec(w1 + bo, lane, xLo, xHi), a1);
      a2 = fma(scale, dot_q5_k_lane_vec(w2 + bo, lane, xLo, xHi), a2);
      a3 = fma(scale, dot_q5_k_lane_vec(w3 + bo, lane, xLo, xHi), a3);
    }
    return;
  }
  if (kFmt == 4u && numBlocks < 8u) {
    uint sp = lane >> 3u; uint j = (lane & 7u) << 2u;
    for (uint b = 0u; b < numBlocks; ++b) {
      device const float* xp = xRow + b * 256u + sp * 64u + j;
      float4 xLo = float4(*reinterpret_cast<device const packed_float4*>(xp));
      float4 xHi = float4(*reinterpret_cast<device const packed_float4*>(xp + 32u));
      uint bo = b * 144u;
      a0 = fma(scale, dot_q4_k_lane_vec(w0 + bo, lane, xLo, xHi), a0);
      a1 = fma(scale, dot_q4_k_lane_vec(w1 + bo, lane, xLo, xHi), a1);
      a2 = fma(scale, dot_q4_k_lane_vec(w2 + bo, lane, xLo, xHi), a2);
      a3 = fma(scale, dot_q4_k_lane_vec(w3 + bo, lane, xLo, xHi), a3);
    }
    return;
  }
  if (kFmt == 15u && numBlocks < 4u) { // IQ3_S (routedInter=512 -> 2 blocks + sGrid SRAM!)
    uint ib32 = lane >> 2u; uint l = lane & 3u;
    for (uint b = 0u; b < numBlocks; ++b) {
      device const float* xp = xRow + b * 256u + ib32 * 32u + l * 8u;
      float4 x0 = float4(*reinterpret_cast<device const packed_float4*>(xp));
      float4 x1 = float4(*reinterpret_cast<device const packed_float4*>(xp + 4u));
      uint bo = b * 110u;
      a0 = fma(scale, dot_iq3_s_lane_vec(w0 + bo, lane, x0, x1, iqGrid, gridBase), a0);
      a1 = fma(scale, dot_iq3_s_lane_vec(w1 + bo, lane, x0, x1, iqGrid, gridBase), a1);
      a2 = fma(scale, dot_iq3_s_lane_vec(w2 + bo, lane, x0, x1, iqGrid, gridBase), a2);
      a3 = fma(scale, dot_iq3_s_lane_vec(w3 + bo, lane, x0, x1, iqGrid, gridBase), a3);
    }
    return;
  }
  if (kFmt == 14u && numBlocks < 4u) { // IQ3_XXS (routedInter=512 + sGrid SRAM!)
    uint ib32 = lane >> 2u; uint l = lane & 3u;
    for (uint b = 0u; b < numBlocks; ++b) {
      device const float* xp = xRow + b * 256u + ib32 * 32u + l * 8u;
      float4 x0 = float4(*reinterpret_cast<device const packed_float4*>(xp));
      float4 x1 = float4(*reinterpret_cast<device const packed_float4*>(xp + 4u));
      uint bo = b * 98u;
      a0 = fma(scale, dot_iq3_xxs_lane_vec(w0 + bo, lane, x0, x1, iqGrid, gridBase), a0);
      a1 = fma(scale, dot_iq3_xxs_lane_vec(w1 + bo, lane, x0, x1, iqGrid, gridBase), a1);
      a2 = fma(scale, dot_iq3_xxs_lane_vec(w2 + bo, lane, x0, x1, iqGrid, gridBase), a2);
      a3 = fma(scale, dot_iq3_xxs_lane_vec(w3 + bo, lane, x0, x1, iqGrid, gridBase), a3);
    }
    return;
  }
  if (kFmt == 10u && numBlocks < 4u) { // IQ4_XS
    uint ib = lane >> 2u; uint qOff = (lane & 3u) << 2u;
    for (uint b = 0u; b < numBlocks; ++b) {
      device const float* xp = xRow + b * 256u + ib * 32u + qOff;
      float4 xLo = float4(*reinterpret_cast<device const packed_float4*>(xp));
      float4 xHi = float4(*reinterpret_cast<device const packed_float4*>(xp + 16u));
      uint bo = b * 136u;
      a0 = fma(scale, dot_iq4_xs_lane_vec(w0 + bo, lane, xLo, xHi), a0);
      a1 = fma(scale, dot_iq4_xs_lane_vec(w1 + bo, lane, xLo, xHi), a1);
      a2 = fma(scale, dot_iq4_xs_lane_vec(w2 + bo, lane, xLo, xHi), a2);
      a3 = fma(scale, dot_iq4_xs_lane_vec(w3 + bo, lane, xLo, xHi), a3);
    }
    return;
  }
  if (kFmt == 6u) {
    for (uint b = 0u; b < numBlocks; ++b) {
      device const float* xp = xRow + b * 256u;
      uint bo = b * 210u;
      a0 = fma(scale, dot_q6_k_lane(w0 + bo, lane, xp), a0);
      a1 = fma(scale, dot_q6_k_lane(w1 + bo, lane, xp), a1);
      a2 = fma(scale, dot_q6_k_lane(w2 + bo, lane, xp), a2);
      a3 = fma(scale, dot_q6_k_lane(w3 + bo, lane, xp), a3);
    }
    return;
  }
  // 大 K 汎用パス
  if (kFmt == 14u) {
    uint totalSub = numBlocks * 8u;
    for (uint s = lane; s < totalSub; s += 32u) {
      uint b = s >> 3u; uint ib = s & 7u;
      device const float* xp = xRow + b * 256u + ib * 32u;
      uint bo = b * 98u;
      a0 = fma(scale, dot_iq3_xxs_sub(w0 + bo, ib, xp, iqGrid, gridBase), a0);
      a1 = fma(scale, dot_iq3_xxs_sub(w1 + bo, ib, xp, iqGrid, gridBase), a1);
      a2 = fma(scale, dot_iq3_xxs_sub(w2 + bo, ib, xp, iqGrid, gridBase), a2);
      a3 = fma(scale, dot_iq3_xxs_sub(w3 + bo, ib, xp, iqGrid, gridBase), a3);
    }
    return;
  }
  if (kFmt == 15u) {
    uint totalSub = numBlocks * 8u;
    for (uint s = lane; s < totalSub; s += 32u) {
      uint b = s >> 3u; uint ib = s & 7u;
      device const float* xp = xRow + b * 256u + ib * 32u;
      uint bo = b * 110u;
      a0 = fma(scale, dot_iq3_s_sub(w0 + bo, ib, xp, iqGrid, gridBase), a0);
      a1 = fma(scale, dot_iq3_s_sub(w1 + bo, ib, xp, iqGrid, gridBase), a1);
      a2 = fma(scale, dot_iq3_s_sub(w2 + bo, ib, xp, iqGrid, gridBase), a2);
      a3 = fma(scale, dot_iq3_s_sub(w3 + bo, ib, xp, iqGrid, gridBase), a3);
    }
    return;
  }
  if (kFmt == 4u) {
    uint totalSub = numBlocks * 4u;
    for (uint s = lane; s < totalSub; s += 32u) {
      uint b = s >> 2u; uint sp = s & 3u;
      device const float* xp = xRow + b * 256u + sp * 64u;
      uint bo = b * 144u;
      a0 = fma(scale, dot_q4_k_subpair(w0 + bo, sp, xp), a0);
      a1 = fma(scale, dot_q4_k_subpair(w1 + bo, sp, xp), a1);
      a2 = fma(scale, dot_q4_k_subpair(w2 + bo, sp, xp), a2);
      a3 = fma(scale, dot_q4_k_subpair(w3 + bo, sp, xp), a3);
    }
    return;
  }
  if (kFmt == 5u) {
    uint totalSub = numBlocks * 4u;
    for (uint s = lane; s < totalSub; s += 32u) {
      uint b = s >> 2u; uint sp = s & 3u;
      device const float* xp = xRow + b * 256u + sp * 64u;
      uint bo = b * 176u;
      a0 = fma(scale, dot_q5_k_subpair(w0 + bo, sp, xp), a0);
      a1 = fma(scale, dot_q5_k_subpair(w1 + bo, sp, xp), a1);
      a2 = fma(scale, dot_q5_k_subpair(w2 + bo, sp, xp), a2);
      a3 = fma(scale, dot_q5_k_subpair(w3 + bo, sp, xp), a3);
    }
    return;
  }
  if (kFmt == 10u) {
    uint totalSub = numBlocks * 8u;
    for (uint s = lane; s < totalSub; s += 32u) {
      uint b = s >> 3u; uint ib = s & 7u;
      device const float* xp = xRow + b * 256u + ib * 32u;
      uint bo = b * 136u;
      a0 = fma(scale, dot_iq4_xs_sub(w0 + bo, ib, xp), a0);
      a1 = fma(scale, dot_iq4_xs_sub(w1 + bo, ib, xp), a1);
      a2 = fma(scale, dot_iq4_xs_sub(w2 + bo, ib, xp), a2);
      a3 = fma(scale, dot_iq4_xs_sub(w3 + bo, ib, xp), a3);
    }
    return;
  }
}

// kGUCols (1 または 2) 出力列 × (Gate + Up) 同時計算（IQ3_XXS/IQ3_S/IQ4_XS は 2 列/SG = 4 行共有 x で
// sGrid ロード・バリア回数を半減し、Q4_K/Q5_K/Q6_K は 1 列/SG でレジスタスピルを防止）
template <uint kFmt, uint kGUCols>
kernel void moe_gate_up_silu_t(
    device const float* xData [[buffer(0)]],
    device const uint8_t* gateBytes [[buffer(1)]],
    device const uint8_t* upBytes [[buffer(2)]],
    device const uint32_t* topkPacked [[buffer(3)]],
    device float* yData [[buffer(4)]],
    device const uint32_t* iqGrid [[buffer(5)]],
    constant IndirectGateUpParams& pc [[buffer(6)]],
    uint2 tgId [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint simdId [[simdgroup_index_in_threadgroup]]) {
  constexpr uint kGridSize = (kFmt == 14u) ? 256u : ((kFmt == 15u) ? 512u : ((kFmt == 13u) ? 2048u : 1u));
  threadgroup uint32_t sGrid[kGridSize];
  constexpr uint kIQ4Size = (kFmt == 10u) ? 16u : 1u;
  threadgroup float sIQ4[kIQ4Size];
  if (kFmt == 14u) {
    sGrid[tid] = iqGrid[3584u + tid];
    sGrid[tid + 128u] = iqGrid[3584u + tid + 128u];
    threadgroup_barrier(mem_flags::mem_threadgroup);
  } else if (kFmt == 15u) {
    for (uint i = tid; i < 512u; i += 128u) sGrid[i] = iqGrid[3840u + i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
  } else if (kFmt == 13u) {
    for (uint i = tid; i < 2048u; i += 128u) sGrid[i] = iqGrid[1536u + i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
  } else if (kFmt == 10u) {
    if (tid < 16u) sIQ4[tid] = float(kIQ4NLValues[tid]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  uint col0 = (tgId.x * 4u + simdId) * kGUCols;
  uint slot = tgId.y;
  uint totalSlots = pc.seqLen * pc.topK;
  if (col0 >= pc.outFeatures || slot >= totalSlots) return;

  uint tok = slot / pc.topK;
  uint kSlot = slot % pc.topK;
  uint expertIdx = topkPacked[tok * (2u * pc.topK) + kSlot];
  device const float* xRow = xData + pc.xOffset + size_t(tok) * size_t(pc.inFeatures);
  device const uint8_t* gRow0 = gateBytes + size_t(pc.gateByteOffset)
    + size_t(expertIdx) * size_t(pc.gateExpertStride) + size_t(col0) * size_t(pc.gateRowByteSize);
  device const uint8_t* uRow0 = upBytes + size_t(pc.upByteOffset)
    + size_t(expertIdx) * size_t(pc.upExpertStride) + size_t(col0) * size_t(pc.upRowByteSize);

  if (kGUCols == 2u) {
    bool hasCol1 = (col0 + 1u) < pc.outFeatures;
    device const uint8_t* gRow1 = hasCol1 ? (gRow0 + pc.gateRowByteSize) : gRow0;
    device const uint8_t* uRow1 = hasCol1 ? (uRow0 + pc.upRowByteSize) : uRow0;
    float ag0 = 0.0f, au0 = 0.0f, ag1 = 0.0f, au1 = 0.0f;
    if (kFmt == 14u || kFmt == 15u) {
      eval_quant_dot_2row_nosum_t<kFmt>(gRow0, uRow0, xRow, sGrid, 0u, pc.inFeatures, lane, ag0, au0);
      if (hasCol1) eval_quant_dot_2row_nosum_t<kFmt>(gRow1, uRow1, xRow, sGrid, 0u, pc.inFeatures, lane, ag1, au1);
    } else {
      eval_quant_dot_2row_nosum_t<kFmt>(gRow0, uRow0, xRow, iqGrid, 0u, pc.inFeatures, lane, ag0, au0);
      if (hasCol1) eval_quant_dot_2row_nosum_t<kFmt>(gRow1, uRow1, xRow, iqGrid, 0u, pc.inFeatures, lane, ag1, au1);
    }
    ag0 = simd_sum(ag0); au0 = simd_sum(au0);
    if (hasCol1) { ag1 = simd_sum(ag1); au1 = simd_sum(au1); }
    if (lane == 0u) {
      size_t yBase = pc.yOffset + size_t(slot) * size_t(pc.outFeatures) + col0;
      yData[yBase] = (ag0 / (1.0f + exp(-ag0))) * au0;
      if (hasCol1) yData[yBase + 1u] = (ag1 / (1.0f + exp(-ag1))) * au1;
    }
    return;
  }

  float ag = 0.0f, au = 0.0f;
  if (kFmt == 14u || kFmt == 15u) {
    eval_quant_dot_2row_nosum_t<kFmt>(gRow0, uRow0, xRow, sGrid, 0u, pc.inFeatures, lane, ag, au);
  } else if (kFmt == 10u && (pc.inFeatures >> 8u) >= 4u) {
    uint totalSub = (pc.inFeatures >> 8u) * 8u;
    for (uint s = lane; s < totalSub; s += 32u) {
      uint b = s >> 3u; uint ib = s & 7u;
      dot_iq4_xs_sub_2col_sram(gRow0 + b * 136u, uRow0 + b * 136u, ib, xRow + b * 256u + ib * 32u, sIQ4, ag, au);
    }
  } else if (kFmt == 13u) {
    uint numBlocks = pc.inFeatures >> 8u;
    if (numBlocks >= 4u) {
      uint totalSub = numBlocks * 8u;
      for (uint s = lane; s < totalSub; s += 32u) {
        uint b = s >> 3u; uint ib = s & 7u;
        dot_iq2_s_sub_2col(gRow0 + b * 82u, uRow0 + b * 82u, ib, xRow + b * 256u + ib * 32u, sGrid, 0u, ag, au);
      }
    } else {
      ag = eval_quant_dot_lane_nosum_t<13u>(gRow0, xRow, iqGrid, pc.inFeatures, lane);
      au = eval_quant_dot_lane_nosum_t<13u>(uRow0, xRow, iqGrid, pc.inFeatures, lane);
    }
  } else {
    eval_quant_dot_2row_nosum_t<kFmt>(gRow0, uRow0, xRow, iqGrid, 0u, pc.inFeatures, lane, ag, au);
  }
  ag = simd_sum(ag);
  au = simd_sum(au);
  if (lane == 0u) {
    yData[pc.yOffset + size_t(slot) * size_t(pc.outFeatures) + col0] = (ag / (1.0f + exp(-ag))) * au;
  }
}

// kCols (2 または 4) 出力列同時＋topK ループ内の simd_sum ゼロ＋IQ3_S/IQ3_XXS threadgroup SRAM LUT キャッシュ！
template <uint kRFmt, uint kCols>
kernel void moe_down_reduce_shared_t(
    device const float* routedAct [[buffer(0)]],
    device const uint8_t* routedWBytes [[buffer(1)]],
    device const uint32_t* topkPacked [[buffer(2)]],
    device const float* sharedAct [[buffer(3)]],
    device const uint8_t* sharedWBytes [[buffer(4)]],
    device const float* sharedGateLogits [[buffer(5)]],
    device float* outData [[buffer(6)]],
    device const uint32_t* iqGrid [[buffer(7)]],
    constant MoEDownReduceSharedParams& pc [[buffer(8)]],
    uint2 tgId [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint simdId [[simdgroup_index_in_threadgroup]]) {
  constexpr uint kGridSize = (kRFmt == 14u) ? 256u : ((kRFmt == 15u) ? 512u : 1u);
  threadgroup uint32_t sGrid[kGridSize];
  if (kRFmt == 14u) {
    sGrid[tid] = iqGrid[3584u + tid];
    sGrid[tid + 128u] = iqGrid[3584u + tid + 128u];
    threadgroup_barrier(mem_flags::mem_threadgroup);
  } else if (kRFmt == 15u) {
    for (uint i = tid; i < 512u; i += 128u) sGrid[i] = iqGrid[3840u + i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  uint col0 = (tgId.x * 4u + simdId) * kCols;
  uint tok = tgId.y;
  if (col0 >= pc.hiddenSize || tok >= pc.seqLen) return;
  uint nCols = min(kCols, pc.hiddenSize - col0);

  uint packedBase = tok * (2u * pc.topK);
  float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
  size_t colByteOff = size_t(col0) * size_t(pc.routedRowByteSize);

  // 高速並列 Expert 経路 (routedInterDim == 512):
  // - Q5_K / Q4_K (8 subpairs/row): 32 レーンで 4 Expert を同時並列処理（スケール復号 8× 削減 + 4× MLP）
  // - IQ3_S / IQ3_XXS (16 sub32s/row): 32 レーンで 2 Expert を同時並列処理（ヘッダ復号 4× 削減 + 4 列共有 x）
  if (pc.routedInterDim == 512u && kCols == 2u && (kRFmt == 5u || kRFmt == 4u)) {
    uint kIn4 = lane >> 3u;
    uint spAll = lane & 7u;
    uint b = spAll >> 2u;
    uint sp = spAll & 3u;
    uint blkBytes = (kRFmt == 5u) ? 176u : 144u;
    for (uint kBase = 0u; kBase < pc.topK; kBase += 4u) {
      uint k = kBase + kIn4;
      if (k < pc.topK) {
        float w = as_type<float>(topkPacked[packedBase + pc.topK + k]);
        if (w != 0.0f) {
          uint expertIdx = topkPacked[packedBase + k];
          uint slot = tok * pc.topK + k;
          device const float* xp = routedAct + pc.routedActOffset + size_t(slot) * 512u + b * 256u + sp * 64u;
          device const uint8_t* w0 = routedWBytes + size_t(pc.routedWByteOffset)
            + size_t(expertIdx) * size_t(pc.routedExpertStride) + colByteOff + b * blkBytes;
          device const uint8_t* w1 = (nCols > 1u) ? (w0 + pc.routedRowByteSize) : w0;
          float d0 = 0.0f, d1 = 0.0f;
          if (kRFmt == 5u) {
            dot_q5_k_subpair_2col(w0, w1, sp, xp, d0, d1);
          } else {
            dot_q4_k_subpair_2col(w0, w1, sp, xp, d0, d1);
          }
          a0 = fma(w, d0, a0);
          a1 = fma(w, d1, a1);
        }
      }
    }
  } else if (pc.routedInterDim == 512u && kCols == 2u && (kRFmt == 15u || kRFmt == 14u)) {
    uint kIn2 = lane >> 4u;
    uint subAll = lane & 15u;
    uint b = subAll >> 3u;
    uint ib = subAll & 7u;
    uint blkBytes = (kRFmt == 15u) ? 110u : 98u;
    for (uint kBase = 0u; kBase < pc.topK; kBase += 2u) {
      uint k = kBase + kIn2;
      if (k < pc.topK) {
        float w = as_type<float>(topkPacked[packedBase + pc.topK + k]);
        if (w != 0.0f) {
          uint expertIdx = topkPacked[packedBase + k];
          uint slot = tok * pc.topK + k;
          device const float* xp = routedAct + pc.routedActOffset + size_t(slot) * 512u + b * 256u + ib * 32u;
          device const uint8_t* w0 = routedWBytes + size_t(pc.routedWByteOffset)
            + size_t(expertIdx) * size_t(pc.routedExpertStride) + colByteOff + b * blkBytes;
          device const uint8_t* w1 = (nCols > 1u) ? (w0 + pc.routedRowByteSize) : w0;
          float d0 = 0.0f, d1 = 0.0f;
          if (kRFmt == 15u) {
            dot_iq3_s_sub_2col(w0, w1, ib, xp, sGrid, 0u, d0, d1);
          } else {
            dot_iq3_xxs_sub_2col(w0, w1, ib, xp, sGrid, 0u, d0, d1);
          }
          a0 = fma(w, d0, a0);
          a1 = fma(w, d1, a1);
        }
      }
    }
  } else {
    for (uint k = 0u; k < pc.topK; ++k) {
      float w = as_type<float>(topkPacked[packedBase + pc.topK + k]);
      if (w == 0.0f) continue;
      uint expertIdx = topkPacked[packedBase + k];
      uint slot = tok * pc.topK + k;
      device const float* xRow = routedAct + pc.routedActOffset + size_t(slot) * size_t(pc.routedInterDim);
      device const uint8_t* w0 = routedWBytes + size_t(pc.routedWByteOffset)
        + size_t(expertIdx) * size_t(pc.routedExpertStride) + colByteOff;
      device const uint8_t* w1 = (nCols > 1u) ? (w0 + pc.routedRowByteSize) : w0;
      if (kCols == 2u) {
        float d0 = 0.0f, d1 = 0.0f;
        eval_quant_dot_2row_nosum_t<kRFmt>(w0, w1, xRow, iqGrid, 0u, pc.routedInterDim, lane, d0, d1);
        a0 = fma(w, d0, a0);
        a1 = fma(w, d1, a1);
      } else {
        device const uint8_t* w2 = (nCols > 2u) ? (w1 + pc.routedRowByteSize) : w0;
        device const uint8_t* w3 = (nCols > 3u) ? (w2 + pc.routedRowByteSize) : w0;
        if (kRFmt == 14u || kRFmt == 15u) {
          eval_quant_dot_4row_nosum_t<kRFmt>(w0, w1, w2, w3, xRow, sGrid, 0u, pc.routedInterDim, lane, w, a0, a1, a2, a3);
        } else if (kRFmt == 13u) {
          a0 = fma(w, eval_quant_dot_lane_nosum_t<13u>(w0, xRow, iqGrid, pc.routedInterDim, lane), a0);
          if (nCols > 1u) a1 = fma(w, eval_quant_dot_lane_nosum_t<13u>(w1, xRow, iqGrid, pc.routedInterDim, lane), a1);
          if (nCols > 2u) a2 = fma(w, eval_quant_dot_lane_nosum_t<13u>(w2, xRow, iqGrid, pc.routedInterDim, lane), a2);
          if (nCols > 3u) a3 = fma(w, eval_quant_dot_lane_nosum_t<13u>(w3, xRow, iqGrid, pc.routedInterDim, lane), a3);
        } else {
          eval_quant_dot_4row_nosum_t<kRFmt>(w0, w1, w2, w3, xRow, iqGrid, 0u, pc.routedInterDim, lane, w, a0, a1, a2, a3);
        }
      }
    }
  }

  float sGate = 1.0f / (1.0f + exp(-sharedGateLogits[pc.sharedGateLogitOffset + tok]));
  device const float* sxRow = sharedAct + pc.sharedActOffset + size_t(tok) * size_t(pc.sharedInterDim);
  device const uint8_t* sw0 = sharedWBytes + size_t(pc.sharedWByteOffset) + size_t(col0) * size_t(pc.sharedRowByteSize);
  device const uint8_t* sw1 = (nCols > 1u) ? (sw0 + pc.sharedRowByteSize) : sw0;
  if (kCols == 2u) {
    if (pc.sharedFormatCode == 3u) {
      uint totalSub = (pc.sharedInterDim >> 5u) * 4u;
      for (uint s = lane; s < totalSub; s += 32u) {
        uint b = s >> 2u;
        uint off = (s & 3u) << 3u;
        device const float* xp = sxRow + b * 32u + off;
        float4 xv0 = *reinterpret_cast<device const float4*>(xp);
        float4 xv1 = *reinterpret_cast<device const float4*>(xp + 4u);
        uint bo = b * 34u;
        uint qo = bo + 2u + off;
        ushort4 r0 = *reinterpret_cast<device const packed_ushort4*>(sw0 + qo);
        a0 = fma(sGate * read_f16_le(sw0 + bo), dot(float4(as_type<char4>(r0.xy)), xv0) + dot(float4(as_type<char4>(r0.zw)), xv1), a0);
        if (nCols > 1u) {
          ushort4 r1 = *reinterpret_cast<device const packed_ushort4*>(sw1 + qo);
          a1 = fma(sGate * read_f16_le(sw1 + bo), dot(float4(as_type<char4>(r1.xy)), xv0) + dot(float4(as_type<char4>(r1.zw)), xv1), a1);
        }
      }
    } else if (pc.sharedFormatCode == 5u) {
      float d0 = 0.0f, d1 = 0.0f;
      eval_quant_dot_2row_nosum_t<5u>(sw0, sw1, sxRow, iqGrid, 0u, pc.sharedInterDim, lane, d0, d1);
      a0 = fma(sGate, d0, a0); a1 = fma(sGate, d1, a1);
    } else if (pc.sharedFormatCode == 4u) {
      float d0 = 0.0f, d1 = 0.0f;
      eval_quant_dot_2row_nosum_t<4u>(sw0, sw1, sxRow, iqGrid, 0u, pc.sharedInterDim, lane, d0, d1);
      a0 = fma(sGate, d0, a0); a1 = fma(sGate, d1, a1);
    } else if (pc.sharedFormatCode == 6u) {
      float d0 = 0.0f, d1 = 0.0f;
      eval_quant_dot_2row_nosum_t<6u>(sw0, sw1, sxRow, iqGrid, 0u, pc.sharedInterDim, lane, d0, d1);
      a0 = fma(sGate, d0, a0); a1 = fma(sGate, d1, a1);
    } else {
      float s0 = eval_quant_dot_lane(sw0, sxRow, iqGrid, pc.sharedInterDim, pc.sharedFormatCode, lane);
      float s1 = (nCols > 1u) ? eval_quant_dot_lane(sw1, sxRow, iqGrid, pc.sharedInterDim, pc.sharedFormatCode, lane) : 0.0f;
      if (lane == 0u) { a0 = fma(sGate, s0, a0); a1 = fma(sGate, s1, a1); }
    }
  } else {
    device const uint8_t* sw2 = (nCols > 2u) ? (sw1 + pc.sharedRowByteSize) : sw0;
    device const uint8_t* sw3 = (nCols > 3u) ? (sw2 + pc.sharedRowByteSize) : sw0;
    if (pc.sharedFormatCode == 3u) {
      eval_quant_dot_4row_nosum_t<3u>(sw0, sw1, sw2, sw3, sxRow, iqGrid, 0u, pc.sharedInterDim, lane, sGate, a0, a1, a2, a3);
    } else if (pc.sharedFormatCode == 5u) {
      eval_quant_dot_4row_nosum_t<5u>(sw0, sw1, sw2, sw3, sxRow, iqGrid, 0u, pc.sharedInterDim, lane, sGate, a0, a1, a2, a3);
    } else if (pc.sharedFormatCode == 4u) {
      eval_quant_dot_4row_nosum_t<4u>(sw0, sw1, sw2, sw3, sxRow, iqGrid, 0u, pc.sharedInterDim, lane, sGate, a0, a1, a2, a3);
    } else if (pc.sharedFormatCode == 6u) {
      eval_quant_dot_4row_nosum_t<6u>(sw0, sw1, sw2, sw3, sxRow, iqGrid, 0u, pc.sharedInterDim, lane, sGate, a0, a1, a2, a3);
    } else {
      float s0 = eval_quant_dot_lane(sw0, sxRow, iqGrid, pc.sharedInterDim, pc.sharedFormatCode, lane);
      float s1 = (nCols > 1u) ? eval_quant_dot_lane(sw1, sxRow, iqGrid, pc.sharedInterDim, pc.sharedFormatCode, lane) : 0.0f;
      float s2 = (nCols > 2u) ? eval_quant_dot_lane(sw2, sxRow, iqGrid, pc.sharedInterDim, pc.sharedFormatCode, lane) : 0.0f;
      float s3 = (nCols > 3u) ? eval_quant_dot_lane(sw3, sxRow, iqGrid, pc.sharedInterDim, pc.sharedFormatCode, lane) : 0.0f;
      if (lane == 0u) {
        a0 = fma(sGate, s0, a0);
        a1 = fma(sGate, s1, a1);
        a2 = fma(sGate, s2, a2);
        a3 = fma(sGate, s3, a3);
      }
    }
  }

  a0 = simd_sum(a0);
  if (nCols > 1u) a1 = simd_sum(a1);
  if (kCols == 4u && nCols > 2u) a2 = simd_sum(a2);
  if (kCols == 4u && nCols > 3u) a3 = simd_sum(a3);
  if (lane == 0u) {
    size_t dstBase = pc.outOffset + size_t(tok) * size_t(pc.hiddenSize) + col0;
    outData[dstBase + 0u] = a0;
    if (nCols > 1u) outData[dstBase + 1u] = a1;
    if (kCols == 4u && nCols > 2u) outData[dstBase + 2u] = a2;
    if (kCols == 4u && nCols > 3u) outData[dstBase + 3u] = a3;
  }
}

#define INSTANTIATE_MOE_DEC(FMT_ID, GU_COLS, DN_COLS, GU_NAME, DN_NAME) \
  template [[host_name(GU_NAME)]] kernel void moe_gate_up_silu_t<FMT_ID, GU_COLS>( \
    device const float*, device const uint8_t*, device const uint8_t*, \
    device const uint32_t*, device float*, device const uint32_t*, \
    constant IndirectGateUpParams&, uint2, uint, uint, uint); \
  template [[host_name(DN_NAME)]] kernel void moe_down_reduce_shared_t<FMT_ID, DN_COLS>( \
    device const float*, device const uint8_t*, device const uint32_t*, \
    device const float*, device const uint8_t*, device const float*, \
    device float*, device const uint32_t*, constant MoEDownReduceSharedParams&, uint2, uint, uint, uint);

INSTANTIATE_MOE_DEC(4u, 1u, 2u, "moe_gu_dec_q4_k", "moe_dn_dec_q4_k")
INSTANTIATE_MOE_DEC(5u, 1u, 2u, "moe_gu_dec_q5_k", "moe_dn_dec_q5_k")
INSTANTIATE_MOE_DEC(6u, 1u, 2u, "moe_gu_dec_q6_k", "moe_dn_dec_q6_k")
INSTANTIATE_MOE_DEC(10u, 1u, 2u, "moe_gu_dec_iq4_xs", "moe_dn_dec_iq4_xs")
INSTANTIATE_MOE_DEC(13u, 1u, 4u, "moe_gu_dec_iq2_s", "moe_dn_dec_iq2_s")
INSTANTIATE_MOE_DEC(14u, 1u, 2u, "moe_gu_dec_iq3_xxs", "moe_dn_dec_iq3_xxs")
INSTANTIATE_MOE_DEC(15u, 1u, 2u, "moe_gu_dec_iq3_s", "moe_dn_dec_iq3_s")
