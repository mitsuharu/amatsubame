// Attention & Lightning Indexer Metal compute kernels:
// - fusedAttnQKVSplitNormRoPE
// - causalGQAAttention (FP32 / FP16 / Q8_0 KV, online softmax, plus Split-K FlashDecoding)
// - Lightning Indexer group pooling, scoring, top-K selection, and Sparse Causal GQA

struct AttnQKVPrepParams {
  uint seqLen;
  uint numHeads;
  uint numKVHeads;
  uint headDim;
  uint rotaryDim;
  int posBase;
  float logRopeTheta;
  float eps;
  float weightOffset;
  uint qkvOffset;
  uint qNormOffset;
  uint kNormOffset;
  uint qOutOffset;
  uint kOutOffset;
  uint vOutOffset;
  uint gateOutOffset;
};

kernel void attn_qkv_split_norm_rope_f32(
    device const float* qkvData [[buffer(0)]],
    device const float* qNormW [[buffer(1)]],
    device const float* kNormW [[buffer(2)]],
    device float* qOut [[buffer(3)]],
    device float* kOut [[buffer(4)]],
    device float* vOut [[buffer(5)]],
    device float* gateOut [[buffer(6)]],
    constant AttnQKVPrepParams& pc [[buffer(7)]],
    uint2 tgId [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simdLane [[thread_index_in_simdgroup]],
    uint simdId [[simdgroup_index_in_threadgroup]]) {
  uint wg = tgId.x;
  uint t = tgId.y;
  if (t >= pc.seqLen) return;

  uint qGateDim = pc.numHeads * pc.headDim * 2u;
  uint kvDim = pc.numKVHeads * pc.headDim;
  uint rowStride = qGateDim + kvDim * 2u;
  uint rowBase = pc.qkvOffset + t * rowStride;
  uint halfRot = pc.rotaryDim >> 1u;

  threadgroup float warpSums[8];
  threadgroup float sVal[256];
  bool cached = (pc.headDim <= 256u);

  if (wg < pc.numHeads) {
    uint h = wg;
    uint srcQBase = rowBase + h * (pc.headDim * 2u);
    uint srcGateBase = srcQBase + pc.headDim;
    uint dstQBase = pc.qOutOffset + (t * pc.numHeads + h) * pc.headDim;
    uint dstGateBase = pc.gateOutOffset + (t * pc.numHeads + h) * pc.headDim;

    float partial = 0.0f;
    for (uint d = tid; d < pc.headDim; d += 256u) {
      float qv = qkvData[srcQBase + d];
      partial = fma(qv, qv, partial);
      if (cached) sVal[d] = qv;
      gateOut[dstGateBase + d] = qkvData[srcGateBase + d];
    }
    partial = simd_sum(partial);
    if (simdLane == 0u) warpSums[simdId] = partial;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = (warpSums[0] + warpSums[1]) + (warpSums[2] + warpSums[3])
      + (warpSums[4] + warpSums[5]) + (warpSums[6] + warpSums[7]);
    float invRms = rsqrt(total / float(pc.headDim) + pc.eps);
    float pos = float(pc.posBase + int(t));

    for (uint d = tid; d < pc.headDim; d += 256u) {
      if (d < halfRot) {
        float w0 = pc.weightOffset + qNormW[pc.qNormOffset + d];
        float w1 = pc.weightOffset + qNormW[pc.qNormOffset + halfRot + d];
        float raw0 = cached ? sVal[d] : qkvData[srcQBase + d];
        float raw1 = cached ? sVal[halfRot + d] : qkvData[srcQBase + halfRot + d];
        float x0 = raw0 * invRms * w0;
        float x1 = raw1 * invRms * w1;
        float angle = pos * exp(-(float(2u * d) / float(pc.rotaryDim)) * pc.logRopeTheta);
        float c = cos(angle);
        float s = sin(angle);
        qOut[dstQBase + d] = x0 * c - x1 * s;
        qOut[dstQBase + halfRot + d] = x1 * c + x0 * s;
      } else if (d >= pc.rotaryDim) {
        float w = pc.weightOffset + qNormW[pc.qNormOffset + d];
        float raw = cached ? sVal[d] : qkvData[srcQBase + d];
        qOut[dstQBase + d] = raw * invRms * w;
      }
    }
  } else if (wg < pc.numHeads + pc.numKVHeads) {
    uint kh = wg - pc.numHeads;
    uint srcKBase = rowBase + qGateDim + kh * pc.headDim;
    uint dstKBase = pc.kOutOffset + (t * pc.numKVHeads + kh) * pc.headDim;

    float partial = 0.0f;
    for (uint d = tid; d < pc.headDim; d += 256u) {
      float kv = qkvData[srcKBase + d];
      partial = fma(kv, kv, partial);
      if (cached) sVal[d] = kv;
    }
    partial = simd_sum(partial);
    if (simdLane == 0u) warpSums[simdId] = partial;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = (warpSums[0] + warpSums[1]) + (warpSums[2] + warpSums[3])
      + (warpSums[4] + warpSums[5]) + (warpSums[6] + warpSums[7]);
    float invRms = rsqrt(total / float(pc.headDim) + pc.eps);
    float pos = float(pc.posBase + int(t));

    for (uint d = tid; d < pc.headDim; d += 256u) {
      if (d < halfRot) {
        float w0 = pc.weightOffset + kNormW[pc.kNormOffset + d];
        float w1 = pc.weightOffset + kNormW[pc.kNormOffset + halfRot + d];
        float raw0 = cached ? sVal[d] : qkvData[srcKBase + d];
        float raw1 = cached ? sVal[halfRot + d] : qkvData[srcKBase + halfRot + d];
        float x0 = raw0 * invRms * w0;
        float x1 = raw1 * invRms * w1;
        float angle = pos * exp(-(float(2u * d) / float(pc.rotaryDim)) * pc.logRopeTheta);
        float c = cos(angle);
        float s = sin(angle);
        kOut[dstKBase + d] = x0 * c - x1 * s;
        kOut[dstKBase + halfRot + d] = x1 * c + x0 * s;
      } else if (d >= pc.rotaryDim) {
        float w = pc.weightOffset + kNormW[pc.kNormOffset + d];
        float raw = cached ? sVal[d] : qkvData[srcKBase + d];
        kOut[dstKBase + d] = raw * invRms * w;
      }
    }
  } else {
    uint vh = wg - (pc.numHeads + pc.numKVHeads);
    if (vh >= pc.numKVHeads) return;
    uint srcVBase = rowBase + qGateDim + kvDim + vh * pc.headDim;
    uint dstVBase = pc.vOutOffset + (t * pc.numKVHeads + vh) * pc.headDim;
    for (uint d = tid; d < pc.headDim; d += 256u) {
      vOut[dstVBase + d] = qkvData[srcVBase + d];
    }
  }
}

inline float load_kv_elem(
    device const uint8_t* kvBytes,
    uint kvMode, // 0=F32, 1=F16, 2=Q8_0
    uint baseByteOffset,
    uint rowIndex, // t * numKVHeads + kh
    uint headDim,
    uint d) {
  if (kvMode == 0u) {
    device const float* ptr = reinterpret_cast<device const float*>(kvBytes + baseByteOffset);
    return ptr[rowIndex * headDim + d];
  } else if (kvMode == 1u) {
    device const half* ptr = reinterpret_cast<device const half*>(kvBytes + baseByteOffset);
    return float(ptr[rowIndex * headDim + d]);
  } else {
    uint blocksPerRow = headDim >> 5u;
    uint qBytes = headDim;
    uint scaleBytes = (blocksPerRow * 2u + 15u) & ~15u;
    uint rowStrideBytes = qBytes + scaleBytes;
    device const uint8_t* rowPtr = kvBytes + baseByteOffset + size_t(rowIndex) * size_t(rowStrideBytes);
    int8_t qi = int8_t(rowPtr[d]);
    float sc = read_f16_le(rowPtr + qBytes + (d >> 5u) * 2u);
    return float(qi) * sc;
  }
}

struct GQAParams {
  uint seqLen;
  uint numQHeads;
  uint numKVHeads;
  uint headDim;
  uint totalKVLen;
  uint pastLen;
  float scale;
  uint kvMode; // 0=F32, 1=F16, 2=Q8_0
  uint qOffset;      // float elements
  uint kByteOffset;  // bytes
  uint vByteOffset;  // bytes
  uint outOffset;    // float elements
  uint numSplits;
  uint budgetGroups;
  uint compressRatio;
  uint selectedStride;
};

inline float4 load_kv_vec4(
    device const uint8_t* kvBytes,
    uint kvMode,
    uint baseByteOffset,
    uint rowIndex,
    uint headDim,
    uint d0) {
  if (kvMode == 1u) { // F16 (最頻出: 8B half4 コアレス一括ロード)
    device const half* ptr = reinterpret_cast<device const half*>(kvBytes + baseByteOffset)
      + size_t(rowIndex) * size_t(headDim) + d0;
    return float4(*reinterpret_cast<device const half4*>(ptr));
  } else if (kvMode == 0u) { // F32 (16B float4 一括ロード)
    device const float* ptr = reinterpret_cast<device const float*>(kvBytes + baseByteOffset)
      + size_t(rowIndex) * size_t(headDim) + d0;
    return *reinterpret_cast<device const float4*>(ptr);
  } else { // Q8_0 (4B packed_char4 一括ロード)
    uint blocksPerRow = headDim >> 5u;
    uint qBytes = headDim;
    uint scaleBytes = (blocksPerRow * 2u + 15u) & ~15u;
    uint rowStrideBytes = qBytes + scaleBytes;
    device const uint8_t* rowPtr = kvBytes + baseByteOffset + size_t(rowIndex) * size_t(rowStrideBytes);
    float sc = read_f16_le(rowPtr + qBytes + (d0 >> 5u) * 2u);
    return float4(char4(*reinterpret_cast<device const packed_char4*>(rowPtr + d0))) * sc;
  }
}

// ゼロバリア 1-Simdgroup FlashAttention カーネル（Prefill / 短〜中コンテキスト）:
// 1 Threadgroup (128 threads = 4 simdgroups) = 4 つの qHead を独立並列実行。
// 各レーンが最大 8 要素（2x float4: d0 = lane*4, d1 = lane*4 + 128）を完全レジスタ常駐し、
// 全リダクションをハードウェア 1 サイクル simd_sum で完結させることで KV ループ内の
// threadgroup_barrier を完全にゼロ化する！
kernel void gqa_attention_f32(
    device const float* qData [[buffer(0)]],
    device const uint8_t* kBytes [[buffer(1)]],
    device const uint8_t* vBytes [[buffer(2)]],
    device float* outData [[buffer(3)]],
    constant GQAParams& pc [[buffer(4)]],
    uint2 tgId [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint simdId [[simdgroup_index_in_threadgroup]]) {
  uint qh = tgId.x * 4u + simdId;
  uint qi = tgId.y;
  if (qh >= pc.numQHeads || qi >= pc.seqLen) return;

  uint gqaGroup = pc.numQHeads / pc.numKVHeads;
  uint kh = qh / gqaGroup;
  uint validKV = min(pc.pastLen + qi + 1u, pc.totalKVLen);
  uint qBase = pc.qOffset + (qi * pc.numQHeads + qh) * pc.headDim;

  uint d0 = lane * 4u;
  uint d1 = d0 + 128u;
  bool has0 = (d0 < pc.headDim);
  bool has1 = (d1 < pc.headDim);

  float4 q0 = float4(0.0f);
  float4 q1 = float4(0.0f);
  if (has0) q0 = *reinterpret_cast<device const float4*>(qData + qBase + d0);
  if (has1) q1 = *reinterpret_cast<device const float4*>(qData + qBase + d1);

  float4 acc0 = float4(0.0f);
  float4 acc1 = float4(0.0f);
  float m = -INFINITY;
  float l = 0.0f;

  for (uint kv = 0u; kv < validKV; ++kv) {
    uint rowIdx = kv * pc.numKVHeads + kh;
    float dotPart = 0.0f;
    if (has0) dotPart += dot(q0, load_kv_vec4(kBytes, pc.kvMode, pc.kByteOffset, rowIdx, pc.headDim, d0));
    if (has1) dotPart += dot(q1, load_kv_vec4(kBytes, pc.kvMode, pc.kByteOffset, rowIdx, pc.headDim, d1));
    float score = simd_sum(dotPart) * pc.scale;

    float mNew = max(m, score);
    float alpha = (m > -1e30f) ? exp(m - mNew) : 0.0f;
    float p = exp(score - mNew);
    l = l * alpha + p;
    if (has0) {
      float4 v0 = load_kv_vec4(vBytes, pc.kvMode, pc.vByteOffset, rowIdx, pc.headDim, d0);
      acc0 = fma(float4(p), v0, acc0 * alpha);
    }
    if (has1) {
      float4 v1 = load_kv_vec4(vBytes, pc.kvMode, pc.vByteOffset, rowIdx, pc.headDim, d1);
      acc1 = fma(float4(p), v1, acc1 * alpha);
    }
    m = mNew;
  }

  float invL = (l > 0.0f) ? (1.0f / l) : 0.0f;
  uint outBase = pc.outOffset + (qi * pc.numQHeads + qh) * pc.headDim;
  if (has0) *reinterpret_cast<device float4*>(outData + outBase + d0) = acc0 * invL;
  if (has1) *reinterpret_cast<device float4*>(outData + outBase + d1) = acc1 * invL;
}

// Decode 特化 1-SG/TG (32 threads) GQA Attention:
// seqLen==1 で numQHeads=16 を 16 TG へ分散し Apple M5 全 10 コアを並列稼働させる。
kernel void gqa_attention_decode_1sg_f32(
    device const float* qData [[buffer(0)]],
    device const uint8_t* kBytes [[buffer(1)]],
    device const uint8_t* vBytes [[buffer(2)]],
    device float* outData [[buffer(3)]],
    constant GQAParams& pc [[buffer(4)]],
    uint2 tgId [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
  uint qh = tgId.x;
  uint qi = tgId.y;
  if (qh >= pc.numQHeads || qi >= pc.seqLen) return;

  uint gqaGroup = pc.numQHeads / pc.numKVHeads;
  uint kh = qh / gqaGroup;
  uint validKV = min(pc.pastLen + qi + 1u, pc.totalKVLen);
  uint qBase = pc.qOffset + (qi * pc.numQHeads + qh) * pc.headDim;

  uint d0 = lane * 4u;
  uint d1 = d0 + 128u;
  bool has0 = (d0 < pc.headDim);
  bool has1 = (d1 < pc.headDim);

  float4 q0 = has0 ? *reinterpret_cast<device const float4*>(qData + qBase + d0) : float4(0.0f);
  float4 q1 = has1 ? *reinterpret_cast<device const float4*>(qData + qBase + d1) : float4(0.0f);
  float4 acc0 = float4(0.0f);
  float4 acc1 = float4(0.0f);
  float m = -INFINITY;
  float l = 0.0f;

  for (uint kv = 0u; kv < validKV; ++kv) {
    uint rowIdx = kv * pc.numKVHeads + kh;
    float dotPart = 0.0f;
    if (has0) dotPart += dot(q0, load_kv_vec4(kBytes, pc.kvMode, pc.kByteOffset, rowIdx, pc.headDim, d0));
    if (has1) dotPart += dot(q1, load_kv_vec4(kBytes, pc.kvMode, pc.kByteOffset, rowIdx, pc.headDim, d1));
    float score = simd_sum(dotPart) * pc.scale;

    float mNew = max(m, score);
    float alpha = (m > -1e30f) ? exp(m - mNew) : 0.0f;
    float p = exp(score - mNew);
    l = l * alpha + p;
    if (has0) acc0 = fma(float4(p), load_kv_vec4(vBytes, pc.kvMode, pc.vByteOffset, rowIdx, pc.headDim, d0), acc0 * alpha);
    if (has1) acc1 = fma(float4(p), load_kv_vec4(vBytes, pc.kvMode, pc.vByteOffset, rowIdx, pc.headDim, d1), acc1 * alpha);
    m = mNew;
  }

  float invL = (l > 0.0f) ? (1.0f / l) : 0.0f;
  uint outBase = pc.outOffset + (qi * pc.numQHeads + qh) * pc.headDim;
  if (has0) *reinterpret_cast<device float4*>(outData + outBase + d0) = acc0 * invL;
  if (has1) *reinterpret_cast<device float4*>(outData + outBase + d1) = acc1 * invL;
}

// Split-K FlashDecoding Stage 1 (Dense, ゼロバリア 1-SG half4 ベクトル化):
// grid = (numQHeads, numSplits, seqLen), threadgroup = 32 threads (1 SG)
// 1 レーンが 2x float4 (d0=lane*4, d1=lane*4+128) をレジスタ保持し、KV ループ内の
// threadgroup_barrier を完全撤廃＋half4 一括ロードで pp64/pp256/pp2048 Decode を大幅高速化する。
kernel void gqa_attention_splitk_stage1_f32(
    device const float* qData [[buffer(0)]],
    device const uint8_t* kBytes [[buffer(1)]],
    device const uint8_t* vBytes [[buffer(2)]],
    device float* partialOut [[buffer(3)]],
    device float* partialLSE [[buffer(4)]], // [seqLen, numQHeads, numSplits, 2] (m, l)
    constant GQAParams& pc [[buffer(5)]],
    uint3 tgId [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
  uint qh = tgId.x;
  uint split = tgId.y;
  uint qi = tgId.z;
  if (qh >= pc.numQHeads || split >= pc.numSplits || qi >= pc.seqLen) return;

  uint gqaGroup = pc.numQHeads / pc.numKVHeads;
  uint kh = qh / gqaGroup;
  uint validKV = min(pc.pastLen + qi + 1u, pc.totalKVLen);
  uint chunk = (validKV + pc.numSplits - 1u) / pc.numSplits;
  uint kvStart = split * chunk;
  uint kvEnd = min(kvStart + chunk, validKV);

  uint qBase = pc.qOffset + (qi * pc.numQHeads + qh) * pc.headDim;
  uint d0 = lane * 4u;
  uint d1 = d0 + 128u;
  bool has0 = (d0 < pc.headDim);
  bool has1 = (d1 < pc.headDim);
  float4 q0 = has0 ? float4(*reinterpret_cast<device const packed_float4*>(qData + qBase + d0)) : float4(0.0f);
  float4 q1 = has1 ? float4(*reinterpret_cast<device const packed_float4*>(qData + qBase + d1)) : float4(0.0f);
  float4 acc0 = float4(0.0f);
  float4 acc1 = float4(0.0f);
  float m = -INFINITY;
  float l = 0.0f;

  for (uint kv = kvStart; kv < kvEnd; ++kv) {
    uint rowIdx = kv * pc.numKVHeads + kh;
    float dotPart = 0.0f;
    if (has0) dotPart += dot(q0, load_kv_vec4(kBytes, pc.kvMode, pc.kByteOffset, rowIdx, pc.headDim, d0));
    if (has1) dotPart += dot(q1, load_kv_vec4(kBytes, pc.kvMode, pc.kByteOffset, rowIdx, pc.headDim, d1));
    float score = simd_sum(dotPart) * pc.scale;

    float mNew = max(m, score);
    float alpha = (m > -1e30f) ? exp(m - mNew) : 0.0f;
    float p = exp(score - mNew);
    l = l * alpha + p;
    if (has0) acc0 = fma(float4(p), load_kv_vec4(vBytes, pc.kvMode, pc.vByteOffset, rowIdx, pc.headDim, d0), acc0 * alpha);
    if (has1) acc1 = fma(float4(p), load_kv_vec4(vBytes, pc.kvMode, pc.vByteOffset, rowIdx, pc.headDim, d1), acc1 * alpha);
    m = mNew;
  }

  uint slot = (qi * pc.numQHeads + qh) * pc.numSplits + split;
  uint outBase = slot * pc.headDim;
  if (has0) *reinterpret_cast<device packed_float4*>(partialOut + outBase + d0) = packed_float4(acc0);
  if (has1) *reinterpret_cast<device packed_float4*>(partialOut + outBase + d1) = packed_float4(acc1);
  if (lane == 0u) {
    partialLSE[slot * 2u + 0u] = m;
    partialLSE[slot * 2u + 1u] = l;
  }
}

// Split-K Stage 2: 1 Simdgroup (32 lanes) = 1 (qi, qh), 2× float4 (8 dims/lane, headDim <= 256)
// globalM と exp(ms - globalM) の冗長計算を 8× 削減し、partialOut / outData を 128-bit float4 一括転送する。
kernel void gqa_attention_splitk_stage2_f32(
    device const float* partialOut [[buffer(0)]],
    device const float* partialLSE [[buffer(1)]],
    device float* outData [[buffer(2)]],
    constant GQAParams& pc [[buffer(3)]],
    uint3 tgId [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
  uint qh = tgId.x;
  uint qi = tgId.y;
  if (qh >= pc.numQHeads || qi >= pc.seqLen) return;

  uint slotBase = (qi * pc.numQHeads + qh) * pc.numSplits;
  float globalM = -INFINITY;
  for (uint s = 0u; s < pc.numSplits; ++s) {
    float l = partialLSE[(slotBase + s) * 2u + 1u];
    if (l > 0.0f) {
      globalM = max(globalM, partialLSE[(slotBase + s) * 2u + 0u]);
    }
  }
  uint d0 = lane * 4u;
  uint d1 = d0 + 128u;
  bool has0 = (d0 < pc.headDim);
  bool has1 = (d1 < pc.headDim);
  float totalL = 0.0f;
  float4 acc0 = float4(0.0f);
  float4 acc1 = float4(0.0f);
  for (uint s = 0u; s < pc.numSplits; ++s) {
    float ms = partialLSE[(slotBase + s) * 2u + 0u];
    float ls = partialLSE[(slotBase + s) * 2u + 1u];
    if (ls > 0.0f) {
      float scale = exp(ms - globalM);
      totalL += ls * scale;
      uint pBase = (slotBase + s) * pc.headDim;
      if (has0) acc0 = fma(float4(*reinterpret_cast<device const packed_float4*>(partialOut + pBase + d0)), scale, acc0);
      if (has1) acc1 = fma(float4(*reinterpret_cast<device const packed_float4*>(partialOut + pBase + d1)), scale, acc1);
    }
  }
  float invL = (totalL > 0.0f) ? (1.0f / totalL) : 0.0f;
  uint oBase = pc.outOffset + (qi * pc.numQHeads + qh) * pc.headDim;
  if (has0) *reinterpret_cast<device packed_float4*>(outData + oBase + d0) = packed_float4(acc0 * invL);
  if (has1) *reinterpret_cast<device packed_float4*>(outData + oBase + d1) = packed_float4(acc1 * invL);
}

// --- Lightning Indexer (Sparse Attention for Long Context > 2048) ---
struct IndexerPoolParams {
  uint startGroup;
  uint groupCount;
  uint compressRatio;
  uint rowDim;
};

kernel void indexer_pool_groups_f32(
    device const float* rawKeys [[buffer(0)]],
    device float* groupKeys [[buffer(1)]],
    constant IndexerPoolParams& pc [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]) {
  uint d = gid.x;
  uint gLocal = gid.y;
  if (d >= pc.rowDim || gLocal >= pc.groupCount) return;
  uint g = pc.startGroup + gLocal;
  uint basePos = g * pc.compressRatio;
  float sum = 0.0f;
  for (uint c = 0u; c < pc.compressRatio; ++c) {
    sum += rawKeys[(basePos + c) * pc.rowDim + d];
  }
  groupKeys[g * pc.rowDim + d] = sum / float(pc.compressRatio);
}

struct IndexerScoreParams {
  uint seqLen;
  uint numGroups;
  uint numQHeads;
  uint numKVHeads;
  uint headDim;
  uint pastLen;
  uint compressRatio;
  float scale;
  uint qOffset;
  uint kOffset;
};

kernel void indexer_score_groups_f32(
    device const float* idxQ [[buffer(0)]],
    device const float* idxGroupK [[buffer(1)]],
    device float* scores [[buffer(2)]],
    constant IndexerScoreParams& pc [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]) {
  uint g = gid.x;
  uint qi = gid.y;
  if (g >= pc.numGroups || qi >= pc.seqLen) return;
  uint validKV = pc.pastLen + qi + 1u;
  if ((g + 1u) * pc.compressRatio > validKV) {
    scores[qi * pc.numGroups + g] = -INFINITY;
    return;
  }
  float invScale = 1.0f / (float(pc.numQHeads) * sqrt(float(pc.headDim)));
  float totalScore = 0.0f;
  for (uint qh = 0u; qh < pc.numQHeads; ++qh) {
    uint kh = qh % pc.numKVHeads;
    uint qBase = pc.qOffset + (qi * pc.numQHeads + qh) * pc.headDim;
    uint kBase = pc.kOffset + (g * pc.numKVHeads + kh) * pc.headDim;
    float dotVal = 0.0f;
    for (uint d = 0u; d < pc.headDim; ++d) {
      dotVal = fma(idxQ[qBase + d], idxGroupK[kBase + d], dotVal);
    }
    if (dotVal > 0.0f) {
      totalScore += dotVal;
    }
  }
  scores[qi * pc.numGroups + g] = totalScore * invScale;
}

struct IndexerSelectParams {
  uint seqLen;
  uint numGroups;
  uint topKGroups;
  uint pastLen;
  uint compressRatio;
};

// 1 Threadgroup (256 threads) = 1 query token qi:
// Selects topKGroups highest-scoring full groups, sorted ascending by group index.
kernel void indexer_select_groups_f32(
    device const float* scores [[buffer(0)]],
    device uint32_t* selectedOut [[buffer(1)]], // [seqLen, topKGroups + 1]: [0]=count, [1..]=sorted group IDs
    constant IndexerSelectParams& pc [[buffer(2)]],
    uint qi [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
  if (qi >= pc.seqLen) return;
  uint validKV = pc.pastLen + qi + 1u;
  uint validGroups = min(pc.numGroups, validKV / pc.compressRatio);
  uint kPick = min(pc.topKGroups, validGroups);
  uint stride = pc.topKGroups + 1u;
  device uint32_t* dst = selectedOut + qi * stride;
  if (tid == 0u) dst[0] = kPick;

  if (kPick == validGroups) {
    for (uint i = tid; i < kPick; i += 256u) {
      dst[1u + i] = i;
    }
    return;
  }

  // 256 スレッド協調 Top-K 選択（budgetGroups <= 512）:
  // 閾値二分探索（24 回の 256-thread count）で O(numGroups / 256) の超高速選択。
  device const float* rowScores = scores + qi * pc.numGroups;
  threadgroup float sMin[256];
  threadgroup float sMax[256];
  threadgroup uint sCount[256];
  threadgroup uint sWriteIdx;

  float lo = INFINITY;
  float hi = -INFINITY;
  for (uint g = tid; g < validGroups; g += 256u) {
    float v = rowScores[g];
    lo = min(lo, v);
    hi = max(hi, v);
  }
  sMin[tid] = lo;
  sMax[tid] = hi;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint st = 128u; st > 0u; st >>= 1u) {
    if (tid < st) {
      sMin[tid] = min(sMin[tid], sMin[tid + st]);
      sMax[tid] = max(sMax[tid], sMax[tid + st]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  lo = sMin[0];
  hi = sMax[0];

  for (uint iter = 0u; iter < 28u; ++iter) {
    float mid = 0.5f * (lo + hi);
    uint cnt = 0u;
    for (uint g = tid; g < validGroups; g += 256u) {
      if (rowScores[g] > mid) cnt++;
    }
    sCount[tid] = cnt;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint st = 128u; st > 0u; st >>= 1u) {
      if (tid < st) sCount[tid] += sCount[tid + st];
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (sCount[0] >= kPick) {
      lo = mid;
    } else {
      hi = mid;
    }
  }

  // tid == 0 が昇順で厳密に kPick 個を書き出す（> hi を優先し、同値は小インデックスでタイブレーク）。
  if (tid == 0u) {
    uint strictCount = 0u;
    for (uint g = 0u; g < validGroups; ++g) {
      if (rowScores[g] > hi) strictCount++;
    }
    uint tieAllowance = (kPick > strictCount) ? (kPick - strictCount) : 0u;
    uint outPos = 0u;
    for (uint g = 0u; g < validGroups && outPos < kPick; ++g) {
      float v = rowScores[g];
      if (v > hi) {
        dst[1u + outPos] = g;
        outPos++;
      } else if (v >= lo && tieAllowance > 0u) {
        dst[1u + outPos] = g;
        outPos++;
        tieAllowance--;
      }
    }
    dst[0] = outPos;
  }
}

// Sparse Causal GQA Attention (Selected groups + trailing tail tokens in the incomplete last group).
kernel void gqa_attention_sparse_f32(
    device const float* qData [[buffer(0)]],
    device const uint8_t* kBytes [[buffer(1)]],
    device const uint8_t* vBytes [[buffer(2)]],
    device const uint32_t* selectedGroups [[buffer(3)]],
    device float* outData [[buffer(4)]],
    constant GQAParams& pc [[buffer(5)]],
    uint2 tgId [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simdLane [[thread_index_in_simdgroup]],
    uint simdId [[simdgroup_index_in_threadgroup]]) {
  uint qh = tgId.x;
  uint qi = tgId.y;
  if (qh >= pc.numQHeads || qi >= pc.seqLen) return;

  uint gqaGroup = pc.numQHeads / pc.numKVHeads;
  uint kh = qh / gqaGroup;
  uint validKV = min(pc.pastLen + qi + 1u, pc.totalKVLen);
  uint fullGroupTokens = (validKV / pc.compressRatio) * pc.compressRatio;
  uint tailTokens = validKV - fullGroupTokens;

  device const uint32_t* sel = selectedGroups + qi * pc.selectedStride;
  uint selCount = sel[0];
  uint totalSelectedTokens = selCount * pc.compressRatio + tailTokens;

  uint qBase = pc.qOffset + (qi * pc.numQHeads + qh) * pc.headDim;
  bool has0 = (tid < pc.headDim);
  bool has1 = ((tid + 128u) < pc.headDim);
  float q0 = has0 ? qData[qBase + tid] : 0.0f;
  float q1 = has1 ? qData[qBase + tid + 128u] : 0.0f;
  float acc0 = 0.0f;
  float acc1 = 0.0f;
  float m = -INFINITY;
  float l = 0.0f;

  threadgroup float warpBuf[4];

  for (uint idx = 0u; idx < totalSelectedTokens; ++idx) {
    uint kv;
    if (idx < selCount * pc.compressRatio) {
      uint gIdx = sel[1u + (idx / pc.compressRatio)];
      kv = gIdx * pc.compressRatio + (idx % pc.compressRatio);
    } else {
      kv = fullGroupTokens + (idx - selCount * pc.compressRatio);
    }
    uint rowIdx = kv * pc.numKVHeads + kh;
    float dotPart = 0.0f;
    if (has0) dotPart = fma(q0, load_kv_elem(kBytes, pc.kvMode, pc.kByteOffset, rowIdx, pc.headDim, tid), dotPart);
    if (has1) dotPart = fma(q1, load_kv_elem(kBytes, pc.kvMode, pc.kByteOffset, rowIdx, pc.headDim, tid + 128u), dotPart);
    dotPart = simd_sum(dotPart);
    if (simdLane == 0u) warpBuf[simdId] = dotPart;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float score = ((warpBuf[0] + warpBuf[1]) + (warpBuf[2] + warpBuf[3])) * pc.scale;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float mNew = max(m, score);
    float alpha = (m > -1e30f) ? exp(m - mNew) : 0.0f;
    float p = exp(score - mNew);
    l = l * alpha + p;
    if (has0) acc0 = fma(p, load_kv_elem(vBytes, pc.kvMode, pc.vByteOffset, rowIdx, pc.headDim, tid), acc0 * alpha);
    if (has1) acc1 = fma(p, load_kv_elem(vBytes, pc.kvMode, pc.vByteOffset, rowIdx, pc.headDim, tid + 128u), acc1 * alpha);
    m = mNew;
  }

  float invL = (l > 0.0f) ? (1.0f / l) : 0.0f;
  uint outBase = pc.outOffset + (qi * pc.numQHeads + qh) * pc.headDim;
  if (has0) outData[outBase + tid] = acc0 * invL;
  if (has1) outData[outBase + tid + 128u] = acc1 * invL;
}

// Sparse Split-K Stage 1: grid = (numQHeads, numSplits, seqLen)
kernel void gqa_attention_sparse_splitk_stage1_f32(
    device const float* qData [[buffer(0)]],
    device const uint8_t* kBytes [[buffer(1)]],
    device const uint8_t* vBytes [[buffer(2)]],
    device const uint32_t* selectedGroups [[buffer(3)]],
    device float* partialOut [[buffer(4)]],
    device float* partialLSE [[buffer(5)]],
    constant GQAParams& pc [[buffer(6)]],
    uint3 tgId [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simdLane [[thread_index_in_simdgroup]],
    uint simdId [[simdgroup_index_in_threadgroup]]) {
  uint qh = tgId.x;
  uint split = tgId.y;
  uint qi = tgId.z;
  if (qh >= pc.numQHeads || split >= pc.numSplits || qi >= pc.seqLen) return;

  uint gqaGroup = pc.numQHeads / pc.numKVHeads;
  uint kh = qh / gqaGroup;
  uint validKV = min(pc.pastLen + qi + 1u, pc.totalKVLen);
  uint fullGroupTokens = (validKV / pc.compressRatio) * pc.compressRatio;
  uint tailTokens = validKV - fullGroupTokens;

  device const uint32_t* sel = selectedGroups + qi * pc.selectedStride;
  uint selCount = sel[0];
  uint totalSelectedTokens = selCount * pc.compressRatio + tailTokens;
  uint chunk = (totalSelectedTokens + pc.numSplits - 1u) / pc.numSplits;
  uint sStart = split * chunk;
  uint sEnd = min(sStart + chunk, totalSelectedTokens);

  uint qBase = pc.qOffset + (qi * pc.numQHeads + qh) * pc.headDim;
  bool has0 = (tid < pc.headDim);
  bool has1 = ((tid + 128u) < pc.headDim);
  float q0 = has0 ? qData[qBase + tid] : 0.0f;
  float q1 = has1 ? qData[qBase + tid + 128u] : 0.0f;
  float acc0 = 0.0f;
  float acc1 = 0.0f;
  float m = -INFINITY;
  float l = 0.0f;

  threadgroup float warpBuf[4];

  for (uint idx = sStart; idx < sEnd; ++idx) {
    uint kv;
    if (idx < selCount * pc.compressRatio) {
      uint gIdx = sel[1u + (idx / pc.compressRatio)];
      kv = gIdx * pc.compressRatio + (idx % pc.compressRatio);
    } else {
      kv = fullGroupTokens + (idx - selCount * pc.compressRatio);
    }
    uint rowIdx = kv * pc.numKVHeads + kh;
    float dotPart = 0.0f;
    if (has0) dotPart = fma(q0, load_kv_elem(kBytes, pc.kvMode, pc.kByteOffset, rowIdx, pc.headDim, tid), dotPart);
    if (has1) dotPart = fma(q1, load_kv_elem(kBytes, pc.kvMode, pc.kByteOffset, rowIdx, pc.headDim, tid + 128u), dotPart);
    dotPart = simd_sum(dotPart);
    if (simdLane == 0u) warpBuf[simdId] = dotPart;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float score = ((warpBuf[0] + warpBuf[1]) + (warpBuf[2] + warpBuf[3])) * pc.scale;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float mNew = max(m, score);
    float alpha = (m > -1e30f) ? exp(m - mNew) : 0.0f;
    float p = exp(score - mNew);
    l = l * alpha + p;
    if (has0) acc0 = fma(p, load_kv_elem(vBytes, pc.kvMode, pc.vByteOffset, rowIdx, pc.headDim, tid), acc0 * alpha);
    if (has1) acc1 = fma(p, load_kv_elem(vBytes, pc.kvMode, pc.vByteOffset, rowIdx, pc.headDim, tid + 128u), acc1 * alpha);
    m = mNew;
  }

  uint slot = (qi * pc.numQHeads + qh) * pc.numSplits + split;
  uint outBase = slot * pc.headDim;
  if (has0) partialOut[outBase + tid] = acc0;
  if (has1) partialOut[outBase + tid + 128u] = acc1;
  if (tid == 0u) {
    partialLSE[slot * 2u + 0u] = m;
    partialLSE[slot * 2u + 1u] = l;
  }
}
