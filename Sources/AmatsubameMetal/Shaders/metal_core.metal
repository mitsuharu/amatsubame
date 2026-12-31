// Core Metal compute kernels: RMSNorm, elementwise, Softmax, RoPE, Embedding, Split, Gather/Scatter, KV Append.

struct RMSNormParams {
  uint rows;
  uint cols;
  uint groupSize;
  uint weightCount;
  uint weightDType; // 0=F32, 1=BF16, 2=F16
  float eps;
  float weightOffset;
  uint xOffset;
  uint wOffset; // byte offset
  uint yOffset;
};

kernel void rmsnorm_f32(
    device const float* xData [[buffer(0)]],
    device const uint8_t* wBytes [[buffer(1)]],
    device float* yData [[buffer(2)]],
    constant RMSNormParams& pc [[buffer(3)]],
    uint3 tgId [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simdLane [[thread_index_in_simdgroup]],
    uint simdId [[simdgroup_index_in_threadgroup]]) {
  uint groupIdx = tgId.x;
  uint row = tgId.y;
  uint groupsPerRow = pc.cols / pc.groupSize;
  if (row >= pc.rows || groupIdx >= groupsPerRow) return;

  uint base = row * pc.cols + groupIdx * pc.groupSize;
  uint xBase = pc.xOffset + base;
  uint yBase = pc.yOffset + base;
  uint wElemBase = (pc.weightCount == pc.groupSize) ? 0u : (groupIdx * pc.groupSize);

  float sumSq = 0.0f;
  for (uint i = tid; i < pc.groupSize; i += 256u) {
    float v = xData[xBase + i];
    sumSq = fma(v, v, sumSq);
  }
  sumSq = simd_sum(sumSq);
  threadgroup float warpSums[8];
  if (simdLane == 0u) warpSums[simdId] = sumSq;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float total = (warpSums[0] + warpSums[1]) + (warpSums[2] + warpSums[3])
    + (warpSums[4] + warpSums[5]) + (warpSums[6] + warpSums[7]);
  float invRms = rsqrt(total / float(pc.groupSize) + pc.eps);

  device const uint8_t* wPtr = wBytes + pc.wOffset;
  for (uint i = tid; i < pc.groupSize; i += 256u) {
    uint wi = wElemBase + i;
    float wVal;
    if (pc.weightDType == 0u) {
      wVal = reinterpret_cast<device const float*>(wPtr)[wi];
    } else if (pc.weightDType == 1u) {
      wVal = read_bf16_le(wPtr + wi * 2u);
    } else {
      wVal = read_f16_le(wPtr + wi * 2u);
    }
    yData[yBase + i] = xData[xBase + i] * invRms * (pc.weightOffset + wVal);
  }
}

// Metal 4 Prefill 向け RMSNorm + FP16 シャドウ同時書き出し（cast_f32_to_f16 ディスパッチ削減）:
// groupSize == 2048 の主経路は 2×float4 をレジスタ保持して xData 再読出も排除する。
kernel void rmsnorm_f16shadow_f32(
    device const float* xData [[buffer(0)]],
    device const uint8_t* wBytes [[buffer(1)]],
    device float* yData [[buffer(2)]],
    device half* yHalf [[buffer(3)]],
    constant RMSNormParams& pc [[buffer(4)]],
    uint3 tgId [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simdLane [[thread_index_in_simdgroup]],
    uint simdId [[simdgroup_index_in_threadgroup]]) {
  uint groupIdx = tgId.x;
  uint row = tgId.y;
  uint groupsPerRow = pc.cols / pc.groupSize;
  if (row >= pc.rows || groupIdx >= groupsPerRow) return;

  uint base = row * pc.cols + groupIdx * pc.groupSize;
  uint xBase = pc.xOffset + base;
  uint yBase = pc.yOffset + base;
  uint wElemBase = (pc.weightCount == pc.groupSize) ? 0u : (groupIdx * pc.groupSize);
  device const uint8_t* wPtr = wBytes + pc.wOffset;

  if (pc.groupSize == 2048u) {
    uint d0 = tid * 4u;
    uint d1 = d0 + 1024u;
    float4 v0 = float4(*reinterpret_cast<device const packed_float4*>(xData + xBase + d0));
    float4 v1 = float4(*reinterpret_cast<device const packed_float4*>(xData + xBase + d1));
    float sumSq = simd_sum(dot(v0, v0) + dot(v1, v1));
    threadgroup float warpSums[8];
    if (simdLane == 0u) warpSums[simdId] = sumSq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = (warpSums[0] + warpSums[1]) + (warpSums[2] + warpSums[3])
      + (warpSums[4] + warpSums[5]) + (warpSums[6] + warpSums[7]);
    float invRms = rsqrt(total * (1.0f / 2048.0f) + pc.eps);

    uint w0 = wElemBase + d0;
    uint w1 = wElemBase + d1;
    float4 nw0, nw1;
    if (pc.weightDType == 0u) {
      device const float* wf = reinterpret_cast<device const float*>(wPtr);
      nw0 = float4(*reinterpret_cast<device const packed_float4*>(wf + w0));
      nw1 = float4(*reinterpret_cast<device const packed_float4*>(wf + w1));
    } else if (pc.weightDType == 1u) {
      nw0 = float4(read_bf16_le(wPtr + (w0 + 0u) * 2u), read_bf16_le(wPtr + (w0 + 1u) * 2u),
                   read_bf16_le(wPtr + (w0 + 2u) * 2u), read_bf16_le(wPtr + (w0 + 3u) * 2u));
      nw1 = float4(read_bf16_le(wPtr + (w1 + 0u) * 2u), read_bf16_le(wPtr + (w1 + 1u) * 2u),
                   read_bf16_le(wPtr + (w1 + 2u) * 2u), read_bf16_le(wPtr + (w1 + 3u) * 2u));
    } else {
      nw0 = float4(read_f16_le(wPtr + (w0 + 0u) * 2u), read_f16_le(wPtr + (w0 + 1u) * 2u),
                   read_f16_le(wPtr + (w0 + 2u) * 2u), read_f16_le(wPtr + (w0 + 3u) * 2u));
      nw1 = float4(read_f16_le(wPtr + (w1 + 0u) * 2u), read_f16_le(wPtr + (w1 + 1u) * 2u),
                   read_f16_le(wPtr + (w1 + 2u) * 2u), read_f16_le(wPtr + (w1 + 3u) * 2u));
    }
    float4 o0 = v0 * invRms * (pc.weightOffset + nw0);
    float4 o1 = v1 * invRms * (pc.weightOffset + nw1);
    *reinterpret_cast<device packed_float4*>(yData + yBase + d0) = packed_float4(o0);
    *reinterpret_cast<device packed_float4*>(yData + yBase + d1) = packed_float4(o1);
    *reinterpret_cast<device half4*>(yHalf + base + d0) = half4(o0);
    *reinterpret_cast<device half4*>(yHalf + base + d1) = half4(o1);
    return;
  }

  float sumSq = 0.0f;
  for (uint i = tid; i < pc.groupSize; i += 256u) {
    float v = xData[xBase + i];
    sumSq = fma(v, v, sumSq);
  }
  sumSq = simd_sum(sumSq);
  threadgroup float warpSums[8];
  if (simdLane == 0u) warpSums[simdId] = sumSq;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float total = (warpSums[0] + warpSums[1]) + (warpSums[2] + warpSums[3])
    + (warpSums[4] + warpSums[5]) + (warpSums[6] + warpSums[7]);
  float invRms = rsqrt(total / float(pc.groupSize) + pc.eps);

  for (uint i = tid; i < pc.groupSize; i += 256u) {
    uint wi = wElemBase + i;
    float wVal;
    if (pc.weightDType == 0u) {
      wVal = reinterpret_cast<device const float*>(wPtr)[wi];
    } else if (pc.weightDType == 1u) {
      wVal = read_bf16_le(wPtr + wi * 2u);
    } else {
      wVal = read_f16_le(wPtr + wi * 2u);
    }
    float outVal = xData[xBase + i] * invRms * (pc.weightOffset + wVal);
    yData[yBase + i] = outVal;
    yHalf[base + i] = half(outVal);
  }
}

struct UnaryParams {
  uint count;
  uint op; // 0=silu, 1=sigmoid, 2=scale, 3=scaledSilu, 4=scaledSigmoidScale
  float p0;
  float p1;
  uint xOffset;
  uint yOffset;
};

kernel void elementwise_unary_f32(
    device const float* xData [[buffer(0)]],
    device float* yData [[buffer(1)]],
    constant UnaryParams& pc [[buffer(2)]],
    uint gid [[thread_position_in_grid]]) {
  if (gid >= pc.count) return;
  float x = xData[pc.xOffset + gid];
  float y = x;
  if (pc.op == 0u) {
    y = x / (1.0f + exp(-x));
  } else if (pc.op == 1u) {
    y = 1.0f / (1.0f + exp(-x));
  } else if (pc.op == 2u) {
    y = x * pc.p0;
  } else if (pc.op == 3u) {
    float sx = x * pc.p0;
    y = sx / (1.0f + exp(-sx));
  } else if (pc.op == 4u) {
    y = pc.p1 / (1.0f + exp(-x * pc.p0));
  }
  yData[pc.yOffset + gid] = y;
}

struct BinaryParams {
  uint count;
  uint op; // 0=add, 1=mul, 2=siluMul, 3=sigmoidMul, 4=addScaled
  float scale;
  uint aOffset;
  uint bOffset;
  uint yOffset;
};

kernel void elementwise_binary_f32(
    device const float* aData [[buffer(0)]],
    device const float* bData [[buffer(1)]],
    device float* yData [[buffer(2)]],
    constant BinaryParams& pc [[buffer(3)]],
    uint gid [[thread_position_in_grid]]) {
  if (gid >= pc.count) return;
  float a = aData[pc.aOffset + gid];
  float b = bData[pc.bOffset + gid];
  float y = 0.0f;
  if (pc.op == 0u) {
    y = a + b;
  } else if (pc.op == 1u) {
    y = a * b;
  } else if (pc.op == 2u) {
    y = (a / (1.0f + exp(-a))) * b;
  } else if (pc.op == 3u) {
    y = a / (1.0f + exp(-b));
  } else if (pc.op == 4u) {
    y = fma(b, pc.scale, a);
  }
  yData[pc.yOffset + gid] = y;
}

struct SoftmaxParams {
  uint rows;
  uint cols;
  uint xOffset;
  uint yOffset;
};

kernel void softmax_f32(
    device const float* xData [[buffer(0)]],
    device float* yData [[buffer(1)]],
    constant SoftmaxParams& pc [[buffer(2)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simdLane [[thread_index_in_simdgroup]],
    uint simdId [[simdgroup_index_in_threadgroup]]) {
  if (row >= pc.rows) return;
  uint xBase = pc.xOffset + row * pc.cols;
  uint yBase = pc.yOffset + row * pc.cols;

  float localMax = -INFINITY;
  for (uint c = tid; c < pc.cols; c += 256u) {
    localMax = max(localMax, xData[xBase + c]);
  }
  localMax = simd_max(localMax);
  threadgroup float warpBuf[8];
  if (simdLane == 0u) warpBuf[simdId] = localMax;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float rowMax = max(
    max(max(warpBuf[0], warpBuf[1]), max(warpBuf[2], warpBuf[3])),
    max(max(warpBuf[4], warpBuf[5]), max(warpBuf[6], warpBuf[7]))
  );

  float localSum = 0.0f;
  for (uint c = tid; c < pc.cols; c += 256u) {
    localSum += exp(xData[xBase + c] - rowMax);
  }
  localSum = simd_sum(localSum);
  if (simdLane == 0u) warpBuf[simdId] = localSum;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float totalSum = (warpBuf[0] + warpBuf[1]) + (warpBuf[2] + warpBuf[3])
    + (warpBuf[4] + warpBuf[5]) + (warpBuf[6] + warpBuf[7]);
  float invSum = (totalSum > 0.0f) ? (1.0f / totalSum) : 0.0f;

  for (uint c = tid; c < pc.cols; c += 256u) {
    yData[yBase + c] = exp(xData[xBase + c] - rowMax) * invSum;
  }
}

struct PartialRoPEParams {
  uint seqLen;
  uint numHeads;
  uint headDim;
  uint rotaryDim;
  float logRopeTheta;
  uint xOffset;
  uint yOffset;
};

kernel void partial_rope_f32(
    device const float* xData [[buffer(0)]],
    device const int32_t* posData [[buffer(1)]],
    device float* yData [[buffer(2)]],
    constant PartialRoPEParams& pc [[buffer(3)]],
    uint3 gid [[thread_position_in_grid]]) {
  uint d = gid.x;
  uint h = gid.y;
  uint t = gid.z;
  if (d >= pc.headDim || h >= pc.numHeads || t >= pc.seqLen) return;
  uint base = (t * pc.numHeads + h) * pc.headDim;
  uint halfRot = pc.rotaryDim >> 1u;
  if (d < halfRot) {
    float x0 = xData[pc.xOffset + base + d];
    float x1 = xData[pc.xOffset + base + halfRot + d];
    float pos = float(posData[t]);
    float angle = pos * exp(-(float(2u * d) / float(pc.rotaryDim)) * pc.logRopeTheta);
    float c = cos(angle);
    float s = sin(angle);
    yData[pc.yOffset + base + d] = x0 * c - x1 * s;
    yData[pc.yOffset + base + halfRot + d] = x1 * c + x0 * s;
  } else if (d >= pc.rotaryDim) {
    yData[pc.yOffset + base + d] = xData[pc.xOffset + base + d];
  }
}

struct EmbedParams {
  uint seqLen;
  uint hiddenSize;
  uint tableDType; // 0=F32, 1=BF16, 2=F16
  uint tableByteOffset;
  uint yOffset;
};

kernel void embedding_lookup_f32(
    device const uint8_t* tableBytes [[buffer(0)]],
    device const uint32_t* tokenIds [[buffer(1)]],
    device float* yData [[buffer(2)]],
    constant EmbedParams& pc [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]) {
  uint d = gid.x;
  uint t = gid.y;
  if (d >= pc.hiddenSize || t >= pc.seqLen) return;
  uint tok = tokenIds[t];
  device const uint8_t* base = tableBytes + pc.tableByteOffset;
  uint elemIdx = tok * pc.hiddenSize + d;
  float val;
  if (pc.tableDType == 0u) {
    val = reinterpret_cast<device const float*>(base)[elemIdx];
  } else if (pc.tableDType == 1u) {
    val = read_bf16_le(base + elemIdx * 2u);
  } else {
    val = read_f16_le(base + elemIdx * 2u);
  }
  yData[pc.yOffset + t * pc.hiddenSize + d] = val;
}

struct QuantEmbedParams {
  uint seqLen;
  uint hiddenSize;
  uint formatCode;
  uint rowByteSize;
  uint tableByteOffset;
  uint yOffset;
};

// 1 スレッド = 1 出力要素 (d, t) をデクォンタイズ（Q8_0 / Q4_K / Q5_K / Q6_K / Q2_K / Q3_K / IQ4_NL / IQ4_XS 対応）。
kernel void quantized_embedding_lookup_f32(
    device const uint8_t* tableBytes [[buffer(0)]],
    device const uint32_t* tokenIds [[buffer(1)]],
    device float* yData [[buffer(2)]],
    constant QuantEmbedParams& pc [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]) {
  uint d = gid.x;
  uint t = gid.y;
  if (d >= pc.hiddenSize || t >= pc.seqLen) return;
  uint tok = tokenIds[t];
  device const uint8_t* rowPtr = tableBytes + pc.tableByteOffset + size_t(tok) * size_t(pc.rowByteSize);
  float val = 0.0f;

  if (pc.formatCode == 3u) { // Q8_0
    uint b = d >> 5u;
    uint i = d & 31u;
    device const uint8_t* blk = rowPtr + b * 34u;
    val = read_f16_le(blk) * float(int8_t(blk[2u + i]));
  } else if (pc.formatCode == 4u) { // Q4_K
    uint b = d >> 8u;
    uint local = d & 255u;
    uint subPair = local >> 6u;
    uint rem = local & 63u;
    uint isHi = rem >> 5u;
    uint l = rem & 31u;
    device const uint8_t* blk = rowPtr + b * 144u;
    uint sc, m;
    get_scale_min_k4(subPair * 2u + isHi, blk + 4u, sc, m);
    uint8_t byte = blk[16u + subPair * 32u + l];
    uint q = isHi != 0u ? (byte >> 4u) : (byte & 0x0Fu);
    val = read_f16_le(blk) * float(sc) * float(q) - read_f16_le(blk + 2u) * float(m);
  } else if (pc.formatCode == 5u) { // Q5_K
    uint b = d >> 8u;
    uint local = d & 255u;
    uint subPair = local >> 6u;
    uint rem = local & 63u;
    uint isHi = rem >> 5u;
    uint l = rem & 31u;
    device const uint8_t* blk = rowPtr + b * 176u;
    uint sc, m;
    get_scale_min_k4(subPair * 2u + isHi, blk + 4u, sc, m);
    uint8_t byte = blk[48u + subPair * 32u + l];
    uint8_t hb = blk[16u + l];
    uint8_t uBit = uint8_t((isHi != 0u ? 2u : 1u) << (subPair * 2u));
    uint low = isHi != 0u ? (byte >> 4u) : (byte & 0x0Fu);
    uint q = low + ((hb & uBit) != 0u ? 16u : 0u);
    val = read_f16_le(blk) * float(sc) * float(q) - read_f16_le(blk + 2u) * float(m);
  } else if (pc.formatCode == 6u) { // Q6_K
    uint b = d >> 8u;
    uint local = d & 255u;
    uint halfIdx = local >> 7u;
    uint inHalf = local & 127u;
    uint quad = inHalf >> 5u;
    uint l = inHalf & 31u;
    device const uint8_t* blk = rowPtr + b * 210u;
    device const uint8_t* ql = blk + halfIdx * 64u;
    device const uint8_t* qh = blk + 128u + halfIdx * 32u;
    device const int8_t* sc = reinterpret_cast<device const int8_t*>(blk + 192u + halfIdx * 8u);
    uint isIdx = l >> 4u;
    uint8_t qhv = qh[l];
    int qVal;
    float scVal;
    if (quad == 0u) {
      qVal = int((ql[l] & 0x0Fu) | (((qhv >> 0u) & 3u) << 4u)) - 32;
      scVal = float(sc[isIdx + 0u]);
    } else if (quad == 1u) {
      qVal = int((ql[l + 32u] & 0x0Fu) | (((qhv >> 2u) & 3u) << 4u)) - 32;
      scVal = float(sc[isIdx + 2u]);
    } else if (quad == 2u) {
      qVal = int((ql[l] >> 4u) | (((qhv >> 4u) & 3u) << 4u)) - 32;
      scVal = float(sc[isIdx + 4u]);
    } else {
      qVal = int((ql[l + 32u] >> 4u) | (((qhv >> 6u) & 3u) << 4u)) - 32;
      scVal = float(sc[isIdx + 6u]);
    }
    val = read_f16_le(blk + 208u) * scVal * float(qVal);
  } else if (pc.formatCode == 7u) { // Q2_K
    uint b = d >> 8u;
    uint local = d & 255u;
    uint halfIdx = local >> 7u;
    uint inHalf = local & 127u;
    uint j = inHalf >> 5u;
    uint rem = inHalf & 31u;
    uint isHi = rem >> 4u;
    uint l = rem & 15u;
    device const uint8_t* blk = rowPtr + b * 84u;
    uint8_t scb = blk[halfIdx * 8u + j * 2u + isHi];
    uint q = (blk[16u + halfIdx * 32u + isHi * 16u + l] >> (j * 2u)) & 3u;
    val = read_f16_le(blk + 80u) * float(scb & 0x0Fu) * float(q)
      - read_f16_le(blk + 82u) * float(scb >> 4u);
  } else if (pc.formatCode == 8u) { // Q3_K
    uint b = d >> 8u;
    uint local = d & 255u;
    uint halfIdx = local >> 7u;
    uint inHalf = local & 127u;
    uint j = inHalf >> 5u;
    uint rem = inHalf & 31u;
    uint isHi = rem >> 4u;
    uint l = rem & 15u;
    device const uint8_t* blk = rowPtr + b * 110u;
    uint isIdx = halfIdx * 8u + j * 2u + isHi;
    uint32_t raw0 = read_u32_le(blk + 96u);
    uint32_t raw1 = read_u32_le(blk + 100u);
    uint32_t tmp = read_u32_le(blk + 104u);
    uint32_t auxWord;
    uint wi = isIdx >> 2u;
    if (wi == 0u) auxWord = (raw0 & 0x0F0F0F0Fu) | (((tmp >> 0u) & 0x03030303u) << 4u);
    else if (wi == 1u) auxWord = (raw1 & 0x0F0F0F0Fu) | (((tmp >> 2u) & 0x03030303u) << 4u);
    else if (wi == 2u) auxWord = ((raw0 >> 4u) & 0x0F0F0F0Fu) | (((tmp >> 4u) & 0x03030303u) << 4u);
    else auxWord = ((raw1 >> 4u) & 0x0F0F0F0Fu) | (((tmp >> 6u) & 0x03030303u) << 4u);
    int8_t sb = int8_t((auxWord >> ((isIdx & 3u) * 8u)) & 0xFFu);
    uint8_t mask = uint8_t(1u << (halfIdx * 4u + j));
    int low = int((blk[32u + halfIdx * 32u + isHi * 16u + l] >> (j * 2u)) & 3u);
    int highSub = ((blk[isHi * 16u + l] & mask) != 0u) ? 0 : 4;
    val = read_f16_le(blk + 108u) * float(int(sb) - 32) * float(low - highSub);
  } else if (pc.formatCode == 9u) { // IQ4_NL
    uint b = d >> 5u;
    uint i = d & 31u;
    device const uint8_t* blk = rowPtr + b * 18u;
    uint8_t packed = blk[2u + (i & 15u)];
    uint idx = (i < 16u) ? (packed & 0x0Fu) : (packed >> 4u);
    val = read_f16_le(blk) * float(kIQ4NLValues[idx]);
  } else if (pc.formatCode == 10u) { // IQ4_XS
    uint b = d >> 8u;
    uint local = d & 255u;
    uint ib = local >> 5u;
    uint i = local & 31u;
    device const uint8_t* blk = rowPtr + b * 136u;
    uint scalesH = read_u16_le(blk + 2u);
    uint lowNib = (blk[4u + (ib >> 1u)] >> (4u * (ib & 1u))) & 0x0Fu;
    uint highBits = ((scalesH >> (2u * ib)) & 0x03u) << 4u;
    float dl = read_f16_le(blk) * float(int(lowNib | highBits) - 32);
    uint8_t packed = blk[8u + ib * 16u + (i & 15u)];
    uint idx = (i < 16u) ? (packed & 0x0Fu) : (packed >> 4u);
    val = dl * float(kIQ4NLValues[idx]);
  }
  yData[pc.yOffset + t * pc.hiddenSize + d] = val;
}

struct SplitLastDimParams {
  uint rows;
  uint totalCols;
  uint firstCols;
  uint secondCols;
  float firstSiluScale;
  uint inOffset;
  uint firstOffset;
  uint secondOffset;
};

kernel void split_last_dim_f32(
    device const float* inData [[buffer(0)]],
    device float* firstData [[buffer(1)]],
    device float* secondData [[buffer(2)]],
    constant SplitLastDimParams& pc [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]) {
  uint c = gid.x;
  uint r = gid.y;
  if (r >= pc.rows || c >= pc.totalCols) return;
  float v = inData[pc.inOffset + r * pc.totalCols + c];
  if (c < pc.firstCols) {
    if (pc.firstSiluScale != 0.0f) {
      float s = v * pc.firstSiluScale;
      v = s / (1.0f + exp(-s));
    }
    firstData[pc.firstOffset + r * pc.firstCols + c] = v;
  } else {
    secondData[pc.secondOffset + r * pc.secondCols + (c - pc.firstCols)] = v;
  }
}

struct SplitLastDim4Params {
  uint rows;
  uint totalCols;
  uint c0;
  uint c1;
  uint c2;
  uint c3;
  uint inOffset;
  uint o0;
  uint o1;
  uint o2;
  uint o3;
};

kernel void split_last_dim4_f32(
    device const float* inData [[buffer(0)]],
    device float* out0 [[buffer(1)]],
    device float* out1 [[buffer(2)]],
    device float* out2 [[buffer(3)]],
    device float* out3 [[buffer(4)]],
    constant SplitLastDim4Params& pc [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]]) {
  uint c = gid.x;
  uint r = gid.y;
  if (r >= pc.rows || c >= pc.totalCols) return;
  float v = inData[pc.inOffset + r * pc.totalCols + c];
  if (c < pc.c0) {
    out0[pc.o0 + r * pc.c0 + c] = v;
  } else if (c < pc.c0 + pc.c1) {
    out1[pc.o1 + r * pc.c1 + (c - pc.c0)] = v;
  } else if (c < pc.c0 + pc.c1 + pc.c2) {
    out2[pc.o2 + r * pc.c2 + (c - pc.c0 - pc.c1)] = v;
  } else {
    out3[pc.o3 + r * pc.c3 + (c - pc.c0 - pc.c1 - pc.c2)] = v;
  }
}

struct SplitQGateParams {
  uint headCount;
  uint headDim;
  uint qGateOffset;
  uint qOffset;
  uint gateOffset;
};

kernel void split_q_gate_f32(
    device const float* qGate [[buffer(0)]],
    device float* qOut [[buffer(1)]],
    device float* gateOut [[buffer(2)]],
    constant SplitQGateParams& pc [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]) {
  uint d = gid.x;
  uint h = gid.y;
  if (d >= pc.headDim || h >= pc.headCount) return;
  uint srcBase = pc.qGateOffset + h * (pc.headDim * 2u);
  uint dstBase = h * pc.headDim;
  qOut[pc.qOffset + dstBase + d] = qGate[srcBase + d];
  gateOut[pc.gateOffset + dstBase + d] = qGate[srcBase + pc.headDim + d];
}

struct GatherScatterParams {
  uint numRows;
  uint cols;
  uint srcOffset;
  uint dstOffset;
};

kernel void gather_rows_f32(
    device const float* src [[buffer(0)]],
    device const uint32_t* indices [[buffer(1)]],
    device float* dst [[buffer(2)]],
    constant GatherScatterParams& pc [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]) {
  uint c = gid.x;
  uint r = gid.y;
  if (r >= pc.numRows || c >= pc.cols) return;
  uint srcRow = indices[r];
  dst[pc.dstOffset + r * pc.cols + c] = src[pc.srcOffset + srcRow * pc.cols + c];
}

kernel void scatter_add_weighted_rows_f32(
    device const float* src [[buffer(0)]],
    device const uint32_t* indices [[buffer(1)]],
    device const float* weights [[buffer(2)]],
    device float* dst [[buffer(3)]],
    constant GatherScatterParams& pc [[buffer(4)]],
    uint c [[thread_position_in_grid]]) {
  if (c >= pc.cols) return;
  for (uint r = 0u; r < pc.numRows; ++r) {
    uint dstRow = indices[r];
    float w = weights[r];
    dst[pc.dstOffset + dstRow * pc.cols + c] =
      fma(src[pc.srcOffset + r * pc.cols + c], w, dst[pc.dstOffset + dstRow * pc.cols + c]);
  }
}

struct ScaleRowsParams {
  uint numRows;
  uint cols;
  uint applySigmoid;
  uint srcOffset;
  uint weightOffset;
  uint dstOffset;
};

kernel void scale_rows_f32(
    device const float* src [[buffer(0)]],
    device const float* weights [[buffer(1)]],
    device float* dst [[buffer(2)]],
    constant ScaleRowsParams& pc [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]) {
  uint c = gid.x;
  uint r = gid.y;
  if (r >= pc.numRows || c >= pc.cols) return;
  float w = weights[pc.weightOffset + r];
  if (pc.applySigmoid != 0u) {
    w = 1.0f / (1.0f + exp(-w));
  }
  dst[pc.dstOffset + r * pc.cols + c] = src[pc.srcOffset + r * pc.cols + c] * w;
}

struct KVAppendParams {
  uint count;
  uint hasV;
  uint dstDType; // 0=F32, 1=F16, 2=Q8_0 (block32)
  uint headDim;
  uint srcKOffset;
  uint srcVOffset;
  uint dstElementOffset;
};

kernel void kv_cache_append_f32_f16(
    device const float* srcK [[buffer(0)]],
    device const float* srcV [[buffer(1)]],
    device uint8_t* dstKBytes [[buffer(2)]],
    device uint8_t* dstVBytes [[buffer(3)]],
    constant KVAppendParams& pc [[buffer(4)]],
    uint gid [[thread_position_in_grid]]) {
  if (gid >= pc.count) return;
  uint dstIdx = pc.dstElementOffset + gid;
  float kv = srcK[pc.srcKOffset + gid];
  if (pc.dstDType == 0u) {
    reinterpret_cast<device float*>(dstKBytes)[dstIdx] = kv;
    if (pc.hasV != 0u) {
      reinterpret_cast<device float*>(dstVBytes)[dstIdx] = srcV[pc.srcVOffset + gid];
    }
  } else {
    reinterpret_cast<device half*>(dstKBytes)[dstIdx] = half(kv);
    if (pc.hasV != 0u) {
      reinterpret_cast<device half*>(dstVBytes)[dstIdx] = half(srcV[pc.srcVOffset + gid]);
    }
  }
}

// Q8_0 KV キャッシュ格納（16B アライン: 1 行 [headDim] = qBytes(headDim) + f16 scales(headDim/32*2)）。
// 1 simdgroup (32 threads) = 1 ブロック (32 要素)。
kernel void kv_cache_append_q8(
    device const float* srcK [[buffer(0)]],
    device const float* srcV [[buffer(1)]],
    device uint32_t* dstKU32 [[buffer(2)]],
    device uint32_t* dstVU32 [[buffer(3)]],
    constant KVAppendParams& pc [[buffer(4)]],
    uint2 tgId [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
  uint blocksPerRow = pc.headDim >> 5u;
  uint totalRows = pc.count / pc.headDim;
  uint row = tgId.x;
  uint blk = tgId.y;
  if (row >= totalRows || blk >= blocksPerRow) return;

  uint qWords = pc.headDim >> 2u;
  uint scaleWords = ((blocksPerRow * 2u + 15u) & ~15u) >> 2u;
  uint rowStrideWords = qWords + scaleWords;
  uint dstRow = (pc.dstElementOffset / pc.headDim) + row;
  uint dstRowBase = dstRow * rowStrideWords;
  uint srcBase = row * pc.headDim + blk * 32u;

  auto encodeBlock = [&](device const float* src, uint srcOff, device uint32_t* dst) {
    float v = src[srcOff + srcBase + lane];
    float amax = simd_max(abs(v));
    float scale = (amax > 0.0f) ? (amax / 127.0f) : 0.0f;
    float invScale = (scale > 0.0f) ? (1.0f / scale) : 0.0f;
    int qi = clamp(int(rint(v * invScale)), -127, 127);
    uint8_t qb = uint8_t(int8_t(qi));
    device uint8_t* dstQBytes = reinterpret_cast<device uint8_t*>(dst + dstRowBase);
    dstQBytes[blk * 32u + lane] = qb;
    if (lane == 0u) {
      device half* dstScales = reinterpret_cast<device half*>(dst + dstRowBase + qWords);
      dstScales[blk] = half(scale);
    }
  };

  encodeBlock(srcK, pc.srcKOffset, dstKU32);
  if (pc.hasV != 0u) {
    encodeBlock(srcV, pc.srcVOffset, dstVU32);
  }
}
