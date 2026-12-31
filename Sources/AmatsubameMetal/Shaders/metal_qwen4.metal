// Qwen4-specific Metal compute kernels:
// Hyper-Connections, PLE (Engram), Causal Conv1D + SiLU, GatedDeltaNet Recurrence, GDN RMSNorm+Gate, MTP Concat, MoE Reduce.

struct HCExpandParams {
  uint seqLen;
  uint hcCount;
  uint hiddenSize;
  uint inOffset;
  uint outOffset;
};

kernel void hc_expand_streams_f32(
    device const float* xData [[buffer(0)]],
    device float* yData [[buffer(1)]],
    constant HCExpandParams& pc [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]) {
  uint idx = gid.x;
  uint t = gid.y;
  uint hcWidth = pc.hcCount * pc.hiddenSize;
  if (idx >= hcWidth || t >= pc.seqLen) return;
  uint d = idx % pc.hiddenSize;
  yData[pc.outOffset + t * hcWidth + idx] = xData[pc.inOffset + t * pc.hiddenSize + d];
}

struct HCSigmoidMulMeanParams {
  uint seqLen;
  uint hcCount;
  uint hiddenSize;
  uint logitsOffset;
  uint normedOffset;
  uint outOffset;
};

kernel void hc_sigmoid_mul_mean_f32(
    device const float* logits [[buffer(0)]],
    device const float* normed [[buffer(1)]],
    device float* outData [[buffer(2)]],
    constant HCSigmoidMulMeanParams& pc [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]) {
  uint d = gid.x;
  uint t = gid.y;
  if (d >= pc.hiddenSize || t >= pc.seqLen) return;
  uint stride = pc.hcCount * pc.hiddenSize;
  uint lBase = pc.logitsOffset + t * stride + d;
  uint nBase = pc.normedOffset + t * stride + d;
  float sum = 0.0f;
  for (uint s = 0u; s < pc.hcCount; ++s) {
    uint off = s * pc.hiddenSize;
    float u = logits[lBase + off];
    sum += normed[nBase + off] / (1.0f + exp(-u));
  }
  outData[pc.outOffset + t * pc.hiddenSize + d] = sum / float(pc.hcCount);
}

struct HCStreamMeanParams {
  uint seqLen;
  uint hcCount;
  uint hiddenSize;
  uint inOffset;
  uint outOffset;
};

kernel void hc_stream_mean_f32(
    device const float* inData [[buffer(0)]],
    device float* outData [[buffer(1)]],
    constant HCStreamMeanParams& pc [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]) {
  uint d = gid.x;
  uint t = gid.y;
  if (d >= pc.hiddenSize || t >= pc.seqLen) return;
  uint stride = pc.hcCount * pc.hiddenSize;
  uint base = pc.inOffset + t * stride + d;
  float sum = 0.0f;
  for (uint s = 0u; s < pc.hcCount; ++s) {
    sum += inData[base + s * pc.hiddenSize];
  }
  outData[pc.outOffset + t * pc.hiddenSize + d] = sum / float(pc.hcCount);
}

struct HCInjectParams {
  uint seqLen;
  uint hcCount;
  uint hiddenSize;
  uint resOffset;
  uint blockOffset;
  uint weightOffset;
  uint outOffset;
  float preScale;
  float postScale;
  uint injectRowStride;
};

kernel void hc_stream_inject_f32(
    device const float* residual [[buffer(0)]],
    device const float* blockOut [[buffer(1)]],
    device const float* weights [[buffer(2)]],
    device float* outData [[buffer(3)]],
    constant HCInjectParams& pc [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]]) {
  uint idx = gid.x;
  uint t = gid.y;
  uint hcWidth = pc.hcCount * pc.hiddenSize;
  if (idx >= hcWidth || t >= pc.seqLen) return;
  uint s = idx / pc.hiddenSize;
  uint d = idx % pc.hiddenSize;
  uint fullIdx = t * hcWidth + idx;
  float raw = weights[pc.weightOffset + t * pc.injectRowStride + s];
  float scale = (pc.postScale > 0.0f) ? (pc.postScale / (1.0f + exp(-raw * pc.preScale))) : raw;
  outData[pc.outOffset + fullIdx] =
    fma(blockOut[pc.blockOffset + t * pc.hiddenSize + d], scale, residual[pc.resOffset + fullIdx]);
}

struct HCInjectRMSNormParams {
  uint seqLen;
  uint hcCount;
  uint hiddenSize;
  uint resOffset;
  uint blockOffset;
  uint weightOffset;
  uint normWByteOffset;
  uint normWDType; // 0=F32, 1=BF16, 2=F16
  uint outResOffset;
  uint outNormOffset;
  float preScale;
  float postScale;
  float eps;
  float weightOffsetVal;
  uint injectRowStride;
};

// 1 Threadgroup (256 threads) = 1 (stream s, token t):
// 残差注入と同時にストリーム独立のグループ RMSNorm（groupSize = hiddenSize）を 1 パスで計算する。
kernel void hc_stream_inject_rmsnorm_f32(
    device const float* residual [[buffer(0)]],
    device const float* blockOut [[buffer(1)]],
    device const float* injectW [[buffer(2)]],
    device const uint8_t* normWBytes [[buffer(3)]],
    device float* outRes [[buffer(4)]],
    device float* outNorm [[buffer(5)]],
    constant HCInjectRMSNormParams& pc [[buffer(6)]],
    uint2 tgId [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simdLane [[thread_index_in_simdgroup]],
    uint simdId [[simdgroup_index_in_threadgroup]]) {
  uint s = tgId.x;
  uint t = tgId.y;
  if (s >= pc.hcCount || t >= pc.seqLen) return;
  uint streamBase = (t * pc.hcCount + s) * pc.hiddenSize;
  uint blkBase = pc.blockOffset + t * pc.hiddenSize;
  float raw = injectW[pc.weightOffset + t * pc.injectRowStride + s];
  float sc = (pc.postScale > 0.0f) ? (pc.postScale / (1.0f + exp(-raw * pc.preScale))) : raw;

  float sumSq = 0.0f;
  for (uint d = tid; d < pc.hiddenSize; d += 256u) {
    float val = fma(blockOut[blkBase + d], sc, residual[pc.resOffset + streamBase + d]);
    outRes[pc.outResOffset + streamBase + d] = val;
    sumSq = fma(val, val, sumSq);
  }

  sumSq = simd_sum(sumSq);
  threadgroup float warpSums[8];
  if (simdLane == 0u) warpSums[simdId] = sumSq;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float total = (warpSums[0] + warpSums[1]) + (warpSums[2] + warpSums[3])
    + (warpSums[4] + warpSums[5]) + (warpSums[6] + warpSums[7]);
  float invRms = rsqrt(total / float(pc.hiddenSize) + pc.eps);

  device const uint8_t* nwPtr = normWBytes + pc.normWByteOffset;
  uint wStreamBase = s * pc.hiddenSize;
  for (uint d = tid; d < pc.hiddenSize; d += 256u) {
    uint wIdx = wStreamBase + d;
    float nw;
    if (pc.normWDType == 0u) {
      nw = reinterpret_cast<device const float*>(nwPtr)[wIdx];
    } else if (pc.normWDType == 1u) {
      nw = read_bf16_le(nwPtr + wIdx * 2u);
    } else {
      nw = read_f16_le(nwPtr + wIdx * 2u);
    }
    float val = outRes[pc.outResOffset + streamBase + d];
    outNorm[pc.outNormOffset + streamBase + d] = val * invRms * (pc.weightOffsetVal + nw);
  }
}

struct PLEGatedParams {
  uint seqLen;
  uint hcCount;
  uint hiddenSize;
  uint kOffset;
  uint qOffset;
  uint vOffset;
  uint outOffset;
  float invSqrtH;
};

kernel void ple_gated_value_f32(
    device const float* kData [[buffer(0)]],
    device const float* qData [[buffer(1)]],
    device const float* vData [[buffer(2)]],
    device float* outData [[buffer(3)]],
    constant PLEGatedParams& pc [[buffer(4)]],
    uint2 tgId [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simdLane [[thread_index_in_simdgroup]],
    uint simdId [[simdgroup_index_in_threadgroup]]) {
  uint stream = tgId.x;
  uint t = tgId.y;
  if (stream >= pc.hcCount || t >= pc.seqLen) return;
  uint base = (t * pc.hcCount + stream) * pc.hiddenSize;
  float partial = 0.0f;
  for (uint d = tid; d < pc.hiddenSize; d += 256u) {
    partial = fma(kData[pc.kOffset + base + d], qData[pc.qOffset + base + d], partial);
  }
  partial = simd_sum(partial);
  threadgroup float warpSums[8];
  if (simdLane == 0u) warpSums[simdId] = partial;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float dotVal = (warpSums[0] + warpSums[1]) + (warpSums[2] + warpSums[3])
    + (warpSums[4] + warpSums[5]) + (warpSums[6] + warpSums[7]);
  float rawGate = dotVal * pc.invSqrtH;
  float signVal = (rawGate > 0.0f) ? 1.0f : ((rawGate < 0.0f) ? -1.0f : 0.0f);
  float shaped = sqrt(max(abs(rawGate), 1e-6f)) * signVal;
  float sigGate = 1.0f / (1.0f + exp(-shaped));
  uint vBase = pc.vOffset + t * pc.hiddenSize;
  uint outBase = pc.outOffset + base;
  for (uint d = tid; d < pc.hiddenSize; d += 256u) {
    outData[outBase + d] = sigGate * vData[vBase + d];
  }
}

struct PLEDilatedConvParams {
  uint seqLen;
  uint hcWidth;
  uint kernelSize;
  uint dilation;
  uint histLen;
  uint updateHistory;
  uint xOffset;
  uint wOffset;
  uint histOffset;
  uint rOffset;
  uint yOffset;
};

kernel void ple_dilated_conv1d_silu_add_f32(
    device const float* xData [[buffer(0)]],
    device const float* wData [[buffer(1)]],
    device float* histData [[buffer(2)]],
    device const float* resData [[buffer(3)]],
    device float* yData [[buffer(4)]],
    constant PLEDilatedConvParams& pc [[buffer(5)]],
    uint c [[thread_position_in_grid]]) {
  if (c >= pc.hcWidth) return;
  uint wBase = pc.wOffset + c * pc.kernelSize;
  uint hBase = pc.histOffset + c * pc.histLen;
  float prevHist[32];
  for (uint i = 0u; i < pc.histLen && i < 32u; ++i) {
    prevHist[i] = histData[hBase + i];
  }
  for (uint t = 0u; t < pc.seqLen; ++t) {
    float acc = 0.0f;
    for (uint k = 0u; k < pc.kernelSize; ++k) {
      int srcT = int(t) - int((pc.kernelSize - 1u - k) * pc.dilation);
      float val = 0.0f;
      if (srcT >= 0) {
        val = xData[pc.xOffset + uint(srcT) * pc.hcWidth + c];
      } else {
        int histIdx = int(pc.histLen) + srcT;
        if (histIdx >= 0 && histIdx < 32) {
          val = prevHist[uint(histIdx)];
        }
      }
      acc = fma(val, wData[wBase + k], acc);
    }
    uint idx = t * pc.hcWidth + c;
    yData[pc.yOffset + idx] = resData[pc.rOffset + idx] + acc / (1.0f + exp(-acc));
  }
  if (pc.updateHistory != 0u && pc.histLen > 0u) {
    if (pc.seqLen >= pc.histLen) {
      for (uint i = 0u; i < pc.histLen; ++i) {
        histData[hBase + i] = xData[pc.xOffset + (pc.seqLen - pc.histLen + i) * pc.hcWidth + c];
      }
    } else {
      uint shift = pc.seqLen;
      for (uint i = 0u; i < pc.histLen - shift; ++i) {
        histData[hBase + i] = prevHist[i + shift];
      }
      for (uint i = 0u; i < shift; ++i) {
        histData[hBase + (pc.histLen - shift) + i] = xData[pc.xOffset + i * pc.hcWidth + c];
      }
    }
  }
}

struct CausalConv1DParams {
  uint seqLen;
  uint channels;
  uint kernelSize;
  uint histLen;
  uint updateHistory;
  uint snapCount;
  uint xOffset;
  uint xRowStride;
  uint wOffset;
  uint histOffset;
  uint yOffset;
};

kernel void causal_conv1d_silu_f32(
    device const float* xData [[buffer(0)]],
    device const float* wData [[buffer(1)]],
    device float* histData [[buffer(2)]],
    device float* yData [[buffer(3)]],
    device float* snap0 [[buffer(4)]],
    device float* snap1 [[buffer(5)]],
    device float* snap2 [[buffer(6)]],
    constant CausalConv1DParams& pc [[buffer(7)]],
    uint c [[thread_position_in_grid]]) {
  if (c >= pc.channels) return;
  uint wBase = pc.wOffset + c * pc.kernelSize;
  uint hBase = pc.histOffset + c * pc.histLen;
  float h[8];
  for (uint i = 0u; i < pc.histLen && i < 8u; ++i) {
    h[i] = histData[hBase + i];
  }
  for (uint t = 0u; t < pc.seqLen; ++t) {
    float cur = xData[pc.xOffset + t * pc.xRowStride + c];
    float acc = 0.0f;
    for (uint k = 0u; k < pc.histLen; ++k) {
      acc = fma(h[k], wData[wBase + k], acc);
    }
    acc = fma(cur, wData[wBase + pc.histLen], acc);
    yData[pc.yOffset + t * pc.channels + c] = acc / (1.0f + exp(-acc));
    for (uint k = 0u; k + 1u < pc.histLen; ++k) {
      h[k] = h[k + 1u];
    }
    if (pc.histLen > 0u) {
      h[pc.histLen - 1u] = cur;
    }
    if (t < pc.snapCount) {
      device float* dstSnap = (t == 0u) ? snap0 : ((t == 1u) ? snap1 : snap2);
      for (uint k = 0u; k < pc.histLen; ++k) {
        dstSnap[c * pc.histLen + k] = h[k];
      }
    }
  }
  if (pc.updateHistory != 0u) {
    for (uint k = 0u; k < pc.histLen; ++k) {
      histData[hBase + k] = h[k];
    }
  }
}

struct GDNStepParams {
  uint seqLen;
  uint numKHeads;
  uint numVHeads;
  uint headKDim;
  uint headVDim;
  float qScale;
  uint tiledKeyHeads;
  uint snapCount;
  uint convOffset;
  uint rawAOffset;
  uint rawBOffset;
  uint aLogOffset;
  uint dtBiasOffset;
  uint stateOffset;
  uint outOffset;
};

// 汎用＋実モデル高速 GatedDeltaNet 再帰カーネル:
// 1 Threadgroup (128 threads = 4 simdgroups) = 1 (hv, dvTile).
// headKDim == 128 の実モデル構成では 128 スレッドが k=0..127 を分担し、4 列ずつ dv を処理する。
// 任意 headKDim（Tiny モデル含む）でも 100% 厳密一致する設計。
kernel void gated_deltanet_step_f32(
    device const float* convData [[buffer(0)]],
    device const float* rawAData [[buffer(1)]],
    device const float* rawBData [[buffer(2)]],
    device const float* aLogData [[buffer(3)]],
    device const float* dtBiasData [[buffer(4)]],
    device float* stateData [[buffer(5)]],
    device float* outData [[buffer(6)]],
    device float* snap0 [[buffer(7)]],
    device float* snap1 [[buffer(8)]],
    device float* snap2 [[buffer(9)]],
    constant GDNStepParams& pc [[buffer(10)]],
    uint2 tgId [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simdLane [[thread_index_in_simdgroup]],
    uint simdId [[simdgroup_index_in_threadgroup]]) {
  uint hv = tgId.x;
  uint dv = tgId.y;
  if (hv >= pc.numVHeads || dv >= pc.headVDim) return;

  uint gvaRepeat = pc.numVHeads / pc.numKHeads;
  uint hk = (pc.tiledKeyHeads != 0u) ? (hv % pc.numKHeads) : (hv / gvaRepeat);
  uint keyDim = pc.numKHeads * pc.headKDim;
  uint valueDim = pc.numVHeads * pc.headVDim;
  uint convDim = keyDim * 2u + valueDim;
  uint stateHeadStride = pc.headKDim * pc.headVDim;

  float negExpALog = -exp(aLogData[pc.aLogOffset + hv]);
  float dtBiasVal = dtBiasData[pc.dtBiasOffset + hv];

  // headKDim <= 128（Qwen4 実モデル 128 / Tiny モデル 8..64）では 1 スレッド 1 k 要素をレジスタ常駐！
  float sReg = (tid < pc.headKDim)
    ? stateData[pc.stateOffset + hv * stateHeadStride + tid * pc.headVDim + dv]
    : 0.0f;

  threadgroup float warpBuf[4];

  for (uint t = 0u; t < pc.seqLen; ++t) {
    uint convBase = pc.convOffset + t * convDim;
    float qRaw = (tid < pc.headKDim) ? convData[convBase + hk * pc.headKDim + tid] : 0.0f;
    float kRaw = (tid < pc.headKDim) ? convData[convBase + keyDim + hk * pc.headKDim + tid] : 0.0f;

    float qSq = simd_sum(qRaw * qRaw);
    float kSq = simd_sum(kRaw * kRaw);
    if (simdLane == 0u) warpBuf[simdId] = qSq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float qNormSum = (warpBuf[0] + warpBuf[1]) + (warpBuf[2] + warpBuf[3]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simdLane == 0u) warpBuf[simdId] = kSq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float kNormSum = (warpBuf[0] + warpBuf[1]) + (warpBuf[2] + warpBuf[3]);

    float qVal = qRaw * rsqrt(qNormSum + 1e-6f) * pc.qScale;
    float kVal = kRaw * rsqrt(kNormSum + 1e-6f);

    uint abIdx = t * pc.numVHeads + hv;
    float aPlusBias = rawAData[pc.rawAOffset + abIdx] + dtBiasVal;
    float softplus = (aPlusBias > 20.0f) ? aPlusBias : log(1.0f + exp(aPlusBias));
    float decay = exp(negExpALog * softplus);
    float beta = 1.0f / (1.0f + exp(-rawBData[pc.rawBOffset + abIdx]));
    float vVal = convData[convBase + keyDim * 2u + hv * pc.headVDim + dv];

    sReg *= decay;
    float kvPart = simd_sum(sReg * kVal);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simdLane == 0u) warpBuf[simdId] = kvPart;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float kvMem = (warpBuf[0] + warpBuf[1]) + (warpBuf[2] + warpBuf[3]);

    float delta = (vVal - kvMem) * beta;
    if (tid < pc.headKDim) {
      sReg = fma(kVal, delta, sReg);
    }

    float outPart = simd_sum(sReg * qVal);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simdLane == 0u) warpBuf[simdId] = outPart;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
      float outVal = (warpBuf[0] + warpBuf[1]) + (warpBuf[2] + warpBuf[3]);
      outData[pc.outOffset + t * valueDim + hv * pc.headVDim + dv] = outVal;
    }

    if (t < pc.snapCount && tid < pc.headKDim) {
      device float* dstSnap = (t == 0u) ? snap0 : ((t == 1u) ? snap1 : snap2);
      dstSnap[hv * stateHeadStride + tid * pc.headVDim + dv] = sReg;
    }
  }

  if (tid < pc.headKDim) {
    stateData[pc.stateOffset + hv * stateHeadStride + tid * pc.headVDim + dv] = sReg;
  }
}

struct GDNRMSNormGateParams {
  uint rows; // seqLen * numVHeads
  uint headDim;
  uint weightCount;
  uint weightDType;
  uint useSigmoid;
  uint gateHeadsPerToken;
  uint gateTokenStride;
  float eps;
  float weightOffset;
  uint xOffset;
  uint wByteOffset;
  uint gateOffset;
  uint yOffset;
};

kernel void gdn_rmsnorm_gate_mul_f32(
    device const float* xData [[buffer(0)]],
    device const uint8_t* wBytes [[buffer(1)]],
    device const float* gateData [[buffer(2)]],
    device float* yData [[buffer(3)]],
    constant GDNRMSNormGateParams& pc [[buffer(4)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simdLane [[thread_index_in_simdgroup]],
    uint simdId [[simdgroup_index_in_threadgroup]]) {
  if (row >= pc.rows) return;
  uint xBase = pc.xOffset + row * pc.headDim;
  uint yBase = pc.yOffset + row * pc.headDim;
  uint gBase;
  if (pc.gateHeadsPerToken > 0u) {
    uint t = row / pc.gateHeadsPerToken;
    uint h = row % pc.gateHeadsPerToken;
    gBase = pc.gateOffset + t * pc.gateTokenStride + h * pc.headDim;
  } else {
    gBase = pc.gateOffset + row * pc.headDim;
  }

  float sumSq = 0.0f;
  for (uint d = tid; d < pc.headDim; d += 128u) {
    float v = xData[xBase + d];
    sumSq = fma(v, v, sumSq);
  }
  sumSq = simd_sum(sumSq);
  threadgroup float warpSums[4];
  if (simdLane == 0u) warpSums[simdId] = sumSq;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float total = (warpSums[0] + warpSums[1]) + (warpSums[2] + warpSums[3]);
  float invRms = rsqrt(total / float(pc.headDim) + pc.eps);

  device const uint8_t* wPtr = wBytes + pc.wByteOffset;
  for (uint d = tid; d < pc.headDim; d += 128u) {
    uint wi = (pc.weightCount == pc.headDim) ? d : ((row % (pc.weightCount / pc.headDim)) * pc.headDim + d);
    float wv;
    if (pc.weightDType == 0u) {
      wv = reinterpret_cast<device const float*>(wPtr)[wi];
    } else if (pc.weightDType == 1u) {
      wv = read_bf16_le(wPtr + wi * 2u);
    } else {
      wv = read_f16_le(wPtr + wi * 2u);
    }
    float normed = xData[xBase + d] * invRms * (pc.weightOffset + wv);
    float g = gateData[gBase + d];
    float gateAct = (pc.useSigmoid != 0u) ? (1.0f / (1.0f + exp(-g))) : (g / (1.0f + exp(-g)));
    yData[yBase + d] = normed * gateAct;
  }
}

struct MTPConcatParams {
  uint seqLen;
  uint hiddenSize;
  uint hcCount;
  uint embedFirst;
  uint embedOffset;
  uint hiddenOffset;
  uint outOffset;
};

kernel void mtp_concat_eh_f32(
    device const float* normEmbed [[buffer(0)]],
    device const float* normHidden [[buffer(1)]],
    device float* outData [[buffer(2)]],
    constant MTPConcatParams& pc [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]) {
  uint idx = gid.x;
  uint t = gid.y;
  uint outWidth = pc.hcCount * 2u * pc.hiddenSize;
  if (idx >= outWidth || t >= pc.seqLen) return;
  uint stream = idx / (2u * pc.hiddenSize);
  uint inStream = idx % (2u * pc.hiddenSize);
  bool isFirstHalf = (inStream < pc.hiddenSize);
  uint d = isFirstHalf ? inStream : (inStream - pc.hiddenSize);
  bool pickEmbed = (pc.embedFirst != 0u) ? isFirstHalf : !isFirstHalf;
  float val = pickEmbed
    ? normEmbed[pc.embedOffset + t * pc.hiddenSize + d]
    : normHidden[pc.hiddenOffset + (t * pc.hcCount + stream) * pc.hiddenSize + d];
  outData[pc.outOffset + t * outWidth + idx] = val;
}

struct MoEReduceParams {
  uint count;
  uint hiddenSize;
  uint accumOffset;
  float weights[8];
  uint offsets[8];
};

kernel void moe_reduce_weighted_f32(
    device float* accum [[buffer(0)]],
    device const float* e0 [[buffer(1)]],
    device const float* e1 [[buffer(2)]],
    device const float* e2 [[buffer(3)]],
    device const float* e3 [[buffer(4)]],
    device const float* e4 [[buffer(5)]],
    device const float* e5 [[buffer(6)]],
    device const float* e6 [[buffer(7)]],
    device const float* e7 [[buffer(8)]],
    constant MoEReduceParams& pc [[buffer(9)]],
    uint gid [[thread_position_in_grid]]) {
  if (gid >= pc.hiddenSize) return;
  float acc = accum[pc.accumOffset + gid];
  if (pc.count > 0u) acc = fma(e0[pc.offsets[0] + gid], pc.weights[0], acc);
  if (pc.count > 1u) acc = fma(e1[pc.offsets[1] + gid], pc.weights[1], acc);
  if (pc.count > 2u) acc = fma(e2[pc.offsets[2] + gid], pc.weights[2], acc);
  if (pc.count > 3u) acc = fma(e3[pc.offsets[3] + gid], pc.weights[3], acc);
  if (pc.count > 4u) acc = fma(e4[pc.offsets[4] + gid], pc.weights[4], acc);
  if (pc.count > 5u) acc = fma(e5[pc.offsets[5] + gid], pc.weights[5], acc);
  if (pc.count > 6u) acc = fma(e6[pc.offsets[6] + gid], pc.weights[6], acc);
  if (pc.count > 7u) acc = fma(e7[pc.offsets[7] + gid], pc.weights[7], acc);
  accum[pc.accumOffset + gid] = acc;
}
