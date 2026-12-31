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

// Fused Hyper-Connections Up Projection + Sigmoid * Normed + Stream Mean:
// downInput[t, downRowStride] -> optional scaledSilu(down * downScale) を threadgroup memory へ 1 回ロードし、
// 4 ストリームすべての upWeight 行を 32 レーン協調で積和して [seqLen, hiddenSize] を直接出力する。
struct HCUpSigmoidMulMeanParams {
  uint seqLen;
  uint hcCount;
  uint hiddenSize;
  uint inFeatures;
  uint downRowStride;
  uint upRowByteSize;
  uint upFormatCode;
  float downScale; // > 0 のとき x * downScale に SiLU を融合適用
  uint downOffset;
  uint upByteOffset;
  uint normedOffset;
  uint outOffset;
};

kernel void hc_up_sigmoid_mul_mean_f32(
    device const float* downData [[buffer(0)]],
    device const uint8_t* upBytes [[buffer(1)]],
    device const float* normedData [[buffer(2)]],
    device float* outData [[buffer(3)]],
    device const uint32_t* iqGrid [[buffer(4)]],
    constant HCUpSigmoidMulMeanParams& pc [[buffer(5)]],
    uint2 tgId [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint simdId [[simdgroup_index_in_threadgroup]]) {
  uint d = tgId.x * 4u + simdId;
  uint t = tgId.y;
  if (t >= pc.seqLen) return;

  threadgroup float sDown[512];
  uint downBase = pc.downOffset + t * pc.downRowStride;
  for (uint k = tid; k < pc.inFeatures && k < 512u; k += 128u) {
    float v = downData[downBase + k];
    if (pc.downScale > 0.0f) {
      float xs = v * pc.downScale;
      v = xs / (1.0f + exp(-xs));
    }
    sDown[k] = v;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (d >= pc.hiddenSize) return;
  uint stride = pc.hcCount * pc.hiddenSize;
  uint nBase = pc.normedOffset + t * stride + d;
  float sum = 0.0f;
  for (uint s = 0u; s < pc.hcCount; ++s) {
    uint rowIdx = s * pc.hiddenSize + d;
    device const uint8_t* wRow = upBytes + size_t(pc.upByteOffset) + size_t(rowIdx) * size_t(pc.upRowByteSize);
    float acc = 0.0f;
    if (pc.upFormatCode == 6u) { // Q6_K (UD-IQ2_M 最頻出!)
      uint numBlocks = pc.inFeatures >> 8u;
      for (uint b = 0u; b < numBlocks; ++b) {
        acc += dot_q6_k_lane(wRow + b * 210u, lane, &sDown[b * 256u]);
      }
    } else if (pc.upFormatCode == 3u) { // Q8_0 (UD-Q4_K_M 最頻出!)
      uint totalSub = (pc.inFeatures >> 5u) * 4u;
      for (uint sub = lane; sub < totalSub; sub += 32u) {
        uint b = sub >> 2u;
        acc += dot_q8_0_lane4(wRow + b * 34u, sub & 3u, &sDown[b * 32u]);
      }
    } else if (pc.upFormatCode == 4u) { // Q4_K
      uint numBlocks = pc.inFeatures >> 8u;
      for (uint b = 0u; b < numBlocks; ++b) {
        acc += dot_q4_k_lane(wRow + b * 144u, lane, &sDown[b * 256u]);
      }
    } else if (pc.upFormatCode == 5u) { // Q5_K
      uint numBlocks = pc.inFeatures >> 8u;
      for (uint b = 0u; b < numBlocks; ++b) {
        acc += dot_q5_k_lane(wRow + b * 176u, lane, &sDown[b * 256u]);
      }
    } else if (pc.upFormatCode == 0u) { // F32
      device const float* wf = reinterpret_cast<device const float*>(wRow);
      for (uint k = lane; k < pc.inFeatures; k += 32u) acc = fma(wf[k], sDown[k], acc);
    } else if (pc.upFormatCode == 1u) { // F16
      for (uint k = lane; k < pc.inFeatures; k += 32u) acc = fma(read_f16_le(wRow + k * 2u), sDown[k], acc);
    } else if (pc.upFormatCode == 2u) { // BF16
      for (uint k = lane; k < pc.inFeatures; k += 32u) acc = fma(read_bf16_le(wRow + k * 2u), sDown[k], acc);
    }
    float u = simd_sum(acc);
    if (lane == 0u) {
      sum += normedData[nBase + s * pc.hiddenSize] / (1.0f + exp(-u));
    }
  }
  if (lane == 0u) {
    outData[pc.outOffset + t * pc.hiddenSize + d] = sum / float(pc.hcCount);
  }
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

// 超高速ゼロバリア 1-Simdgroup Vec4 GatedDeltaNet 再帰カーネル:
// 1 Simdgroup (32 lanes) = 1 (hv, dv4Tile = 4 列の dv), 各レーンが最大 4 つの k 要素（k = lane*4 .. +3）を
// float4 s0, s1, s2, s3（4 dv × 4 k = 16 floats）として完全レジスタ常駐する。
// 全リダクションがハードウェア 1 サイクルの simd_sum で完結するため、for (t = 0..seqLen) ループ内の
// threadgroup_barrier と threadgroup memory を完全にゼロ化（Prefill / Decode 双方を大幅高速化）！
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
    uint lane [[thread_index_in_simdgroup]],
    uint simdId [[simdgroup_index_in_threadgroup]]) {
  uint hv = tgId.x;
  uint dv0 = (tgId.y * 4u + simdId) * 4u;
  if (hv >= pc.numVHeads || dv0 >= pc.headVDim) return;
  uint dvCount = min(4u, pc.headVDim - dv0);

  uint gvaRepeat = pc.numVHeads / pc.numKHeads;
  uint hk = (pc.tiledKeyHeads != 0u) ? (hv % pc.numKHeads) : (hv / gvaRepeat);
  uint keyDim = pc.numKHeads * pc.headKDim;
  uint valueDim = pc.numVHeads * pc.headVDim;
  uint convDim = keyDim * 2u + valueDim;
  uint stateHeadStride = pc.headKDim * pc.headVDim;

  float negExpALog = -exp(aLogData[pc.aLogOffset + hv]);
  float dtBiasVal = dtBiasData[pc.dtBiasOffset + hv];

  uint kBase = lane * 4u;
  bool k0v = (kBase + 0u) < pc.headKDim;
  bool k1v = (kBase + 1u) < pc.headKDim;
  bool k2v = (kBase + 2u) < pc.headKDim;
  bool k3v = (kBase + 3u) < pc.headKDim;

  // s0..s3: sD.x = S[kBase+0, dv0+D], sD.y = S[kBase+1, dv0+D], sD.z = S[kBase+2, dv0+D], sD.w = S[kBase+3, dv0+D]
  float4 s0 = float4(0.0f), s1 = float4(0.0f), s2 = float4(0.0f), s3 = float4(0.0f);
  uint stHeadBase = pc.stateOffset + hv * stateHeadStride + dv0;
  if (k0v) {
    uint idx = stHeadBase + (kBase + 0u) * pc.headVDim;
    s0.x = stateData[idx];
    if (dvCount > 1u) s1.x = stateData[idx + 1u];
    if (dvCount > 2u) s2.x = stateData[idx + 2u];
    if (dvCount > 3u) s3.x = stateData[idx + 3u];
  }
  if (k1v) {
    uint idx = stHeadBase + (kBase + 1u) * pc.headVDim;
    s0.y = stateData[idx];
    if (dvCount > 1u) s1.y = stateData[idx + 1u];
    if (dvCount > 2u) s2.y = stateData[idx + 2u];
    if (dvCount > 3u) s3.y = stateData[idx + 3u];
  }
  if (k2v) {
    uint idx = stHeadBase + (kBase + 2u) * pc.headVDim;
    s0.z = stateData[idx];
    if (dvCount > 1u) s1.z = stateData[idx + 1u];
    if (dvCount > 2u) s2.z = stateData[idx + 2u];
    if (dvCount > 3u) s3.z = stateData[idx + 3u];
  }
  if (k3v) {
    uint idx = stHeadBase + (kBase + 3u) * pc.headVDim;
    s0.w = stateData[idx];
    if (dvCount > 1u) s1.w = stateData[idx + 1u];
    if (dvCount > 2u) s2.w = stateData[idx + 2u];
    if (dvCount > 3u) s3.w = stateData[idx + 3u];
  }

  for (uint t = 0u; t < pc.seqLen; ++t) {
    uint convBase = pc.convOffset + t * convDim;
    uint qOff = convBase + hk * pc.headKDim + kBase;
    uint kOff = convBase + keyDim + hk * pc.headKDim + kBase;
    float4 qRaw = float4(
      k0v ? convData[qOff + 0u] : 0.0f,
      k1v ? convData[qOff + 1u] : 0.0f,
      k2v ? convData[qOff + 2u] : 0.0f,
      k3v ? convData[qOff + 3u] : 0.0f);
    float4 kRaw = float4(
      k0v ? convData[kOff + 0u] : 0.0f,
      k1v ? convData[kOff + 1u] : 0.0f,
      k2v ? convData[kOff + 2u] : 0.0f,
      k3v ? convData[kOff + 3u] : 0.0f);

    float qNormSum = simd_sum(dot(qRaw, qRaw));
    float kNormSum = simd_sum(dot(kRaw, kRaw));
    float4 qVal = qRaw * (rsqrt(qNormSum + 1e-6f) * pc.qScale);
    float4 kVal = kRaw * rsqrt(kNormSum + 1e-6f);

    uint abIdx = t * pc.numVHeads + hv;
    float aPlusBias = rawAData[pc.rawAOffset + abIdx] + dtBiasVal;
    float softplus = (aPlusBias > 20.0f) ? aPlusBias : log(1.0f + exp(aPlusBias));
    float decay = exp(negExpALog * softplus);
    float beta = 1.0f / (1.0f + exp(-rawBData[pc.rawBOffset + abIdx]));

    uint vBase = convBase + keyDim * 2u + hv * pc.headVDim + dv0;
    float v0 = convData[vBase];
    float v1 = (dvCount > 1u) ? convData[vBase + 1u] : 0.0f;
    float v2 = (dvCount > 2u) ? convData[vBase + 2u] : 0.0f;
    float v3 = (dvCount > 3u) ? convData[vBase + 3u] : 0.0f;

    s0 *= decay; s1 *= decay; s2 *= decay; s3 *= decay;
    float kv0 = simd_sum(dot(s0, kVal));
    float kv1 = simd_sum(dot(s1, kVal));
    float kv2 = simd_sum(dot(s2, kVal));
    float kv3 = simd_sum(dot(s3, kVal));

    s0 = fma(kVal, (v0 - kv0) * beta, s0);
    s1 = fma(kVal, (v1 - kv1) * beta, s1);
    s2 = fma(kVal, (v2 - kv2) * beta, s2);
    s3 = fma(kVal, (v3 - kv3) * beta, s3);

    float o0 = simd_sum(dot(s0, qVal));
    float o1 = simd_sum(dot(s1, qVal));
    float o2 = simd_sum(dot(s2, qVal));
    float o3 = simd_sum(dot(s3, qVal));

    if (lane == 0u) {
      uint oBase = pc.outOffset + t * valueDim + hv * pc.headVDim + dv0;
      outData[oBase + 0u] = o0;
      if (dvCount > 1u) outData[oBase + 1u] = o1;
      if (dvCount > 2u) outData[oBase + 2u] = o2;
      if (dvCount > 3u) outData[oBase + 3u] = o3;
    }

    if (t < pc.snapCount) {
      device float* dstSnap = (t == 0u) ? snap0 : ((t == 1u) ? snap1 : snap2);
      uint snHeadBase = hv * stateHeadStride + dv0;
      if (k0v) {
        uint idx = snHeadBase + (kBase + 0u) * pc.headVDim;
        dstSnap[idx] = s0.x;
        if (dvCount > 1u) dstSnap[idx + 1u] = s1.x;
        if (dvCount > 2u) dstSnap[idx + 2u] = s2.x;
        if (dvCount > 3u) dstSnap[idx + 3u] = s3.x;
      }
      if (k1v) {
        uint idx = snHeadBase + (kBase + 1u) * pc.headVDim;
        dstSnap[idx] = s0.y;
        if (dvCount > 1u) dstSnap[idx + 1u] = s1.y;
        if (dvCount > 2u) dstSnap[idx + 2u] = s2.y;
        if (dvCount > 3u) dstSnap[idx + 3u] = s3.y;
      }
      if (k2v) {
        uint idx = snHeadBase + (kBase + 2u) * pc.headVDim;
        dstSnap[idx] = s0.z;
        if (dvCount > 1u) dstSnap[idx + 1u] = s1.z;
        if (dvCount > 2u) dstSnap[idx + 2u] = s2.z;
        if (dvCount > 3u) dstSnap[idx + 3u] = s3.z;
      }
      if (k3v) {
        uint idx = snHeadBase + (kBase + 3u) * pc.headVDim;
        dstSnap[idx] = s0.w;
        if (dvCount > 1u) dstSnap[idx + 1u] = s1.w;
        if (dvCount > 2u) dstSnap[idx + 2u] = s2.w;
        if (dvCount > 3u) dstSnap[idx + 3u] = s3.w;
      }
    }
  }

  if (k0v) {
    uint idx = stHeadBase + (kBase + 0u) * pc.headVDim;
    stateData[idx] = s0.x;
    if (dvCount > 1u) stateData[idx + 1u] = s1.x;
    if (dvCount > 2u) stateData[idx + 2u] = s2.x;
    if (dvCount > 3u) stateData[idx + 3u] = s3.x;
  }
  if (k1v) {
    uint idx = stHeadBase + (kBase + 1u) * pc.headVDim;
    stateData[idx] = s0.y;
    if (dvCount > 1u) stateData[idx + 1u] = s1.y;
    if (dvCount > 2u) stateData[idx + 2u] = s2.y;
    if (dvCount > 3u) stateData[idx + 3u] = s3.y;
  }
  if (k2v) {
    uint idx = stHeadBase + (kBase + 2u) * pc.headVDim;
    stateData[idx] = s0.z;
    if (dvCount > 1u) stateData[idx + 1u] = s1.z;
    if (dvCount > 2u) stateData[idx + 2u] = s2.z;
    if (dvCount > 3u) stateData[idx + 3u] = s3.z;
  }
  if (k3v) {
    uint idx = stHeadBase + (kBase + 3u) * pc.headVDim;
    stateData[idx] = s0.w;
    if (dvCount > 1u) stateData[idx + 1u] = s1.w;
    if (dvCount > 2u) stateData[idx + 2u] = s2.w;
    if (dvCount > 3u) stateData[idx + 3u] = s3.w;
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
