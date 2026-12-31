// Sampling (Argmax / 2-Stage Top-K + Online Safe-Softmax / Logit Penalties / Bitmask) & Vision Encoder kernels.

struct ArgmaxParams {
  uint rows;
  uint vocabSize;
  uint numChunks;
  uint logitsOffset;
};

// Stage 1: Grid = (numChunks, rows), TG = 256 threads
kernel void argmax_rows_stage1_f32(
    device const float* logits [[buffer(0)]],
    device float* partVal [[buffer(1)]],
    device uint32_t* partIdx [[buffer(2)]],
    constant ArgmaxParams& pc [[buffer(3)]],
    uint2 tgId [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
  uint chunk = tgId.x;
  uint row = tgId.y;
  if (row >= pc.rows || chunk >= pc.numChunks) return;

  uint chunkSize = (pc.vocabSize + pc.numChunks - 1u) / pc.numChunks;
  uint start = chunk * chunkSize;
  uint end = min(start + chunkSize, pc.vocabSize);
  uint base = pc.logitsOffset + row * pc.vocabSize;

  float bestVal = -INFINITY;
  uint bestIdx = 0xFFFFFFFFu;
  for (uint i = start + tid; i < end; i += 256u) {
    float v = logits[base + i];
    if (!isnan(v) && (bestIdx == 0xFFFFFFFFu || v > bestVal || (v == bestVal && i < bestIdx))) {
      bestVal = v;
      bestIdx = i;
    }
  }

  threadgroup float sVal[256];
  threadgroup uint sIdx[256];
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
    uint slot = row * pc.numChunks + chunk;
    partVal[slot] = sVal[0];
    partIdx[slot] = (sIdx[0] == 0xFFFFFFFFu) ? 0u : sIdx[0];
  }
}

kernel void argmax_rows_stage2_f32(
    device const float* partVal [[buffer(0)]],
    device const uint32_t* partIdx [[buffer(1)]],
    device uint32_t* outIdx [[buffer(2)]],
    constant ArgmaxParams& pc [[buffer(3)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
  if (row >= pc.rows) return;
  uint base = row * pc.numChunks;
  float bestVal = -INFINITY;
  uint bestIdx = 0xFFFFFFFFu;
  for (uint i = tid; i < pc.numChunks; i += 256u) {
    float v = partVal[base + i];
    uint idx = partIdx[base + i];
    if (!isnan(v) && (bestIdx == 0xFFFFFFFFu || v > bestVal || (v == bestVal && idx < bestIdx))) {
      bestVal = v;
      bestIdx = idx;
    }
  }
  threadgroup float sVal[256];
  threadgroup uint sIdx[256];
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
    outIdx[row] = (sIdx[0] == 0xFFFFFFFFu) ? 0u : sIdx[0];
  }
}

struct TopKParams {
  uint rows;
  uint vocabSize;
  uint k; // <= 64
  uint numChunks;
  float invTemp;
  uint logitsOffset;
};

// Stage 1: per chunk, computes online safe-softmax (maxScaled, sumExp) and extracts top-K candidates.
kernel void topk_rows_stage1_f32(
    device const float* logits [[buffer(0)]],
    device uint32_t* partIds [[buffer(1)]],   // [rows, numChunks, k]
    device float* partVals [[buffer(2)]],     // [rows, numChunks, k]
    device float* partStats [[buffer(3)]],    // [rows, numChunks, 2] (maxScaled, sumExp)
    constant TopKParams& pc [[buffer(4)]],
    uint2 tgId [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simdLane [[thread_index_in_simdgroup]],
    uint simdId [[simdgroup_index_in_threadgroup]]) {
  uint chunk = tgId.x;
  uint row = tgId.y;
  if (row >= pc.rows || chunk >= pc.numChunks) return;

  uint chunkSize = (pc.vocabSize + pc.numChunks - 1u) / pc.numChunks;
  uint start = chunk * chunkSize;
  uint end = min(start + chunkSize, pc.vocabSize);
  uint base = pc.logitsOffset + row * pc.vocabSize;

  threadgroup float warpBuf[8];
  threadgroup float sVal[256];
  threadgroup uint sIdx[256];
  threadgroup uint sPicked[64];

  float localMax = -INFINITY;
  for (uint i = start + tid; i < end; i += 256u) {
    float v = logits[base + i];
    if (!isnan(v)) localMax = max(localMax, v * pc.invTemp);
  }
  localMax = simd_max(localMax);
  if (simdLane == 0u) warpBuf[simdId] = localMax;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float chunkMax = max(
    max(max(warpBuf[0], warpBuf[1]), max(warpBuf[2], warpBuf[3])),
    max(max(warpBuf[4], warpBuf[5]), max(warpBuf[6], warpBuf[7]))
  );

  float localSum = 0.0f;
  if (chunkMax > -1e30f) {
    for (uint i = start + tid; i < end; i += 256u) {
      float v = logits[base + i];
      if (!isnan(v)) localSum += exp(v * pc.invTemp - chunkMax);
    }
  }
  localSum = simd_sum(localSum);
  if (simdLane == 0u) warpBuf[simdId] = localSum;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float chunkSum = (warpBuf[0] + warpBuf[1]) + (warpBuf[2] + warpBuf[3])
    + (warpBuf[4] + warpBuf[5]) + (warpBuf[6] + warpBuf[7]);

  uint slot = row * pc.numChunks + chunk;
  if (tid == 0u) {
    partStats[slot * 2u + 0u] = chunkMax;
    partStats[slot * 2u + 1u] = chunkSum;
  }

  uint kLimit = min(pc.k, 64u);
  uint outBase = slot * kLimit;
  for (uint p = 0u; p < kLimit; ++p) {
    float bVal = -INFINITY;
    uint bIdx = 0xFFFFFFFFu;
    for (uint i = start + tid; i < end; i += 256u) {
      bool used = false;
      for (uint q = 0u; q < p; ++q) {
        if (sPicked[q] == i) { used = true; break; }
      }
      if (!used) {
        float v = logits[base + i];
        if (!isnan(v) && (bIdx == 0xFFFFFFFFu || v > bVal || (v == bVal && i < bIdx))) {
          bVal = v;
          bIdx = i;
        }
      }
    }
    sVal[tid] = bVal;
    sIdx[tid] = bIdx;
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
      sPicked[p] = sIdx[0];
      partIds[outBase + p] = sIdx[0];
      partVals[outBase + p] = sVal[0];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

kernel void topk_rows_stage2_f32(
    device const uint32_t* partIds [[buffer(0)]],
    device const float* partVals [[buffer(1)]],
    device const float* partStats [[buffer(2)]],
    device uint32_t* outIds [[buffer(3)]],
    device float* outVals [[buffer(4)]],
    device float* outStats [[buffer(5)]],
    constant TopKParams& pc [[buffer(6)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
  if (row >= pc.rows) return;
  uint kLimit = min(pc.k, 64u);
  uint totalCands = pc.numChunks * kLimit;
  uint candBase = row * totalCands;
  uint statBase = row * pc.numChunks;

  threadgroup float sVal[256];
  threadgroup uint sIdx[256];
  threadgroup uint sPickedPos[64];

  // Combine chunk safe-softmax stats.
  if (tid == 0u) {
    float gMax = -INFINITY;
    for (uint c = 0u; c < pc.numChunks; ++c) {
      float s = partStats[(statBase + c) * 2u + 1u];
      if (s > 0.0f) gMax = max(gMax, partStats[(statBase + c) * 2u + 0u]);
    }
    float gSum = 0.0f;
    if (gMax > -1e30f) {
      for (uint c = 0u; c < pc.numChunks; ++c) {
        float m = partStats[(statBase + c) * 2u + 0u];
        float s = partStats[(statBase + c) * 2u + 1u];
        if (s > 0.0f) gSum += s * exp(m - gMax);
      }
    }
    outStats[row * 2u + 0u] = gMax;
    outStats[row * 2u + 1u] = gSum;
  }

  for (uint p = 0u; p < kLimit; ++p) {
    float bVal = -INFINITY;
    uint bPos = 0xFFFFFFFFu;
    uint bTok = 0xFFFFFFFFu;
    for (uint i = tid; i < totalCands; i += 256u) {
      bool used = false;
      for (uint q = 0u; q < p; ++q) {
        if (sPickedPos[q] == i) { used = true; break; }
      }
      if (!used) {
        uint tok = partIds[candBase + i];
        if (tok != 0xFFFFFFFFu) {
          float v = partVals[candBase + i];
          if (bPos == 0xFFFFFFFFu || v > bVal || (v == bVal && tok < bTok)) {
            bVal = v;
            bPos = i;
            bTok = tok;
          }
        }
      }
    }
    sVal[tid] = bVal;
    sIdx[tid] = bPos;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint st = 128u; st > 0u; st >>= 1u) {
      if (tid < st) {
        uint op = sIdx[tid + st];
        float ov = sVal[tid + st];
        uint cp = sIdx[tid];
        float cv = sVal[tid];
        if (op != 0xFFFFFFFFu) {
          uint oTok = partIds[candBase + op];
          uint cTok = (cp != 0xFFFFFFFFu) ? partIds[candBase + cp] : 0xFFFFFFFFu;
          if (cp == 0xFFFFFFFFu || ov > cv || (ov == cv && oTok < cTok)) {
            sVal[tid] = ov;
            sIdx[tid] = op;
          }
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0u) {
      uint chosenPos = sIdx[0];
      sPickedPos[p] = chosenPos;
      if (chosenPos != 0xFFFFFFFFu) {
        outIds[row * kLimit + p] = partIds[candBase + chosenPos];
        outVals[row * kLimit + p] = sVal[0];
      } else {
        outIds[row * kLimit + p] = 0xFFFFFFFFu;
        outVals[row * kLimit + p] = -INFINITY;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

struct PenaltyParams {
  uint rows;
  uint vocabSize;
  uint pairCount;
  uint rowAddedCount;
  float presencePenalty;
  float frequencyPenalty;
  float repetitionPenalty;
  uint logitsOffset;
};

kernel void apply_logit_penalties_f32(
    device float* logits [[buffer(0)]],
    device const uint32_t* tokenIds [[buffer(1)]],
    device const uint32_t* tokenCounts [[buffer(2)]],
    device const uint32_t* rowAdded [[buffer(3)]],
    constant PenaltyParams& pc [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]]) {
  uint idx = gid.x;
  uint row = gid.y;
  if (idx >= pc.pairCount || row >= pc.rows) return;
  uint tok = tokenIds[idx];
  if (tok >= pc.vocabSize) return;
  uint count = tokenCounts[idx];
  uint limit = min(row, pc.rowAddedCount);
  for (uint r = 0u; r < limit; ++r) {
    if (rowAdded[r] == tok) count++;
  }
  if (count == 0u) return;
  uint pos = pc.logitsOffset + row * pc.vocabSize + tok;
  float v = logits[pos];
  if (pc.repetitionPenalty != 1.0f) {
    v = (v > 0.0f) ? (v / pc.repetitionPenalty) : (v * pc.repetitionPenalty);
  }
  v -= pc.frequencyPenalty * float(count) + pc.presencePenalty;
  logits[pos] = v;
}

struct BitmaskParams {
  uint rows;
  uint vocabSize;
  uint logitsOffset;
};

kernel void apply_logit_bitmask_f32(
    device float* logits [[buffer(0)]],
    device const uint32_t* bitmask [[buffer(1)]],
    constant BitmaskParams& pc [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]) {
  uint tok = gid.x;
  uint row = gid.y;
  if (tok >= pc.vocabSize || row >= pc.rows) return;
  uint word = bitmask[tok >> 5u];
  if (((word >> (tok & 31u)) & 1u) == 0u) {
    logits[pc.logitsOffset + row * pc.vocabSize + tok] = -1.0e30f;
  }
}

// --- Vision Encoder (ViT) Kernels ---
struct LayerNormParams {
  uint rows;
  uint cols;
  float eps;
  uint xOffset;
  uint wOffset;
  uint bOffset;
  uint yOffset;
};

kernel void layernorm_bias_f32(
    device const float* xData [[buffer(0)]],
    device const float* wData [[buffer(1)]],
    device const float* bData [[buffer(2)]],
    device float* yData [[buffer(3)]],
    constant LayerNormParams& pc [[buffer(4)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simdLane [[thread_index_in_simdgroup]],
    uint simdId [[simdgroup_index_in_threadgroup]]) {
  if (row >= pc.rows) return;
  uint xBase = pc.xOffset + row * pc.cols;
  uint yBase = pc.yOffset + row * pc.cols;
  threadgroup float warpBuf[8];

  float sum = 0.0f;
  for (uint c = tid; c < pc.cols; c += 256u) sum += xData[xBase + c];
  sum = simd_sum(sum);
  if (simdLane == 0u) warpBuf[simdId] = sum;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float mean = ((warpBuf[0] + warpBuf[1]) + (warpBuf[2] + warpBuf[3])
    + (warpBuf[4] + warpBuf[5]) + (warpBuf[6] + warpBuf[7])) / float(pc.cols);

  float varSum = 0.0f;
  for (uint c = tid; c < pc.cols; c += 256u) {
    float diff = xData[xBase + c] - mean;
    varSum = fma(diff, diff, varSum);
  }
  varSum = simd_sum(varSum);
  if (simdLane == 0u) warpBuf[simdId] = varSum;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float invStd = rsqrt(
    (((warpBuf[0] + warpBuf[1]) + (warpBuf[2] + warpBuf[3])
      + (warpBuf[4] + warpBuf[5]) + (warpBuf[6] + warpBuf[7])) / float(pc.cols)) + pc.eps
  );

  for (uint c = tid; c < pc.cols; c += 256u) {
    yData[yBase + c] = fma((xData[xBase + c] - mean) * invStd, wData[pc.wOffset + c], bData[pc.bOffset + c]);
  }
}

struct BiasPostLinearParams {
  uint rows;
  uint cols;
  uint hasResidual;
  uint applyGELU;
  uint dataOffset;
  uint biasOffset;
  uint resOffset;
};

kernel void add_bias_post_linear_f32(
    device float* data [[buffer(0)]],
    device const float* bias [[buffer(1)]],
    device float* residual [[buffer(2)]],
    constant BiasPostLinearParams& pc [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]) {
  uint c = gid.x;
  uint r = gid.y;
  if (c >= pc.cols || r >= pc.rows) return;
  uint idx = r * pc.cols + c;
  float v = data[pc.dataOffset + idx] + bias[pc.biasOffset + c];
  if (pc.hasResidual != 0u) {
    residual[pc.resOffset + idx] += v;
  } else {
    if (pc.applyGELU != 0u) {
      // gelu_tanh: 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
      float inner = 0.7978845608f * (v + 0.044715f * v * v * v);
      v = 0.5f * v * (1.0f + tanh(inner));
    }
    data[pc.dataOffset + idx] = v;
  }
}

struct VisionRoPEParams {
  uint numTokens;
  uint numHeads;
  uint headDim;
  uint qkvOffset;
  uint cosOffset;
  uint sinOffset;
};

kernel void vision_rope_2d_f32(
    device float* qkv [[buffer(0)]],
    device const float* cosTable [[buffer(1)]],
    device const float* sinTable [[buffer(2)]],
    constant VisionRoPEParams& pc [[buffer(3)]],
    uint3 gid [[thread_position_in_grid]]) {
  uint halfD = pc.headDim >> 1u;
  uint d = gid.x;
  uint h = gid.y;
  uint t = gid.z;
  if (d >= halfD || h >= pc.numHeads || t >= pc.numTokens) return;
  uint embDim = pc.numHeads * pc.headDim;
  float c = cosTable[pc.cosOffset + t * halfD + d];
  float s = sinTable[pc.sinOffset + t * halfD + d];
  // Rotate both Q (chunk 0) and K (chunk 1) in [numTokens, 3 * numHeads * headDim]
  for (uint qk = 0u; qk < 2u; ++qk) {
    uint base = pc.qkvOffset + t * (3u * embDim) + qk * embDim + h * pc.headDim;
    float x0 = qkv[base + d];
    float x1 = qkv[base + halfD + d];
    qkv[base + d] = x0 * c - x1 * s;
    qkv[base + halfD + d] = x1 * c + x0 * s;
  }
}

struct VisionAttnParams {
  uint numTokens;
  uint numHeads;
  uint headDim;
  float scale;
  uint qkvOffset;
  uint outOffset;
};

kernel void vision_bidirectional_attn_f32(
    device const float* qkv [[buffer(0)]],
    device float* outData [[buffer(1)]],
    constant VisionAttnParams& pc [[buffer(2)]],
    uint2 tgId [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simdLane [[thread_index_in_simdgroup]],
    uint simdId [[simdgroup_index_in_threadgroup]]) {
  uint h = tgId.x;
  uint qi = tgId.y;
  if (h >= pc.numHeads || qi >= pc.numTokens) return;
  uint embDim = pc.numHeads * pc.headDim;
  uint qBase = pc.qkvOffset + qi * (3u * embDim) + h * pc.headDim;

  bool has0 = (tid < pc.headDim);
  float q0 = has0 ? qkv[qBase + tid] : 0.0f;
  float acc = 0.0f;
  float m = -INFINITY;
  float l = 0.0f;
  threadgroup float warpBuf[4];

  for (uint ki = 0u; ki < pc.numTokens; ++ki) {
    uint kBase = pc.qkvOffset + ki * (3u * embDim) + embDim + h * pc.headDim;
    uint vBase = pc.qkvOffset + ki * (3u * embDim) + 2u * embDim + h * pc.headDim;
    float dp = has0 ? (q0 * qkv[kBase + tid]) : 0.0f;
    dp = simd_sum(dp);
    if (simdLane == 0u) warpBuf[simdId] = dp;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float score = ((warpBuf[0] + warpBuf[1]) + (warpBuf[2] + warpBuf[3])) * pc.scale;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float mNew = max(m, score);
    float alpha = (m > -1e30f) ? exp(m - mNew) : 0.0f;
    float p = exp(score - mNew);
    l = l * alpha + p;
    if (has0) acc = fma(p, qkv[vBase + tid], acc * alpha);
    m = mNew;
  }

  float invL = (l > 0.0f) ? (1.0f / l) : 0.0f;
  if (has0) {
    outData[pc.outOffset + qi * embDim + h * pc.headDim + tid] = acc * invL;
  }
}
