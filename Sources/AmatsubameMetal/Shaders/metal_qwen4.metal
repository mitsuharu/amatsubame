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

  // 高速ゼロバリア経路 (inFeatures == 256, Q6_K / Q8_0):
  // 各レーンが担当する 8 要素を downData から 1 回だけレジスタへロード＋scaledSilu 適用し、
  // threadgroup memory・バリア一切ゼロで全 4 ストリームを再利用する（Decode 80 回の主要ホットスポット）。
  if (pc.inFeatures == 256u && (pc.upFormatCode == 6u || pc.upFormatCode == 3u)) {
    if (d >= pc.hiddenSize) return;
    device const float* dPtr = downData + pc.downOffset + t * pc.downRowStride;
    uint stride = pc.hcCount * pc.hiddenSize;
    uint nBase = pc.normedOffset + t * stride + d;
    float sum = 0.0f;
    if (pc.upFormatCode == 6u) {
      uint halfIdx = lane >> 4u;
      uint isHi = (lane >> 3u) & 1u;
      uint j4 = (lane & 7u) << 2u;
      uint scOff = j4 >> 4u;
      device const float* xh = dPtr + halfIdx * 128u + isHi * 64u + j4;
      float4 xA = float4(*reinterpret_cast<device const packed_float4*>(xh));
      float4 xB = float4(*reinterpret_cast<device const packed_float4*>(xh + 32u));
      if (pc.downScale > 0.0f) {
        float4 sA = xA * pc.downScale; xA = sA / (1.0f + exp(-sA));
        float4 sB = xB * pc.downScale; xB = sB / (1.0f + exp(-sB));
      }
      uint shA = isHi * 4u;
      uint shB = shA + 2u;
      uint nibSh = isHi * 4u;
      for (uint s = 0u; s < pc.hcCount; ++s) {
        device const uint8_t* blk = upBytes + size_t(pc.upByteOffset)
          + size_t(s * pc.hiddenSize + d) * size_t(pc.upRowByteSize);
        float dm = read_f16_le(blk + 208u);
        device const uint8_t* ql = blk + halfIdx * 64u + j4;
        device const uint8_t* qh = blk + 128u + halfIdx * 32u + j4;
        device const int8_t* sc = reinterpret_cast<device const int8_t*>(blk + 192u + halfIdx * 8u);
        uint32_t ql0 = read_u32_le(ql);
        uint32_t ql32 = read_u32_le(ql + 32u);
        uint32_t qhw = read_u32_le(qh);
        float4 qA = float4(as_type<uchar4>(((ql0 >> nibSh) & 0x0F0F0F0Fu) | (((qhw >> shA) & 0x03030303u) << 4u))) - 32.0f;
        float4 qB = float4(as_type<uchar4>(((ql32 >> nibSh) & 0x0F0F0F0Fu) | (((qhw >> shB) & 0x03030303u) << 4u))) - 32.0f;
        float scA = float(sc[(isHi ? 4u : 0u) + scOff]);
        float scB = float(sc[(isHi ? 6u : 2u) + scOff]);
        float u = simd_sum(dm * (scA * dot(qA, xA) + scB * dot(qB, xB)));
        if (lane == 0u) {
          sum += normedData[nBase + s * pc.hiddenSize] / (1.0f + exp(-u));
        }
      }
    } else { // Q8_0 (inFeatures == 256 -> 8 blocks × 4 sub4 = 32 lanes exact)
      uint b = lane >> 2u;
      uint off = (lane & 3u) << 3u;
      device const float* xp = dPtr + b * 32u + off;
      float4 xv0 = float4(*reinterpret_cast<device const packed_float4*>(xp));
      float4 xv1 = float4(*reinterpret_cast<device const packed_float4*>(xp + 4u));
      if (pc.downScale > 0.0f) {
        float4 s0 = xv0 * pc.downScale; xv0 = s0 / (1.0f + exp(-s0));
        float4 s1 = xv1 * pc.downScale; xv1 = s1 / (1.0f + exp(-s1));
      }
      for (uint s = 0u; s < pc.hcCount; ++s) {
        device const uint8_t* blk = upBytes + size_t(pc.upByteOffset)
          + size_t(s * pc.hiddenSize + d) * size_t(pc.upRowByteSize) + b * 34u;
        float dm = read_f16_le(blk);
        device const uint8_t* qs = blk + 2u + off;
        float4 q0 = float4(char4(*reinterpret_cast<device const packed_char4*>(qs)));
        float4 q1 = float4(char4(*reinterpret_cast<device const packed_char4*>(qs + 4u)));
        float u = simd_sum(dm * (dot(q0, xv0) + dot(q1, xv1)));
        if (lane == 0u) {
          sum += normedData[nBase + s * pc.hiddenSize] / (1.0f + exp(-u));
        }
      }
    }
    if (lane == 0u) {
      outData[pc.outOffset + t * pc.hiddenSize + d] = sum / float(pc.hcCount);
    }
    return;
  }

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

// Decode 特化 (seqLen==1, inFeatures==256, Q8_0 / Q6_K) ゼロ共有メモリ・ゼロバリア 2 列/SG (64 threads = 4 cols/TG):
// 各レーンが担当する 8 要素の scaled-SiLU 入力をレジスタへ 1 回だけロードし、hcCount=4 ストリーム × 2 列で再利用する。
kernel void hc_up_decode_256_f32(
    device const float* downData [[buffer(0)]],
    device const uint8_t* upBytes [[buffer(1)]],
    device const float* normedData [[buffer(2)]],
    device float* outData [[buffer(3)]],
    constant HCUpSigmoidMulMeanParams& pc [[buffer(4)]],
    uint tgX [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint simdId [[simdgroup_index_in_threadgroup]]) {
  uint d0 = (tgX * 2u + simdId) * 2u;
  if (d0 >= pc.hiddenSize) return;
  bool hasD1 = (d0 + 1u) < pc.hiddenSize;
  device const float* xIn = downData + pc.downOffset;
  float sum0 = 0.0f, sum1 = 0.0f;

  if (pc.upFormatCode == 3u) { // Q8_0: 8 blocks = 32 subs -> 1 sub/lane (8 elems)
    uint b = lane >> 2u;
    uint off = (lane & 3u) << 3u;
    device const float* xp = xIn + b * 32u + off;
    float4 x0 = *reinterpret_cast<device const float4*>(xp);
    float4 x1 = *reinterpret_cast<device const float4*>(xp + 4u);
    if (pc.downScale > 0.0f) {
      float4 xs0 = x0 * pc.downScale;
      float4 xs1 = x1 * pc.downScale;
      x0 = xs0 / (1.0f + exp(-xs0));
      x1 = xs1 / (1.0f + exp(-xs1));
    }
    uint blkOff = b * 34u;
    uint qOff = blkOff + 2u + off;
    if (pc.hcCount == 4u && hasD1) {
      size_t sStride = size_t(pc.hiddenSize) * size_t(pc.upRowByteSize);
      device const uint8_t* w00 = upBytes + size_t(pc.upByteOffset) + size_t(d0) * size_t(pc.upRowByteSize);
      device const uint8_t* w01 = w00 + pc.upRowByteSize;
      device const uint8_t* w10 = w00 + sStride;
      device const uint8_t* w11 = w10 + pc.upRowByteSize;
      device const uint8_t* w20 = w10 + sStride;
      device const uint8_t* w21 = w20 + pc.upRowByteSize;
      device const uint8_t* w30 = w20 + sStride;
      device const uint8_t* w31 = w30 + pc.upRowByteSize;
      // 4 ストリーム × 2 列 = 8 行のロードを先行発行して DRAM レイテンシを 4× 隠蔽
      ushort4 r00 = *reinterpret_cast<device const packed_ushort4*>(w00 + qOff);
      ushort4 r01 = *reinterpret_cast<device const packed_ushort4*>(w01 + qOff);
      ushort4 r10 = *reinterpret_cast<device const packed_ushort4*>(w10 + qOff);
      ushort4 r11 = *reinterpret_cast<device const packed_ushort4*>(w11 + qOff);
      ushort4 r20 = *reinterpret_cast<device const packed_ushort4*>(w20 + qOff);
      ushort4 r21 = *reinterpret_cast<device const packed_ushort4*>(w21 + qOff);
      ushort4 r30 = *reinterpret_cast<device const packed_ushort4*>(w30 + qOff);
      ushort4 r31 = *reinterpret_cast<device const packed_ushort4*>(w31 + qOff);
      float u00 = simd_sum(read_f16_le(w00 + blkOff) * (dot(float4(as_type<char4>(r00.xy)), x0) + dot(float4(as_type<char4>(r00.zw)), x1)));
      float u01 = simd_sum(read_f16_le(w01 + blkOff) * (dot(float4(as_type<char4>(r01.xy)), x0) + dot(float4(as_type<char4>(r01.zw)), x1)));
      float u10 = simd_sum(read_f16_le(w10 + blkOff) * (dot(float4(as_type<char4>(r10.xy)), x0) + dot(float4(as_type<char4>(r10.zw)), x1)));
      float u11 = simd_sum(read_f16_le(w11 + blkOff) * (dot(float4(as_type<char4>(r11.xy)), x0) + dot(float4(as_type<char4>(r11.zw)), x1)));
      float u20 = simd_sum(read_f16_le(w20 + blkOff) * (dot(float4(as_type<char4>(r20.xy)), x0) + dot(float4(as_type<char4>(r20.zw)), x1)));
      float u21 = simd_sum(read_f16_le(w21 + blkOff) * (dot(float4(as_type<char4>(r21.xy)), x0) + dot(float4(as_type<char4>(r21.zw)), x1)));
      float u30 = simd_sum(read_f16_le(w30 + blkOff) * (dot(float4(as_type<char4>(r30.xy)), x0) + dot(float4(as_type<char4>(r30.zw)), x1)));
      float u31 = simd_sum(read_f16_le(w31 + blkOff) * (dot(float4(as_type<char4>(r31.xy)), x0) + dot(float4(as_type<char4>(r31.zw)), x1)));
      if (lane == 0u) {
        uint n0 = pc.normedOffset + d0;
        sum0 = normedData[n0] / (1.0f + exp(-u00))
             + normedData[n0 + pc.hiddenSize] / (1.0f + exp(-u10))
             + normedData[n0 + 2u * pc.hiddenSize] / (1.0f + exp(-u20))
             + normedData[n0 + 3u * pc.hiddenSize] / (1.0f + exp(-u30));
        sum1 = normedData[n0 + 1u] / (1.0f + exp(-u01))
             + normedData[n0 + pc.hiddenSize + 1u] / (1.0f + exp(-u11))
             + normedData[n0 + 2u * pc.hiddenSize + 1u] / (1.0f + exp(-u21))
             + normedData[n0 + 3u * pc.hiddenSize + 1u] / (1.0f + exp(-u31));
      }
    } else {
      for (uint s = 0u; s < pc.hcCount; ++s) {
        size_t rowBase = size_t(pc.upByteOffset) + size_t(s * pc.hiddenSize + d0) * size_t(pc.upRowByteSize);
        device const uint8_t* w0 = upBytes + rowBase;
        float sc0 = read_f16_le(w0 + blkOff);
        ushort4 r0 = *reinterpret_cast<device const packed_ushort4*>(w0 + qOff);
        float a0 = sc0 * (dot(float4(as_type<char4>(r0.xy)), x0) + dot(float4(as_type<char4>(r0.zw)), x1));
        float a1 = 0.0f;
        if (hasD1) {
          device const uint8_t* w1 = w0 + pc.upRowByteSize;
          float sc1 = read_f16_le(w1 + blkOff);
          ushort4 r1 = *reinterpret_cast<device const packed_ushort4*>(w1 + qOff);
          a1 = sc1 * (dot(float4(as_type<char4>(r1.xy)), x0) + dot(float4(as_type<char4>(r1.zw)), x1));
        }
        float u0 = simd_sum(a0);
        float u1 = hasD1 ? simd_sum(a1) : 0.0f;
        if (lane == 0u) {
          uint nIdx = pc.normedOffset + s * pc.hiddenSize + d0;
          sum0 += normedData[nIdx] / (1.0f + exp(-u0));
          if (hasD1) sum1 += normedData[nIdx + 1u] / (1.0f + exp(-u1));
        }
      }
    }
  } else { // Q6_K: 1 block = 32 lanes (coalesced 4B load + SWAR uchar4)
    uint halfIdx = lane >> 4u;
    uint sub = lane & 15u;
    uint isHi = sub >> 3u;
    uint jBase = (sub & 7u) << 2u;
    uint scOff = jBase >> 4u;
    uint nibSh = isHi << 2u;
    uint shA = isHi ? 4u : 0u;
    uint shB = isHi ? 6u : 2u;
    uint scIdxA = (isHi ? 4u : 0u) + scOff;
    uint scIdxB = (isHi ? 6u : 2u) + scOff;
    device const float* xh = xIn + halfIdx * 128u + (isHi ? 64u : 0u) + jBase;
    float4 xA = *reinterpret_cast<device const float4*>(xh);
    float4 xB = *reinterpret_cast<device const float4*>(xh + 32u);
    if (pc.downScale > 0.0f) {
      float4 xsA = xA * pc.downScale;
      float4 xsB = xB * pc.downScale;
      xA = xsA / (1.0f + exp(-xsA));
      xB = xsB / (1.0f + exp(-xsB));
    }
    uint qlOff = halfIdx * 64u + jBase;
    uint qhOff = 128u + halfIdx * 32u + jBase;
    uint scBaseOff = 192u + halfIdx * 8u;
    if (pc.hcCount == 4u && hasD1) {
      size_t sStride = size_t(pc.hiddenSize) * size_t(pc.upRowByteSize);
      device const uint8_t* wBase = upBytes + size_t(pc.upByteOffset) + size_t(d0) * size_t(pc.upRowByteSize);
      float u0[4], u1[4];
      for (uint s = 0u; s < 4u; ++s) {
        device const uint8_t* w0 = wBase + size_t(s) * sStride;
        device const uint8_t* w1 = w0 + pc.upRowByteSize;
        uint32_t ql0a = read_u32_le(w0 + qlOff), ql0b = read_u32_le(w0 + qlOff + 32u), qh0 = read_u32_le(w0 + qhOff);
        uint32_t ql1a = read_u32_le(w1 + qlOff), ql1b = read_u32_le(w1 + qlOff + 32u), qh1 = read_u32_le(w1 + qhOff);
        float dSc0 = read_f16_le(w0 + 208u);
        device const int8_t* sc0 = reinterpret_cast<device const int8_t*>(w0 + scBaseOff);
        float4 qA0 = float4(as_type<uchar4>(((ql0a >> nibSh) & 0x0F0F0F0Fu) | (((qh0 >> shA) & 0x03030303u) << 4u))) - 32.0f;
        float4 qB0 = float4(as_type<uchar4>(((ql0b >> nibSh) & 0x0F0F0F0Fu) | (((qh0 >> shB) & 0x03030303u) << 4u))) - 32.0f;
        u0[s] = dSc0 * (float(sc0[scIdxA]) * dot(qA0, xA) + float(sc0[scIdxB]) * dot(qB0, xB));
        float dSc1 = read_f16_le(w1 + 208u);
        device const int8_t* sc1 = reinterpret_cast<device const int8_t*>(w1 + scBaseOff);
        float4 qA1 = float4(as_type<uchar4>(((ql1a >> nibSh) & 0x0F0F0F0Fu) | (((qh1 >> shA) & 0x03030303u) << 4u))) - 32.0f;
        float4 qB1 = float4(as_type<uchar4>(((ql1b >> nibSh) & 0x0F0F0F0Fu) | (((qh1 >> shB) & 0x03030303u) << 4u))) - 32.0f;
        u1[s] = dSc1 * (float(sc1[scIdxA]) * dot(qA1, xA) + float(sc1[scIdxB]) * dot(qB1, xB));
      }
      u0[0] = simd_sum(u0[0]); u1[0] = simd_sum(u1[0]);
      u0[1] = simd_sum(u0[1]); u1[1] = simd_sum(u1[1]);
      u0[2] = simd_sum(u0[2]); u1[2] = simd_sum(u1[2]);
      u0[3] = simd_sum(u0[3]); u1[3] = simd_sum(u1[3]);
      if (lane == 0u) {
        uint n0 = pc.normedOffset + d0;
        sum0 = normedData[n0] / (1.0f + exp(-u0[0]))
             + normedData[n0 + pc.hiddenSize] / (1.0f + exp(-u0[1]))
             + normedData[n0 + 2u * pc.hiddenSize] / (1.0f + exp(-u0[2]))
             + normedData[n0 + 3u * pc.hiddenSize] / (1.0f + exp(-u0[3]));
        sum1 = normedData[n0 + 1u] / (1.0f + exp(-u1[0]))
             + normedData[n0 + pc.hiddenSize + 1u] / (1.0f + exp(-u1[1]))
             + normedData[n0 + 2u * pc.hiddenSize + 1u] / (1.0f + exp(-u1[2]))
             + normedData[n0 + 3u * pc.hiddenSize + 1u] / (1.0f + exp(-u1[3]));
      }
    } else {
      for (uint s = 0u; s < pc.hcCount; ++s) {
        size_t rowBase = size_t(pc.upByteOffset) + size_t(s * pc.hiddenSize + d0) * size_t(pc.upRowByteSize);
        device const uint8_t* w0 = upBytes + rowBase;
        float dSc0 = read_f16_le(w0 + 208u);
        device const int8_t* sc0 = reinterpret_cast<device const int8_t*>(w0 + scBaseOff);
        uint32_t ql0a = read_u32_le(w0 + qlOff);
        uint32_t ql0b = read_u32_le(w0 + qlOff + 32u);
        uint32_t qh0 = read_u32_le(w0 + qhOff);
        float4 qA0 = float4(as_type<uchar4>(((ql0a >> nibSh) & 0x0F0F0F0Fu) | (((qh0 >> shA) & 0x03030303u) << 4u))) - 32.0f;
        float4 qB0 = float4(as_type<uchar4>(((ql0b >> nibSh) & 0x0F0F0F0Fu) | (((qh0 >> shB) & 0x03030303u) << 4u))) - 32.0f;
        float a0 = dSc0 * (float(sc0[scIdxA]) * dot(qA0, xA) + float(sc0[scIdxB]) * dot(qB0, xB));
        float a1 = 0.0f;
        if (hasD1) {
          device const uint8_t* w1 = w0 + pc.upRowByteSize;
          float dSc1 = read_f16_le(w1 + 208u);
          device const int8_t* sc1 = reinterpret_cast<device const int8_t*>(w1 + scBaseOff);
          uint32_t ql1a = read_u32_le(w1 + qlOff);
          uint32_t ql1b = read_u32_le(w1 + qlOff + 32u);
          uint32_t qh1 = read_u32_le(w1 + qhOff);
          float4 qA1 = float4(as_type<uchar4>(((ql1a >> nibSh) & 0x0F0F0F0Fu) | (((qh1 >> shA) & 0x03030303u) << 4u))) - 32.0f;
          float4 qB1 = float4(as_type<uchar4>(((ql1b >> nibSh) & 0x0F0F0F0Fu) | (((qh1 >> shB) & 0x03030303u) << 4u))) - 32.0f;
          a1 = dSc1 * (float(sc1[scIdxA]) * dot(qA1, xA) + float(sc1[scIdxB]) * dot(qB1, xB));
        }
        float u0 = simd_sum(a0);
        float u1 = hasD1 ? simd_sum(a1) : 0.0f;
        if (lane == 0u) {
          uint nIdx = pc.normedOffset + s * pc.hiddenSize + d0;
          sum0 += normedData[nIdx] / (1.0f + exp(-u0));
          if (hasD1) sum1 += normedData[nIdx + 1u] / (1.0f + exp(-u1));
        }
      }
    }
  }
  if (lane == 0u) {
    float invHC = 1.0f / float(pc.hcCount);
    outData[pc.outOffset + d0] = sum0 * invHC;
    if (hasD1) outData[pc.outOffset + d0 + 1u] = sum1 * invHC;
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

  // 高速経路 (hiddenSize == 2048): 各スレッドが 8 要素 (2 x float4) をレジスタに保持し、
  // outRes への書き出し後に DRAM 再読出ゼロで outNorm を直接計算する（メモリ帯域 33% 削減）。
  if (pc.hiddenSize == 2048u) {
    uint d0 = tid * 4u;
    uint d1 = d0 + 1024u;
    float4 v0 = fma(
      float4(*reinterpret_cast<device const packed_float4*>(blockOut + blkBase + d0)),
      sc,
      float4(*reinterpret_cast<device const packed_float4*>(residual + pc.resOffset + streamBase + d0)));
    float4 v1 = fma(
      float4(*reinterpret_cast<device const packed_float4*>(blockOut + blkBase + d1)),
      sc,
      float4(*reinterpret_cast<device const packed_float4*>(residual + pc.resOffset + streamBase + d1)));
    *reinterpret_cast<device packed_float4*>(outRes + pc.outResOffset + streamBase + d0) = packed_float4(v0);
    *reinterpret_cast<device packed_float4*>(outRes + pc.outResOffset + streamBase + d1) = packed_float4(v1);

    float sumSq = simd_sum(dot(v0, v0) + dot(v1, v1));
    threadgroup float warpSums[8];
    if (simdLane == 0u) warpSums[simdId] = sumSq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = (warpSums[0] + warpSums[1]) + (warpSums[2] + warpSums[3])
      + (warpSums[4] + warpSums[5]) + (warpSums[6] + warpSums[7]);
    float invRms = rsqrt(total * (1.0f / 2048.0f) + pc.eps);

    device const uint8_t* nwPtr = normWBytes + pc.normWByteOffset;
    uint wBase0 = s * 2048u + d0;
    uint wBase1 = s * 2048u + d1;
    float4 nw0, nw1;
    if (pc.normWDType == 0u) {
      device const float* nwf = reinterpret_cast<device const float*>(nwPtr);
      nw0 = float4(*reinterpret_cast<device const packed_float4*>(nwf + wBase0));
      nw1 = float4(*reinterpret_cast<device const packed_float4*>(nwf + wBase1));
    } else if (pc.normWDType == 1u) {
      ushort4 b0 = *reinterpret_cast<device const packed_ushort4*>(nwPtr + wBase0 * 2u);
      ushort4 b1 = *reinterpret_cast<device const packed_ushort4*>(nwPtr + wBase1 * 2u);
      nw0 = as_type<float4>(uint4(b0) << 16u);
      nw1 = as_type<float4>(uint4(b1) << 16u);
    } else {
      nw0 = float4(*reinterpret_cast<device const half4*>(nwPtr + wBase0 * 2u));
      nw1 = float4(*reinterpret_cast<device const half4*>(nwPtr + wBase1 * 2u));
    }
    *reinterpret_cast<device packed_float4*>(outNorm + pc.outNormOffset + streamBase + d0) =
      packed_float4(v0 * invRms * (pc.weightOffsetVal + nw0));
    *reinterpret_cast<device packed_float4*>(outNorm + pc.outNormOffset + streamBase + d1) =
      packed_float4(v1 * invRms * (pc.weightOffsetVal + nw1));
    return;
  }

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

// Metal 4 Prefill 向け HC Inject + RMSNorm + FP16 シャドウ同時書き出し:
// 後続 hc_down GEMM が gemm_m4_a_half をそのまま参照できるようにし、78 回の cast_f32_to_f16 を完全削減する。
kernel void hc_stream_inject_rmsnorm_f16shadow_f32(
    device const float* residual [[buffer(0)]],
    device const float* blockOut [[buffer(1)]],
    device const float* injectW [[buffer(2)]],
    device const uint8_t* normWBytes [[buffer(3)]],
    device float* outRes [[buffer(4)]],
    device float* outNorm [[buffer(5)]],
    device half* outNormHalf [[buffer(6)]],
    constant HCInjectRMSNormParams& pc [[buffer(7)]],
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

  if (pc.hiddenSize == 2048u) {
    uint d0 = tid * 4u;
    uint d1 = d0 + 1024u;
    float4 v0 = fma(
      float4(*reinterpret_cast<device const packed_float4*>(blockOut + blkBase + d0)),
      sc,
      float4(*reinterpret_cast<device const packed_float4*>(residual + pc.resOffset + streamBase + d0)));
    float4 v1 = fma(
      float4(*reinterpret_cast<device const packed_float4*>(blockOut + blkBase + d1)),
      sc,
      float4(*reinterpret_cast<device const packed_float4*>(residual + pc.resOffset + streamBase + d1)));
    *reinterpret_cast<device packed_float4*>(outRes + pc.outResOffset + streamBase + d0) = packed_float4(v0);
    *reinterpret_cast<device packed_float4*>(outRes + pc.outResOffset + streamBase + d1) = packed_float4(v1);

    float sumSq = simd_sum(dot(v0, v0) + dot(v1, v1));
    threadgroup float warpSums[8];
    if (simdLane == 0u) warpSums[simdId] = sumSq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = (warpSums[0] + warpSums[1]) + (warpSums[2] + warpSums[3])
      + (warpSums[4] + warpSums[5]) + (warpSums[6] + warpSums[7]);
    float invRms = rsqrt(total * (1.0f / 2048.0f) + pc.eps);

    device const uint8_t* nwPtr = normWBytes + pc.normWByteOffset;
    uint wBase0 = s * 2048u + d0;
    uint wBase1 = s * 2048u + d1;
    float4 nw0, nw1;
    if (pc.normWDType == 0u) {
      device const float* nwf = reinterpret_cast<device const float*>(nwPtr);
      nw0 = float4(*reinterpret_cast<device const packed_float4*>(nwf + wBase0));
      nw1 = float4(*reinterpret_cast<device const packed_float4*>(nwf + wBase1));
    } else if (pc.normWDType == 1u) {
      ushort4 b0 = *reinterpret_cast<device const packed_ushort4*>(nwPtr + wBase0 * 2u);
      ushort4 b1 = *reinterpret_cast<device const packed_ushort4*>(nwPtr + wBase1 * 2u);
      nw0 = as_type<float4>(uint4(b0) << 16u);
      nw1 = as_type<float4>(uint4(b1) << 16u);
    } else {
      nw0 = float4(*reinterpret_cast<device const half4*>(nwPtr + wBase0 * 2u));
      nw1 = float4(*reinterpret_cast<device const half4*>(nwPtr + wBase1 * 2u));
    }
    float4 o0 = v0 * invRms * (pc.weightOffsetVal + nw0);
    float4 o1 = v1 * invRms * (pc.weightOffsetVal + nw1);
    *reinterpret_cast<device packed_float4*>(outNorm + pc.outNormOffset + streamBase + d0) = packed_float4(o0);
    *reinterpret_cast<device packed_float4*>(outNorm + pc.outNormOffset + streamBase + d1) = packed_float4(o1);
    *reinterpret_cast<device half4*>(outNormHalf + streamBase + d0) = half4(o0);
    *reinterpret_cast<device half4*>(outNormHalf + streamBase + d1) = half4(o1);
    return;
  }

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
    float outVal = outRes[pc.outResOffset + streamBase + d] * invRms * (pc.weightOffsetVal + nw);
    outNorm[pc.outNormOffset + streamBase + d] = outVal;
    outNormHalf[streamBase + d] = half(outVal);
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
  // Decode 最頻出高速経路 (seqLen==1, kernelSize==4, histLen==3, snapCount==0):
  // float4 一括重みロードで 30×/tok の因果畳み込みを最小命令数で実行する。
  if (pc.seqLen == 1u && pc.kernelSize == 4u && pc.histLen == 3u && pc.snapCount == 0u) {
    float4 wv = float4(*reinterpret_cast<device const packed_float4*>(wData + wBase));
    float h0 = histData[hBase + 0u];
    float h1 = histData[hBase + 1u];
    float h2 = histData[hBase + 2u];
    float cur = xData[pc.xOffset + c];
    float acc = fma(h0, wv.x, fma(h1, wv.y, fma(h2, wv.z, cur * wv.w)));
    yData[pc.yOffset + c] = acc / (1.0f + exp(-acc));
    if (pc.updateHistory != 0u) {
      histData[hBase + 0u] = h1;
      histData[hBase + 1u] = h2;
      histData[hBase + 2u] = cur;
    }
    return;
  }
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
  bool dvFull4 = (dvCount == 4u);
  if (dvFull4 && k3v) {
    float4 r0 = float4(*reinterpret_cast<device const packed_float4*>(stateData + stHeadBase + (kBase + 0u) * pc.headVDim));
    float4 r1 = float4(*reinterpret_cast<device const packed_float4*>(stateData + stHeadBase + (kBase + 1u) * pc.headVDim));
    float4 r2 = float4(*reinterpret_cast<device const packed_float4*>(stateData + stHeadBase + (kBase + 2u) * pc.headVDim));
    float4 r3 = float4(*reinterpret_cast<device const packed_float4*>(stateData + stHeadBase + (kBase + 3u) * pc.headVDim));
    s0 = float4(r0.x, r1.x, r2.x, r3.x);
    s1 = float4(r0.y, r1.y, r2.y, r3.y);
    s2 = float4(r0.z, r1.z, r2.z, r3.z);
    s3 = float4(r0.w, r1.w, r2.w, r3.w);
  } else {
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
  }

  for (uint t = 0u; t < pc.seqLen; ++t) {
    uint convBase = pc.convOffset + t * convDim;
    uint qOff = convBase + hk * pc.headKDim + kBase;
    uint kOff = convBase + keyDim + hk * pc.headKDim + kBase;
    float4 qRaw = k3v ? float4(*reinterpret_cast<device const packed_float4*>(convData + qOff)) : float4(
      k0v ? convData[qOff + 0u] : 0.0f,
      k1v ? convData[qOff + 1u] : 0.0f,
      k2v ? convData[qOff + 2u] : 0.0f,
      0.0f);
    float4 kRaw = k3v ? float4(*reinterpret_cast<device const packed_float4*>(convData + kOff)) : float4(
      k0v ? convData[kOff + 0u] : 0.0f,
      k1v ? convData[kOff + 1u] : 0.0f,
      k2v ? convData[kOff + 2u] : 0.0f,
      0.0f);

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
    float4 vv = dvFull4 ? float4(*reinterpret_cast<device const packed_float4*>(convData + vBase)) : float4(
      convData[vBase],
      (dvCount > 1u) ? convData[vBase + 1u] : 0.0f,
      (dvCount > 2u) ? convData[vBase + 2u] : 0.0f,
      0.0f);

    float kv0 = simd_sum(dot(s0, kVal)) * decay;
    float kv1 = simd_sum(dot(s1, kVal)) * decay;
    float kv2 = simd_sum(dot(s2, kVal)) * decay;
    float kv3 = simd_sum(dot(s3, kVal)) * decay;

    s0 = fma(kVal, (vv.x - kv0) * beta, s0 * decay);
    s1 = fma(kVal, (vv.y - kv1) * beta, s1 * decay);
    s2 = fma(kVal, (vv.z - kv2) * beta, s2 * decay);
    s3 = fma(kVal, (vv.w - kv3) * beta, s3 * decay);

    float o0 = simd_sum(dot(s0, qVal));
    float o1 = simd_sum(dot(s1, qVal));
    float o2 = simd_sum(dot(s2, qVal));
    float o3 = simd_sum(dot(s3, qVal));

    if (lane == 0u) {
      uint oBase = pc.outOffset + t * valueDim + hv * pc.headVDim + dv0;
      if (dvFull4) {
        *reinterpret_cast<device packed_float4*>(outData + oBase) = packed_float4(o0, o1, o2, o3);
      } else {
        outData[oBase + 0u] = o0;
        if (dvCount > 1u) outData[oBase + 1u] = o1;
        if (dvCount > 2u) outData[oBase + 2u] = o2;
      }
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

  if (dvFull4 && k3v) {
    *reinterpret_cast<device packed_float4*>(stateData + stHeadBase + (kBase + 0u) * pc.headVDim) = packed_float4(s0.x, s1.x, s2.x, s3.x);
    *reinterpret_cast<device packed_float4*>(stateData + stHeadBase + (kBase + 1u) * pc.headVDim) = packed_float4(s0.y, s1.y, s2.y, s3.y);
    *reinterpret_cast<device packed_float4*>(stateData + stHeadBase + (kBase + 2u) * pc.headVDim) = packed_float4(s0.z, s1.z, s2.z, s3.z);
    *reinterpret_cast<device packed_float4*>(stateData + stHeadBase + (kBase + 3u) * pc.headVDim) = packed_float4(s0.w, s1.w, s2.w, s3.w);
  } else {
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
}

// Prefill 高速 GDN: ステップ前処理 (L2 正規化 Q/K + decay/beta を (t, head) ごとに 1 回だけ計算)
struct GDNPrepParams {
  uint seqLen;
  uint numKHeads;
  uint numVHeads;
  uint headKDim;
  uint headVDim;
  uint convOffset;
  uint rawAOffset;
  uint rawBOffset;
  uint aLogOffset;
  uint dtBiasOffset;
  float qScale;
};

kernel void gdn_prep_qk_ab_f32(
    device const float* convData [[buffer(0)]],
    device const float* rawAData [[buffer(1)]],
    device const float* rawBData [[buffer(2)]],
    device const float* aLogData [[buffer(3)]],
    device const float* dtBiasData [[buffer(4)]],
    device float* qNormOut [[buffer(5)]],
    device float* kNormOut [[buffer(6)]],
    device float2* decayBetaOut [[buffer(7)]],
    constant GDNPrepParams& pc [[buffer(8)]],
    uint2 tgId [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
  uint head = tgId.x;
  uint t = tgId.y;
  if (t >= pc.seqLen) return;
  uint keyDim = pc.numKHeads * pc.headKDim;
  uint valueDim = pc.numVHeads * pc.headVDim;
  uint convDim = keyDim * 2u + valueDim;

  if (head < pc.numKHeads) {
    uint kBase = lane * 4u;
    uint convBase = pc.convOffset + t * convDim;
    uint qOff = convBase + head * pc.headKDim + kBase;
    uint kOff = convBase + keyDim + head * pc.headKDim + kBase;
    float4 qRaw = (kBase + 3u < pc.headKDim)
      ? float4(*reinterpret_cast<device const packed_float4*>(convData + qOff))
      : float4(
          (kBase + 0u < pc.headKDim) ? convData[qOff + 0u] : 0.0f,
          (kBase + 1u < pc.headKDim) ? convData[qOff + 1u] : 0.0f,
          (kBase + 2u < pc.headKDim) ? convData[qOff + 2u] : 0.0f, 0.0f);
    float4 kRaw = (kBase + 3u < pc.headKDim)
      ? float4(*reinterpret_cast<device const packed_float4*>(convData + kOff))
      : float4(
          (kBase + 0u < pc.headKDim) ? convData[kOff + 0u] : 0.0f,
          (kBase + 1u < pc.headKDim) ? convData[kOff + 1u] : 0.0f,
          (kBase + 2u < pc.headKDim) ? convData[kOff + 2u] : 0.0f, 0.0f);
    float qInv = rsqrt(simd_sum(dot(qRaw, qRaw)) + 1e-6f) * pc.qScale;
    float kInv = rsqrt(simd_sum(dot(kRaw, kRaw)) + 1e-6f);
    float4 qv = qRaw * qInv;
    float4 kv = kRaw * kInv;
    uint dstOff = (t * pc.numKHeads + head) * pc.headKDim + kBase;
    if (kBase + 3u < pc.headKDim) {
      *reinterpret_cast<device packed_float4*>(qNormOut + dstOff) = packed_float4(qv);
      *reinterpret_cast<device packed_float4*>(kNormOut + dstOff) = packed_float4(kv);
    } else {
      if (kBase + 0u < pc.headKDim) { qNormOut[dstOff + 0u] = qv.x; kNormOut[dstOff + 0u] = kv.x; }
      if (kBase + 1u < pc.headKDim) { qNormOut[dstOff + 1u] = qv.y; kNormOut[dstOff + 1u] = kv.y; }
      if (kBase + 2u < pc.headKDim) { qNormOut[dstOff + 2u] = qv.z; kNormOut[dstOff + 2u] = kv.z; }
    }
  }
  if (head < pc.numVHeads && lane == 0u) {
    uint abIdx = t * pc.numVHeads + head;
    float negExpALog = -exp(aLogData[pc.aLogOffset + head]);
    float aPlusBias = rawAData[pc.rawAOffset + abIdx] + dtBiasData[pc.dtBiasOffset + head];
    float softplus = (aPlusBias > 20.0f) ? aPlusBias : log(1.0f + exp(aPlusBias));
    float decay = exp(negExpALog * softplus);
    float beta = 1.0f / (1.0f + exp(-rawBData[pc.rawBOffset + abIdx]));
    decayBetaOut[abIdx] = float2(decay, beta);
  }
}

// 事前正規化済み Q/K/decay/beta を使う高速 Prefill GDN 再帰（8 dv 列/simdgroup で Q/K 読出とループを半減）
kernel void gated_deltanet_prefill_f32(
    device const float* convData [[buffer(0)]],
    device const float* qNormData [[buffer(1)]],
    device const float* kNormData [[buffer(2)]],
    device const float2* decayBetaData [[buffer(3)]],
    device float* stateData [[buffer(4)]],
    device float* outData [[buffer(5)]],
    constant GDNStepParams& pc [[buffer(6)]],
    uint2 tgId [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint simdId [[simdgroup_index_in_threadgroup]]) {
  uint hv = tgId.x;
  uint dv0 = (tgId.y * 4u + simdId) * 8u;
  if (hv >= pc.numVHeads || dv0 >= pc.headVDim) return;
  uint dvCount = min(8u, pc.headVDim - dv0);
  bool dvFull8 = (dvCount == 8u);

  uint gvaRepeat = pc.numVHeads / pc.numKHeads;
  uint hk = (pc.tiledKeyHeads != 0u) ? (hv % pc.numKHeads) : (hv / gvaRepeat);
  uint keyDim = pc.numKHeads * pc.headKDim;
  uint valueDim = pc.numVHeads * pc.headVDim;
  uint convDim = keyDim * 2u + valueDim;
  uint stateHeadStride = pc.headKDim * pc.headVDim;

  uint kBase = lane * 4u;
  bool kFull = (kBase + 3u) < pc.headKDim;
  bool k0v = (kBase + 0u) < pc.headKDim;
  bool k1v = (kBase + 1u) < pc.headKDim;
  bool k2v = (kBase + 2u) < pc.headKDim;
  bool k3v = kFull;

  float4 s0 = float4(0.0f), s1 = float4(0.0f), s2 = float4(0.0f), s3 = float4(0.0f);
  float4 s4 = float4(0.0f), s5 = float4(0.0f), s6 = float4(0.0f), s7 = float4(0.0f);
  uint stHeadBase = pc.stateOffset + hv * stateHeadStride + dv0;

#define LOAD_GDN_STATE_ROW(K_OFF, COMP) \
  { \
    uint idx = stHeadBase + (K_OFF) * pc.headVDim; \
    if (dvFull8) { \
      float4 r0 = float4(*reinterpret_cast<device const packed_float4*>(stateData + idx)); \
      float4 r1 = float4(*reinterpret_cast<device const packed_float4*>(stateData + idx + 4u)); \
      s0.COMP = r0.x; s1.COMP = r0.y; s2.COMP = r0.z; s3.COMP = r0.w; \
      s4.COMP = r1.x; s5.COMP = r1.y; s6.COMP = r1.z; s7.COMP = r1.w; \
    } else { \
      s0.COMP = stateData[idx]; \
      if (dvCount > 1u) s1.COMP = stateData[idx + 1u]; \
      if (dvCount > 2u) s2.COMP = stateData[idx + 2u]; \
      if (dvCount > 3u) s3.COMP = stateData[idx + 3u]; \
      if (dvCount > 4u) s4.COMP = stateData[idx + 4u]; \
      if (dvCount > 5u) s5.COMP = stateData[idx + 5u]; \
      if (dvCount > 6u) s6.COMP = stateData[idx + 6u]; \
      if (dvCount > 7u) s7.COMP = stateData[idx + 7u]; \
    } \
  }
  if (k0v) LOAD_GDN_STATE_ROW(kBase + 0u, x)
  if (k1v) LOAD_GDN_STATE_ROW(kBase + 1u, y)
  if (k2v) LOAD_GDN_STATE_ROW(kBase + 2u, z)
  if (k3v) LOAD_GDN_STATE_ROW(kBase + 3u, w)
#undef LOAD_GDN_STATE_ROW

  for (uint t = 0u; t < pc.seqLen; ++t) {
    uint qkOff = (t * pc.numKHeads + hk) * pc.headKDim + kBase;
    float4 qVal = kFull ? float4(*reinterpret_cast<device const packed_float4*>(qNormData + qkOff))
      : float4(k0v ? qNormData[qkOff] : 0.0f, k1v ? qNormData[qkOff + 1u] : 0.0f, k2v ? qNormData[qkOff + 2u] : 0.0f, 0.0f);
    float4 kVal = kFull ? float4(*reinterpret_cast<device const packed_float4*>(kNormData + qkOff))
      : float4(k0v ? kNormData[qkOff] : 0.0f, k1v ? kNormData[qkOff + 1u] : 0.0f, k2v ? kNormData[qkOff + 2u] : 0.0f, 0.0f);
    float2 db = decayBetaData[t * pc.numVHeads + hv];
    float decay = db.x;
    float beta = db.y;

    uint vBase = pc.convOffset + t * convDim + keyDim * 2u + hv * pc.headVDim + dv0;
    float4 vv0, vv1;
    if (dvFull8) {
      vv0 = float4(*reinterpret_cast<device const packed_float4*>(convData + vBase));
      vv1 = float4(*reinterpret_cast<device const packed_float4*>(convData + vBase + 4u));
    } else {
      vv0 = float4(convData[vBase], (dvCount > 1u) ? convData[vBase + 1u] : 0.0f,
                   (dvCount > 2u) ? convData[vBase + 2u] : 0.0f, (dvCount > 3u) ? convData[vBase + 3u] : 0.0f);
      vv1 = float4((dvCount > 4u) ? convData[vBase + 4u] : 0.0f, (dvCount > 5u) ? convData[vBase + 5u] : 0.0f,
                   (dvCount > 6u) ? convData[vBase + 6u] : 0.0f, 0.0f);
    }

    float kv0 = simd_sum(dot(s0, kVal)) * decay;
    float kv1 = simd_sum(dot(s1, kVal)) * decay;
    float kv2 = simd_sum(dot(s2, kVal)) * decay;
    float kv3 = simd_sum(dot(s3, kVal)) * decay;
    float kv4 = simd_sum(dot(s4, kVal)) * decay;
    float kv5 = simd_sum(dot(s5, kVal)) * decay;
    float kv6 = simd_sum(dot(s6, kVal)) * decay;
    float kv7 = simd_sum(dot(s7, kVal)) * decay;

    s0 = fma(kVal, (vv0.x - kv0) * beta, s0 * decay);
    s1 = fma(kVal, (vv0.y - kv1) * beta, s1 * decay);
    s2 = fma(kVal, (vv0.z - kv2) * beta, s2 * decay);
    s3 = fma(kVal, (vv0.w - kv3) * beta, s3 * decay);
    s4 = fma(kVal, (vv1.x - kv4) * beta, s4 * decay);
    s5 = fma(kVal, (vv1.y - kv5) * beta, s5 * decay);
    s6 = fma(kVal, (vv1.z - kv6) * beta, s6 * decay);
    s7 = fma(kVal, (vv1.w - kv7) * beta, s7 * decay);

    float o0 = simd_sum(dot(s0, qVal));
    float o1 = simd_sum(dot(s1, qVal));
    float o2 = simd_sum(dot(s2, qVal));
    float o3 = simd_sum(dot(s3, qVal));
    float o4 = simd_sum(dot(s4, qVal));
    float o5 = simd_sum(dot(s5, qVal));
    float o6 = simd_sum(dot(s6, qVal));
    float o7 = simd_sum(dot(s7, qVal));

    if (lane == 0u) {
      uint oBase = pc.outOffset + t * valueDim + hv * pc.headVDim + dv0;
      if (dvFull8) {
        *reinterpret_cast<device packed_float4*>(outData + oBase) = packed_float4(o0, o1, o2, o3);
        *reinterpret_cast<device packed_float4*>(outData + oBase + 4u) = packed_float4(o4, o5, o6, o7);
      } else {
        outData[oBase + 0u] = o0;
        if (dvCount > 1u) outData[oBase + 1u] = o1;
        if (dvCount > 2u) outData[oBase + 2u] = o2;
        if (dvCount > 3u) outData[oBase + 3u] = o3;
        if (dvCount > 4u) outData[oBase + 4u] = o4;
        if (dvCount > 5u) outData[oBase + 5u] = o5;
        if (dvCount > 6u) outData[oBase + 6u] = o6;
      }
    }
  }

#define STORE_GDN_STATE_ROW(K_OFF, COMP) \
  { \
    uint idx = stHeadBase + (K_OFF) * pc.headVDim; \
    if (dvFull8) { \
      *reinterpret_cast<device packed_float4*>(stateData + idx) = packed_float4(s0.COMP, s1.COMP, s2.COMP, s3.COMP); \
      *reinterpret_cast<device packed_float4*>(stateData + idx + 4u) = packed_float4(s4.COMP, s5.COMP, s6.COMP, s7.COMP); \
    } else { \
      stateData[idx] = s0.COMP; \
      if (dvCount > 1u) stateData[idx + 1u] = s1.COMP; \
      if (dvCount > 2u) stateData[idx + 2u] = s2.COMP; \
      if (dvCount > 3u) stateData[idx + 3u] = s3.COMP; \
      if (dvCount > 4u) stateData[idx + 4u] = s4.COMP; \
      if (dvCount > 5u) stateData[idx + 5u] = s5.COMP; \
      if (dvCount > 6u) stateData[idx + 6u] = s6.COMP; \
    } \
  }
  if (k0v) STORE_GDN_STATE_ROW(kBase + 0u, x)
  if (k1v) STORE_GDN_STATE_ROW(kBase + 1u, y)
  if (k2v) STORE_GDN_STATE_ROW(kBase + 2u, z)
  if (k3v) STORE_GDN_STATE_ROW(kBase + 3u, w)
#undef STORE_GDN_STATE_ROW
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
