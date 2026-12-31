#include <metal_stdlib>
using namespace metal;

// Apple Silicon Metal 共通ヘルパ:
// - 任意バイト整列の GGML 量子化ブロック読み出し（Q8_0 / Q2_K..Q6_K / IQ4_NL / IQ4_XS / IQ2_* / IQ3_* / MXFP4 / NVFP4）
// - BF16 / FP16 ビット変換
// - IQ グリッド 17 KiB LUT バッファ（amatsubame_iq_grid_packed_u32 と同一レイアウト）

constant int8_t kIQ4NLValues[16] = {
  -127, -104, -83, -65, -49, -35, -22, -10,
  1, 13, 25, 38, 53, 69, 89, 113
};

constant int8_t kFP4Values[16] = {
  0, 1, 2, 3, 4, 6, 8, 12,
  0, -1, -2, -3, -4, -6, -8, -12
};

inline uint16_t read_u16_le(device const uint8_t* p) {
  return uint16_t(p[0]) | (uint16_t(p[1]) << 8u);
}

inline uint32_t read_u32_le(device const uint8_t* p) {
  return uint32_t(p[0])
    | (uint32_t(p[1]) << 8u)
    | (uint32_t(p[2]) << 16u)
    | (uint32_t(p[3]) << 24u);
}

inline float read_f16_le(device const uint8_t* p) {
  return float(as_type<half>(read_u16_le(p)));
}

inline float read_bf16_le(device const uint8_t* p) {
  return as_type<float>(uint32_t(read_u16_le(p)) << 16u);
}

inline float e8m0_to_fp32_half(uint8_t x) {
  if (x < 2u) {
    return as_type<float>(0x00200000u << uint32_t(x));
  }
  return as_type<float>(uint32_t(x - 1u) << 23u);
}

inline float ue4m3_to_fp32_half(uint8_t x) {
  if (x == 0u || x == 0x7Fu) {
    return 0.0f;
  }
  uint32_t exp = (uint32_t(x) >> 3u) & 0x0Fu;
  uint32_t man = uint32_t(x) & 0x07u;
  float raw;
  if (exp == 0u) {
    raw = float(man) * (1.0f / 512.0f);
  } else {
    uint32_t fp32Bits = ((exp + 120u) << 23u) | (man << 20u);
    raw = as_type<float>(fp32Bits);
  }
  return raw * 0.5f;
}

inline void get_scale_min_k4(uint j, device const uint8_t* sc, thread uint& scale, thread uint& m) {
  if (j < 4u) {
    scale = sc[j] & 63u;
    m = sc[j + 4u] & 63u;
  } else {
    scale = (sc[j + 4u] & 0x0Fu) | ((sc[j - 4u] >> 6u) << 4u);
    m = (sc[j + 4u] >> 4u) | ((sc[j] >> 6u) << 4u);
  }
}

inline uint iq_expand_ksign7(uint s7) {
  uint v = s7 & 127u;
  return v | ((popcount(v) & 1u) << 7u);
}

// 1 要素の符号付きグリッド値と入力 x の積和（4 バイトパック gWord + 4-bit signs）。
inline float iq_dot4(uint gWord, uint s4, device const float* x) {
  float a0 = float(gWord & 0xFFu);
  float a1 = float((gWord >> 8u) & 0xFFu);
  float a2 = float((gWord >> 16u) & 0xFFu);
  float a3 = float((gWord >> 24u) & 0xFFu);
  float v0 = ((s4 & 1u) != 0u) ? -a0 : a0;
  float v1 = ((s4 & 2u) != 0u) ? -a1 : a1;
  float v2 = ((s4 & 4u) != 0u) ? -a2 : a2;
  float v3 = ((s4 & 8u) != 0u) ? -a3 : a3;
  return fma(v0, x[0], fma(v1, x[1], fma(v2, x[2], v3 * x[3])));
}

// フォーマットコード定義（MetalBackend.swift の MetalFormatCode と一致させる）:
//  0: F32, 1: F16, 2: BF16
//  3: Q8_0, 4: Q4_K, 5: Q5_K, 6: Q6_K, 7: Q2_K, 8: Q3_K
//  9: IQ4_NL, 10: IQ4_XS
// 11: IQ2_XXS, 12: IQ2_XS, 13: IQ2_S, 14: IQ3_XXS, 15: IQ3_S
// 16: MXFP4, 17: NVFP4
inline float dot_q8_0_block(device const uint8_t* blk, device const float* x) {
  float d = read_f16_le(blk);
  device const int8_t* qs = reinterpret_cast<device const int8_t*>(blk + 2);
  float s = 0.0f;
  for (uint i = 0u; i < 32u; i += 4u) {
    float4 xv = float4(x[i], x[i + 1u], x[i + 2u], x[i + 3u]);
    float4 qv = float4(float(qs[i]), float(qs[i + 1u]), float(qs[i + 2u]), float(qs[i + 3u]));
    s += dot(qv, xv);
  }
  return d * s;
}

inline float dot_q4_k_subpair(device const uint8_t* blk, uint subPair, device const float* x) {
  float d = read_f16_le(blk);
  float dmin = read_f16_le(blk + 2);
  uint sc1, m1, sc2, m2;
  get_scale_min_k4(subPair * 2u, blk + 4, sc1, m1);
  get_scale_min_k4(subPair * 2u + 1u, blk + 4, sc2, m2);
  float d1 = d * float(sc1);
  float dm1 = dmin * float(m1);
  float d2 = d * float(sc2);
  float dm2 = dmin * float(m2);
  device const uint8_t* q = blk + 16 + subPair * 32u;
  float sumQ1 = 0.0f, sumX1 = 0.0f;
  float sumQ2 = 0.0f, sumX2 = 0.0f;
  for (uint l = 0u; l < 32u; ++l) {
    uint8_t byte = q[l];
    float x1 = x[l];
    float x2 = x[32u + l];
    sumQ1 = fma(float(byte & 0x0Fu), x1, sumQ1);
    sumX1 += x1;
    sumQ2 = fma(float(byte >> 4u), x2, sumQ2);
    sumX2 += x2;
  }
  return fma(d1, sumQ1, -dm1 * sumX1) + fma(d2, sumQ2, -dm2 * sumX2);
}

inline float dot_q5_k_subpair(device const uint8_t* blk, uint subPair, device const float* x) {
  float d = read_f16_le(blk);
  float dmin = read_f16_le(blk + 2);
  uint sc1, m1, sc2, m2;
  get_scale_min_k4(subPair * 2u, blk + 4, sc1, m1);
  get_scale_min_k4(subPair * 2u + 1u, blk + 4, sc2, m2);
  float d1 = d * float(sc1);
  float dm1 = dmin * float(m1);
  float d2 = d * float(sc2);
  float dm2 = dmin * float(m2);
  device const uint8_t* qh = blk + 16;
  device const uint8_t* ql = blk + 48 + subPair * 32u;
  uint8_t u1 = uint8_t(1u << (subPair * 2u));
  uint8_t u2 = uint8_t(2u << (subPair * 2u));
  float sumQ1 = 0.0f, sumX1 = 0.0f;
  float sumQ2 = 0.0f, sumX2 = 0.0f;
  for (uint l = 0u; l < 32u; ++l) {
    uint8_t byte = ql[l];
    uint8_t hb = qh[l];
    float q1 = float((byte & 0x0Fu) + ((hb & u1) != 0u ? 16u : 0u));
    float q2 = float((byte >> 4u) + ((hb & u2) != 0u ? 16u : 0u));
    float x1 = x[l];
    float x2 = x[32u + l];
    sumQ1 = fma(q1, x1, sumQ1);
    sumX1 += x1;
    sumQ2 = fma(q2, x2, sumQ2);
    sumX2 += x2;
  }
  return fma(d1, sumQ1, -dm1 * sumX1) + fma(d2, sumQ2, -dm2 * sumX2);
}

inline float dot_q6_k_half(device const uint8_t* blk, uint halfIdx, device const float* x) {
  float d = read_f16_le(blk + 208);
  device const uint8_t* ql = blk + halfIdx * 64u;
  device const uint8_t* qh = blk + 128 + halfIdx * 32u;
  device const int8_t* sc = reinterpret_cast<device const int8_t*>(blk + 192 + halfIdx * 8u);
  float acc = 0.0f;
  for (uint l = 0u; l < 32u; ++l) {
    uint isIdx = l >> 4u;
    uint8_t ql0 = ql[l];
    uint8_t ql32 = ql[l + 32u];
    uint8_t qhv = qh[l];
    float q1 = float(int((ql0 & 0x0Fu) | (((qhv >> 0u) & 3u) << 4u)) - 32);
    float q2 = float(int((ql32 & 0x0Fu) | (((qhv >> 2u) & 3u) << 4u)) - 32);
    float q3 = float(int((ql0 >> 4u) | (((qhv >> 4u) & 3u) << 4u)) - 32);
    float q4 = float(int((ql32 >> 4u) | (((qhv >> 6u) & 3u) << 4u)) - 32);
    acc = fma(float(sc[isIdx + 0u]) * q1, x[l + 0u], acc);
    acc = fma(float(sc[isIdx + 2u]) * q2, x[l + 32u], acc);
    acc = fma(float(sc[isIdx + 4u]) * q3, x[l + 64u], acc);
    acc = fma(float(sc[isIdx + 6u]) * q4, x[l + 96u], acc);
  }
  return d * acc;
}

inline float dot_q2_k_block(device const uint8_t* blk, device const float* x) {
  float d = read_f16_le(blk + 80);
  float dmin = read_f16_le(blk + 82);
  device const uint8_t* sc = blk;
  float acc = 0.0f;
  uint isIdx = 0u;
  uint yOff = 0u;
  for (uint halfIdx = 0u; halfIdx < 2u; ++halfIdx) {
    device const uint8_t* q = blk + 16 + halfIdx * 32u;
    uint shift = 0u;
    for (uint j = 0u; j < 4u; ++j) {
      uint8_t sc0 = sc[isIdx++];
      float dl0 = d * float(sc0 & 0x0Fu);
      float ml0 = dmin * float(sc0 >> 4u);
      float sq0 = 0.0f, sx0 = 0.0f;
      for (uint l = 0u; l < 16u; ++l) {
        float xv = x[yOff + l];
        sq0 = fma(float((q[l] >> shift) & 3u), xv, sq0);
        sx0 += xv;
      }
      acc += fma(dl0, sq0, -ml0 * sx0);
      yOff += 16u;

      uint8_t sc1 = sc[isIdx++];
      float dl1 = d * float(sc1 & 0x0Fu);
      float ml1 = dmin * float(sc1 >> 4u);
      float sq1 = 0.0f, sx1 = 0.0f;
      for (uint l = 0u; l < 16u; ++l) {
        float xv = x[yOff + l];
        sq1 = fma(float((q[l + 16u] >> shift) & 3u), xv, sq1);
        sx1 += xv;
      }
      acc += fma(dl1, sq1, -ml1 * sx1);
      yOff += 16u;
      shift += 2u;
    }
  }
  return acc;
}

inline float dot_q3_k_block(device const uint8_t* blk, device const float* x) {
  float dAll = read_f16_le(blk + 108);
  device const uint8_t* hm = blk;
  uint32_t raw0 = read_u32_le(blk + 96);
  uint32_t raw1 = read_u32_le(blk + 100);
  uint32_t tmp = read_u32_le(blk + 104);
  const uint32_t kmask1 = 0x03030303u;
  const uint32_t kmask2 = 0x0F0F0F0Fu;
  uint32_t aux[4];
  aux[0] = (raw0 & kmask2) | (((tmp >> 0u) & kmask1) << 4u);
  aux[1] = (raw1 & kmask2) | (((tmp >> 2u) & kmask1) << 4u);
  aux[2] = ((raw0 >> 4u) & kmask2) | (((tmp >> 4u) & kmask1) << 4u);
  aux[3] = ((raw1 >> 4u) & kmask2) | (((tmp >> 6u) & kmask1) << 4u);

  float acc = 0.0f;
  uint isIdx = 0u;
  uint yOff = 0u;
  uint8_t mask = 1u;
  for (uint halfIdx = 0u; halfIdx < 2u; ++halfIdx) {
    device const uint8_t* q = blk + 32 + halfIdx * 32u;
    uint shift = 0u;
    for (uint j = 0u; j < 4u; ++j) {
      int8_t sb0 = int8_t((aux[isIdx >> 2u] >> ((isIdx & 3u) * 8u)) & 0xFFu);
      float dl0 = dAll * float(int(sb0) - 32);
      isIdx++;
      float s0 = 0.0f;
      for (uint l = 0u; l < 16u; ++l) {
        int low = int((q[l] >> shift) & 3u);
        int highSub = ((hm[l] & mask) != 0u) ? 0 : 4;
        s0 = fma(float(low - highSub), x[yOff + l], s0);
      }
      acc = fma(dl0, s0, acc);
      yOff += 16u;

      int8_t sb1 = int8_t((aux[isIdx >> 2u] >> ((isIdx & 3u) * 8u)) & 0xFFu);
      float dl1 = dAll * float(int(sb1) - 32);
      isIdx++;
      float s1 = 0.0f;
      for (uint l = 0u; l < 16u; ++l) {
        int low = int((q[l + 16u] >> shift) & 3u);
        int highSub = ((hm[l + 16u] & mask) != 0u) ? 0 : 4;
        s1 = fma(float(low - highSub), x[yOff + l], s1);
      }
      acc = fma(dl1, s1, acc);
      yOff += 16u;
      shift += 2u;
      mask <<= 1u;
    }
  }
  return acc;
}

inline float dot_iq4_nl_block(device const uint8_t* blk, device const float* x) {
  float d = read_f16_le(blk);
  device const uint8_t* q = blk + 2;
  float s = 0.0f;
  for (uint j = 0u; j < 16u; ++j) {
    uint8_t packed = q[j];
    s = fma(float(kIQ4NLValues[packed & 0x0Fu]), x[j], s);
    s = fma(float(kIQ4NLValues[packed >> 4u]), x[j + 16u], s);
  }
  return d * s;
}

inline float dot_iq4_xs_sub(device const uint8_t* blk, uint ib, device const float* x) {
  float d = read_f16_le(blk);
  uint scalesH = read_u16_le(blk + 2);
  uint lowNib = (blk[4 + (ib >> 1u)] >> (4u * (ib & 1u))) & 0x0Fu;
  uint highBits = ((scalesH >> (2u * ib)) & 0x03u) << 4u;
  float dl = d * float(int(lowNib | highBits) - 32);
  device const uint8_t* q = blk + 8 + ib * 16u;
  float s = 0.0f;
  for (uint j = 0u; j < 16u; ++j) {
    uint8_t packed = q[j];
    s = fma(float(kIQ4NLValues[packed & 0x0Fu]), x[j], s);
    s = fma(float(kIQ4NLValues[packed >> 4u]), x[j + 16u], s);
  }
  return dl * s;
}

inline float dot_iq2_xxs_sub(
    device const uint8_t* blk, uint ib32, device const float* x, device const uint32_t* iqGrid) {
  float d = read_f16_le(blk);
  uint32_t aux0 = read_u32_le(blk + 2 + ib32 * 8u);
  uint32_t aux1 = read_u32_le(blk + 6 + ib32 * 8u);
  float scale = d * (0.5f + float(aux1 >> 28u)) * 0.25f;
  float s = 0.0f;
  for (uint l = 0u; l < 4u; ++l) {
    uint gIdx = (aux0 >> (l * 8u)) & 0xFFu;
    uint gLo = iqGrid[0u + (gIdx << 1u)];
    uint gHi = iqGrid[0u + (gIdx << 1u) + 1u];
    uint signs = iq_expand_ksign7(aux1 >> (7u * l));
    s += iq_dot4(gLo, signs & 0x0Fu, x + l * 8u);
    s += iq_dot4(gHi, signs >> 4u, x + l * 8u + 4u);
  }
  return scale * s;
}

inline float dot_iq2_xs_sub(
    device const uint8_t* blk, uint ib32, device const float* x, device const uint32_t* iqGrid) {
  float d = read_f16_le(blk);
  uint8_t scByte = blk[66 + ib32];
  float sc0 = d * (0.5f + float(scByte & 0x0Fu)) * 0.25f;
  float sc1 = d * (0.5f + float(scByte >> 4u)) * 0.25f;
  float s0 = 0.0f, s1 = 0.0f;
  for (uint l = 0u; l < 4u; ++l) {
    uint q16 = read_u16_le(blk + 2 + (ib32 * 4u + l) * 2u);
    uint gIdx = q16 & 511u;
    uint gLo = iqGrid[512u + (gIdx << 1u)];
    uint gHi = iqGrid[512u + (gIdx << 1u) + 1u];
    uint signs = iq_expand_ksign7(q16 >> 9u);
    float part = iq_dot4(gLo, signs & 0x0Fu, x + l * 8u)
      + iq_dot4(gHi, signs >> 4u, x + l * 8u + 4u);
    if (l < 2u) {
      s0 += part;
    } else {
      s1 += part;
    }
  }
  return sc0 * s0 + sc1 * s1;
}

inline float dot_iq2_s_sub(
    device const uint8_t* blk, uint ib32, device const float* x, device const uint32_t* iqGrid) {
  float d = read_f16_le(blk);
  uint8_t scByte = blk[74 + ib32];
  float sc0 = d * (0.5f + float(scByte & 0x0Fu)) * 0.25f;
  float sc1 = d * (0.5f + float(scByte >> 4u)) * 0.25f;
  uint8_t qh = blk[66 + ib32];
  float s0 = 0.0f, s1 = 0.0f;
  for (uint l = 0u; l < 4u; ++l) {
    uint qLo = blk[2 + ib32 * 4u + l];
    uint gIdx = qLo | ((uint(qh) << (8u - 2u * l)) & 0x300u);
    uint gLo = iqGrid[1536u + (gIdx << 1u)];
    uint gHi = iqGrid[1536u + (gIdx << 1u) + 1u];
    uint signs = blk[34 + ib32 * 4u + l];
    float part = iq_dot4(gLo, signs & 0x0Fu, x + l * 8u)
      + iq_dot4(gHi, signs >> 4u, x + l * 8u + 4u);
    if (l < 2u) {
      s0 += part;
    } else {
      s1 += part;
    }
  }
  return sc0 * s0 + sc1 * s1;
}

inline float dot_iq3_xxs_sub(
    device const uint8_t* blk, uint ib32, device const float* x, device const uint32_t* iqGrid) {
  float d = read_f16_le(blk);
  uint32_t aux32 = read_u32_le(blk + 66 + ib32 * 4u);
  float scale = d * (0.5f + float(aux32 >> 28u)) * 0.5f;
  float s = 0.0f;
  for (uint l = 0u; l < 4u; ++l) {
    uint q16 = read_u16_le(blk + 2 + ib32 * 8u + (l << 1u));
    uint gLo = iqGrid[3584u + (q16 & 0xFFu)];
    uint gHi = iqGrid[3584u + (q16 >> 8u)];
    uint signs = iq_expand_ksign7(aux32 >> (7u * l));
    s += iq_dot4(gLo, signs & 0x0Fu, x + l * 8u);
    s += iq_dot4(gHi, signs >> 4u, x + l * 8u + 4u);
  }
  return scale * s;
}

inline float dot_iq3_s_sub(
    device const uint8_t* blk, uint ib32, device const float* x, device const uint32_t* iqGrid) {
  float d = read_f16_le(blk);
  uint8_t scByte = blk[106 + (ib32 >> 1u)];
  uint scNib = ((ib32 & 1u) != 0u) ? (scByte >> 4u) : (scByte & 0x0Fu);
  float scale = d * float(1u + 2u * scNib);
  uint8_t qh = blk[66 + ib32];
  float s = 0.0f;
  for (uint l = 0u; l < 4u; ++l) {
    uint q16 = read_u16_le(blk + 2 + ib32 * 8u + (l << 1u));
    uint gIdx0 = (q16 & 0xFFu) | ((uint(qh) << (8u - 2u * l)) & 256u);
    uint gIdx1 = (q16 >> 8u) | ((uint(qh) << (7u - 2u * l)) & 256u);
    uint gLo = iqGrid[3840u + gIdx0];
    uint gHi = iqGrid[3840u + gIdx1];
    uint signs = blk[74 + ib32 * 4u + l];
    s += iq_dot4(gLo, signs & 0x0Fu, x + l * 8u);
    s += iq_dot4(gHi, signs >> 4u, x + l * 8u + 4u);
  }
  return scale * s;
}

inline float dot_mxfp4_block(device const uint8_t* blk, device const float* x) {
  float d = e8m0_to_fp32_half(blk[0]);
  device const uint8_t* q = blk + 1;
  float s = 0.0f;
  for (uint j = 0u; j < 16u; ++j) {
    uint8_t packed = q[j];
    s = fma(float(kFP4Values[packed & 0x0Fu]), x[j], s);
    s = fma(float(kFP4Values[packed >> 4u]), x[j + 16u], s);
  }
  return d * s;
}

inline float dot_nvfp4_block(device const uint8_t* blk, device const float* x) {
  float acc = 0.0f;
  for (uint sb = 0u; sb < 4u; ++sb) {
    float d = ue4m3_to_fp32_half(blk[sb]);
    device const uint8_t* q = blk + 4 + sb * 8u;
    device const float* xs = x + sb * 16u;
    float s = 0.0f;
    for (uint j = 0u; j < 8u; ++j) {
      uint8_t packed = q[j];
      s = fma(float(kFP4Values[packed & 0x0Fu]), xs[j], s);
      s = fma(float(kFP4Values[packed >> 4u]), xs[j + 8u], s);
    }
    acc = fma(d, s, acc);
  }
  return acc;
}
