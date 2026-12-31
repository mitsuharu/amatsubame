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
  return as_type<uint16_t>(*reinterpret_cast<device const packed_uchar2*>(p));
}

inline uint32_t read_u32_le(device const uint8_t* p) {
  return as_type<uint32_t>(*reinterpret_cast<device const packed_uchar4*>(p));
}

inline float read_f16_le(device const uint8_t* p) {
  return float(*reinterpret_cast<device const half*>(p));
}

inline float read_bf16_le(device const uint8_t* p) {
  return as_type<float>(uint32_t(*reinterpret_cast<device const uint16_t*>(p)) << 16u);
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
  float4 xv = float4(*reinterpret_cast<device const packed_float4*>(x));
  float a0 = float(gWord & 0xFFu);
  float a1 = float((gWord >> 8u) & 0xFFu);
  float a2 = float((gWord >> 16u) & 0xFFu);
  float a3 = float((gWord >> 24u) & 0xFFu);
  float4 vv = float4(
    ((s4 & 1u) != 0u) ? -a0 : a0,
    ((s4 & 2u) != 0u) ? -a1 : a1,
    ((s4 & 4u) != 0u) ? -a2 : a2,
    ((s4 & 8u) != 0u) ? -a3 : a3);
  return dot(vv, xv);
}

inline float iq_dot4_vec(uint gWord, uint s4, float4 xv) {
  float a0 = float(gWord & 0xFFu);
  float a1 = float((gWord >> 8u) & 0xFFu);
  float a2 = float((gWord >> 16u) & 0xFFu);
  float a3 = float((gWord >> 24u) & 0xFFu);
  float4 vv = float4(
    ((s4 & 1u) != 0u) ? -a0 : a0,
    ((s4 & 2u) != 0u) ? -a1 : a1,
    ((s4 & 4u) != 0u) ? -a2 : a2,
    ((s4 & 8u) != 0u) ? -a3 : a3);
  return dot(vv, xv);
}

// フォーマットコード定義（MetalBackend.swift の MetalFormatCode と一致させる）:
//  0: F32, 1: F16, 2: BF16
//  3: Q8_0, 4: Q4_K, 5: Q5_K, 6: Q6_K, 7: Q2_K, 8: Q3_K
//  9: IQ4_NL, 10: IQ4_XS
// 11: IQ2_XXS, 12: IQ2_XS, 13: IQ2_S, 14: IQ3_XXS, 15: IQ3_S
// 16: MXFP4, 17: NVFP4
inline float dot_q8_0_block(device const uint8_t* blk, device const float* x) {
  float d = read_f16_le(blk);
  device const uint8_t* qs = blk + 2u;
  float s = 0.0f;
  for (uint i = 0u; i < 32u; i += 4u) {
    float4 xv = float4(*reinterpret_cast<device const packed_float4*>(x + i));
    char4 qc = char4(*reinterpret_cast<device const packed_char4*>(qs + i));
    s += dot(float4(qc), xv);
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
  device const uint32_t* q32 = reinterpret_cast<device const uint32_t*>(blk + 16u + subPair * 32u);
  float sumQ1 = 0.0f, sumX1 = 0.0f;
  float sumQ2 = 0.0f, sumX2 = 0.0f;
  for (uint i = 0u; i < 8u; ++i) {
    uint32_t qw = q32[i];
    uint l = i << 2u;
    float4 x1 = float4(*reinterpret_cast<device const packed_float4*>(x + l));
    float4 x2 = float4(*reinterpret_cast<device const packed_float4*>(x + 32u + l));
    float4 q1 = float4(float(qw & 0x0Fu), float((qw >> 8u) & 0x0Fu), float((qw >> 16u) & 0x0Fu), float((qw >> 24u) & 0x0Fu));
    float4 q2 = float4(float((qw >> 4u) & 0x0Fu), float((qw >> 12u) & 0x0Fu), float((qw >> 20u) & 0x0Fu), float((qw >> 28u) & 0x0Fu));
    sumQ1 += dot(q1, x1);
    sumX1 += (x1.x + x1.y) + (x1.z + x1.w);
    sumQ2 += dot(q2, x2);
    sumX2 += (x2.x + x2.y) + (x2.z + x2.w);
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
  device const uint32_t* qh32 = reinterpret_cast<device const uint32_t*>(blk + 16u);
  device const uint32_t* ql32 = reinterpret_cast<device const uint32_t*>(blk + 48u + subPair * 32u);
  uint sh1 = subPair * 2u;
  uint sh2 = sh1 + 1u;
  float sumQ1 = 0.0f, sumX1 = 0.0f;
  float sumQ2 = 0.0f, sumX2 = 0.0f;
  for (uint i = 0u; i < 8u; ++i) {
    uint32_t qlw = ql32[i];
    uint32_t qhw = qh32[i];
    uint l = i << 2u;
    float4 x1 = float4(*reinterpret_cast<device const packed_float4*>(x + l));
    float4 x2 = float4(*reinterpret_cast<device const packed_float4*>(x + 32u + l));
    uint h0 = (qhw >> 0u) & 0xFFu;
    uint h1 = (qhw >> 8u) & 0xFFu;
    uint h2 = (qhw >> 16u) & 0xFFu;
    uint h3 = (qhw >> 24u) & 0xFFu;
    float4 q1 = float4(
      float(((qlw >> 0u) & 0x0Fu) + (((h0 >> sh1) & 1u) << 4u)),
      float(((qlw >> 8u) & 0x0Fu) + (((h1 >> sh1) & 1u) << 4u)),
      float(((qlw >> 16u) & 0x0Fu) + (((h2 >> sh1) & 1u) << 4u)),
      float(((qlw >> 24u) & 0x0Fu) + (((h3 >> sh1) & 1u) << 4u)));
    float4 q2 = float4(
      float(((qlw >> 4u) & 0x0Fu) + (((h0 >> sh2) & 1u) << 4u)),
      float(((qlw >> 12u) & 0x0Fu) + (((h1 >> sh2) & 1u) << 4u)),
      float(((qlw >> 20u) & 0x0Fu) + (((h2 >> sh2) & 1u) << 4u)),
      float(((qlw >> 28u) & 0x0Fu) + (((h3 >> sh2) & 1u) << 4u)));
    sumQ1 += dot(q1, x1);
    sumX1 += (x1.x + x1.y) + (x1.z + x1.w);
    sumQ2 += dot(q2, x2);
    sumX2 += (x2.x + x2.y) + (x2.z + x2.w);
  }
  return fma(d1, sumQ1, -dm1 * sumX1) + fma(d2, sumQ2, -dm2 * sumX2);
}

// Q6_K (256 elems/blk): 8 lanes/blk × 32 elems/lane（大 K 向け・ヘッダ読出 4× 削減＋uint32 ロード）
// sub8: 0..3 -> half0 (j = 0..7, 8..15, 16..23, 24..31), 4..7 -> half1
inline float dot_q6_k_sub8(device const uint8_t* blk, uint sub8, device const float* x) {
  float d = read_f16_le(blk + 208u);
  uint halfIdx = sub8 >> 2u;
  uint jBase = (sub8 & 3u) << 3u; // 0, 8, 16, 24
  uint isIdx = jBase >> 4u;       // 0 or 1
  device const uint8_t* ql = blk + halfIdx * 64u + jBase;
  device const uint8_t* qh = blk + 128u + halfIdx * 32u + jBase;
  device const int8_t* sc = reinterpret_cast<device const int8_t*>(blk + 192u + halfIdx * 8u);
  float s0 = float(sc[isIdx + 0u]);
  float s2 = float(sc[isIdx + 2u]);
  float s4 = float(sc[isIdx + 4u]);
  float s6 = float(sc[isIdx + 6u]);
  device const float* xh = x + halfIdx * 128u + jBase;
  float a0 = 0.0f, a2 = 0.0f, a4 = 0.0f, a6 = 0.0f;
  for (uint i = 0u; i < 8u; i += 4u) {
    uint32_t ql0w = read_u32_le(ql + i);
    uint32_t ql32w = read_u32_le(ql + 32u + i);
    uint32_t qhw = read_u32_le(qh + i);
    float4 x0 = float4(*reinterpret_cast<device const packed_float4*>(xh + i + 0u));
    float4 x2 = float4(*reinterpret_cast<device const packed_float4*>(xh + i + 32u));
    float4 x4 = float4(*reinterpret_cast<device const packed_float4*>(xh + i + 64u));
    float4 x6 = float4(*reinterpret_cast<device const packed_float4*>(xh + i + 96u));
    float4 q0 = float4(
      float(int(((ql0w >> 0u) & 0x0Fu) | (((qhw >> 0u) & 3u) << 4u)) - 32),
      float(int(((ql0w >> 8u) & 0x0Fu) | (((qhw >> 8u) & 3u) << 4u)) - 32),
      float(int(((ql0w >> 16u) & 0x0Fu) | (((qhw >> 16u) & 3u) << 4u)) - 32),
      float(int(((ql0w >> 24u) & 0x0Fu) | (((qhw >> 24u) & 3u) << 4u)) - 32));
    float4 q2 = float4(
      float(int(((ql32w >> 0u) & 0x0Fu) | (((qhw >> 2u) & 3u) << 4u)) - 32),
      float(int(((ql32w >> 8u) & 0x0Fu) | (((qhw >> 10u) & 3u) << 4u)) - 32),
      float(int(((ql32w >> 16u) & 0x0Fu) | (((qhw >> 18u) & 3u) << 4u)) - 32),
      float(int(((ql32w >> 24u) & 0x0Fu) | (((qhw >> 26u) & 3u) << 4u)) - 32));
    float4 q4 = float4(
      float(int(((ql0w >> 4u) & 0x0Fu) | (((qhw >> 4u) & 3u) << 4u)) - 32),
      float(int(((ql0w >> 12u) & 0x0Fu) | (((qhw >> 12u) & 3u) << 4u)) - 32),
      float(int(((ql0w >> 20u) & 0x0Fu) | (((qhw >> 20u) & 3u) << 4u)) - 32),
      float(int(((ql0w >> 28u) & 0x0Fu) | (((qhw >> 28u) & 3u) << 4u)) - 32));
    float4 q6 = float4(
      float(int(((ql32w >> 4u) & 0x0Fu) | (((qhw >> 6u) & 3u) << 4u)) - 32),
      float(int(((ql32w >> 12u) & 0x0Fu) | (((qhw >> 14u) & 3u) << 4u)) - 32),
      float(int(((ql32w >> 20u) & 0x0Fu) | (((qhw >> 22u) & 3u) << 4u)) - 32),
      float(int(((ql32w >> 28u) & 0x0Fu) | (((qhw >> 30u) & 3u) << 4u)) - 32));
    a0 += dot(q0, x0);
    a2 += dot(q2, x2);
    a4 += dot(q4, x4);
    a6 += dot(q6, x6);
  }
  return d * (fma(s0, a0, fma(s2, a2, fma(s4, a4, s6 * a6))));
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

template <typename GridPtr>
inline float dot_iq3_xxs_sub(
    device const uint8_t* blk, uint ib32, device const float* x, GridPtr iqGrid, uint gridBase = 3584u) {
  float d = read_f16_le(blk);
  uint32_t aux32 = read_u32_le(blk + 66 + ib32 * 4u);
  float scale = d * (0.5f + float(aux32 >> 28u)) * 0.5f;
  float s = 0.0f;
  for (uint l = 0u; l < 4u; ++l) {
    uint q16 = read_u16_le(blk + 2 + ib32 * 8u + (l << 1u));
    uint gLo = iqGrid[gridBase + (q16 & 0xFFu)];
    uint gHi = iqGrid[gridBase + (q16 >> 8u)];
    uint signs = iq_expand_ksign7(aux32 >> (7u * l));
    s += iq_dot4(gLo, signs & 0x0Fu, x + l * 8u);
    s += iq_dot4(gHi, signs >> 4u, x + l * 8u + 4u);
  }
  return scale * s;
}

template <typename GridPtr>
inline float dot_iq3_s_sub(
    device const uint8_t* blk, uint ib32, device const float* x, GridPtr iqGrid, uint gridBase = 3840u) {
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
    uint gLo = iqGrid[gridBase + gIdx0];
    uint gHi = iqGrid[gridBase + gIdx1];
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

// MARK: - 32-Lane-Per-Superblock Vectorized Dot Helpers (100% SIMD Utilization even for K=256/512)

template <typename XPtr>
inline float iq_dot4_ptr(uint gWord, uint s4, XPtr x) {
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

// Q8_0 (32 elems/blk): 4 lanes/blk × 8 elems/lane
template <typename XPtr>
inline float dot_q8_0_lane4(device const uint8_t* blk, uint sub4, XPtr x) {
  float d = read_f16_le(blk);
  uint off = sub4 << 3u;
  device const uint8_t* qs = blk + 2u + off;
  float4 q0 = float4(char4(*reinterpret_cast<device const packed_char4*>(qs)));
  float4 q1 = float4(char4(*reinterpret_cast<device const packed_char4*>(qs + 4u)));
  float4 x0 = float4(x[off + 0u], x[off + 1u], x[off + 2u], x[off + 3u]);
  float4 x1 = float4(x[off + 4u], x[off + 5u], x[off + 6u], x[off + 7u]);
  return d * (dot(q0, x0) + dot(q1, x1));
}

// Q4_K (256 elems/blk): 32 lanes/blk × 8 elems/lane
template <typename XPtr>
inline float dot_q4_k_lane(device const uint8_t* blk, uint lane, XPtr x) {
  float d = read_f16_le(blk);
  float dmin = read_f16_le(blk + 2u);
  uint sp = lane >> 3u;
  uint j = (lane & 7u) << 2u;
  uint sc1, m1, sc2, m2;
  get_scale_min_k4(sp * 2u, blk + 4u, sc1, m1);
  get_scale_min_k4(sp * 2u + 1u, blk + 4u, sc2, m2);
  uint32_t qw = read_u32_le(blk + 16u + sp * 32u + j);
  float4 qLo = float4(
    float(qw & 0x0Fu), float((qw >> 8u) & 0x0Fu),
    float((qw >> 16u) & 0x0Fu), float((qw >> 24u) & 0x0Fu));
  float4 qHi = float4(
    float((qw >> 4u) & 0x0Fu), float((qw >> 12u) & 0x0Fu),
    float((qw >> 20u) & 0x0Fu), float((qw >> 28u) & 0x0Fu));
  XPtr xp = x + sp * 64u + j;
  float4 xLo = float4(xp[0], xp[1], xp[2], xp[3]);
  float4 xHi = float4(xp[32], xp[33], xp[34], xp[35]);
  float s1 = fma(d * float(sc1), dot(qLo, xLo), -(dmin * float(m1)) * (xLo.x + xLo.y + xLo.z + xLo.w));
  float s2 = fma(d * float(sc2), dot(qHi, xHi), -(dmin * float(m2)) * (xHi.x + xHi.y + xHi.z + xHi.w));
  return s1 + s2;
}

// Q5_K (256 elems/blk): 32 lanes/blk × 8 elems/lane
template <typename XPtr>
inline float dot_q5_k_lane(device const uint8_t* blk, uint lane, XPtr x) {
  float d = read_f16_le(blk);
  float dmin = read_f16_le(blk + 2u);
  uint sp = lane >> 3u;
  uint j = (lane & 7u) << 2u;
  uint sc1, m1, sc2, m2;
  get_scale_min_k4(sp * 2u, blk + 4u, sc1, m1);
  get_scale_min_k4(sp * 2u + 1u, blk + 4u, sc2, m2);
  uint32_t qlw = read_u32_le(blk + 48u + sp * 32u + j);
  uint32_t qhw = read_u32_le(blk + 16u + j);
  uint sh1 = sp * 2u;
  uint sh2 = sh1 + 1u;
  uint h0 = (qhw >> 0u) & 0xFFu;
  uint h1 = (qhw >> 8u) & 0xFFu;
  uint h2 = (qhw >> 16u) & 0xFFu;
  uint h3 = (qhw >> 24u) & 0xFFu;
  float4 qLo = float4(
    float(((qlw >> 0u) & 0x0Fu) + (((h0 >> sh1) & 1u) << 4u)),
    float(((qlw >> 8u) & 0x0Fu) + (((h1 >> sh1) & 1u) << 4u)),
    float(((qlw >> 16u) & 0x0Fu) + (((h2 >> sh1) & 1u) << 4u)),
    float(((qlw >> 24u) & 0x0Fu) + (((h3 >> sh1) & 1u) << 4u)));
  float4 qHi = float4(
    float(((qlw >> 4u) & 0x0Fu) + (((h0 >> sh2) & 1u) << 4u)),
    float(((qlw >> 12u) & 0x0Fu) + (((h1 >> sh2) & 1u) << 4u)),
    float(((qlw >> 20u) & 0x0Fu) + (((h2 >> sh2) & 1u) << 4u)),
    float(((qlw >> 28u) & 0x0Fu) + (((h3 >> sh2) & 1u) << 4u)));
  XPtr xp = x + sp * 64u + j;
  float4 xLo = float4(xp[0], xp[1], xp[2], xp[3]);
  float4 xHi = float4(xp[32], xp[33], xp[34], xp[35]);
  float s1 = fma(d * float(sc1), dot(qLo, xLo), -(dmin * float(m1)) * (xLo.x + xLo.y + xLo.z + xLo.w));
  float s2 = fma(d * float(sc2), dot(qHi, xHi), -(dmin * float(m2)) * (xHi.x + xHi.y + xHi.z + xHi.w));
  return s1 + s2;
}

// Q6_K (256 elems/blk): 32 lanes/blk × 8 elems/lane (coalesced across j=0..15)
template <typename XPtr>
inline float dot_q6_k_lane(device const uint8_t* blk, uint lane, XPtr x) {
  float d = read_f16_le(blk + 208u);
  uint halfIdx = lane >> 4u;
  uint j = lane & 15u;
  device const uint8_t* ql = blk + halfIdx * 64u;
  device const uint8_t* qh = blk + 128u + halfIdx * 32u;
  device const int8_t* sc = reinterpret_cast<device const int8_t*>(blk + 192u + halfIdx * 8u);
  XPtr xh = x + halfIdx * 128u;

  uint8_t ql0a = ql[j];
  uint8_t ql32a = ql[j + 32u];
  uint8_t qha = qh[j];
  float acc = 0.0f;
  acc = fma(float(sc[0]) * float(int((ql0a & 0x0Fu) | (((qha >> 0u) & 3u) << 4u)) - 32), xh[j + 0u], acc);
  acc = fma(float(sc[2]) * float(int((ql32a & 0x0Fu) | (((qha >> 2u) & 3u) << 4u)) - 32), xh[j + 32u], acc);
  acc = fma(float(sc[4]) * float(int((ql0a >> 4u) | (((qha >> 4u) & 3u) << 4u)) - 32), xh[j + 64u], acc);
  acc = fma(float(sc[6]) * float(int((ql32a >> 4u) | (((qha >> 6u) & 3u) << 4u)) - 32), xh[j + 96u], acc);

  uint j16 = j + 16u;
  uint8_t ql0b = ql[j16];
  uint8_t ql32b = ql[j16 + 32u];
  uint8_t qhb = qh[j16];
  acc = fma(float(sc[1]) * float(int((ql0b & 0x0Fu) | (((qhb >> 0u) & 3u) << 4u)) - 32), xh[j16 + 0u], acc);
  acc = fma(float(sc[3]) * float(int((ql32b & 0x0Fu) | (((qhb >> 2u) & 3u) << 4u)) - 32), xh[j16 + 32u], acc);
  acc = fma(float(sc[5]) * float(int((ql0b >> 4u) | (((qhb >> 4u) & 3u) << 4u)) - 32), xh[j16 + 64u], acc);
  acc = fma(float(sc[7]) * float(int((ql32b >> 4u) | (((qhb >> 6u) & 3u) << 4u)) - 32), xh[j16 + 96u], acc);
  return d * acc;
}

// IQ4_XS (256 elems/blk): 32 lanes/blk × 8 elems/lane
template <typename XPtr>
inline float dot_iq4_xs_lane(device const uint8_t* blk, uint lane, XPtr x) {
  uint ib = lane >> 2u;
  uint qOff = (lane & 3u) << 2u;
  float d = read_f16_le(blk);
  uint scalesH = read_u16_le(blk + 2u);
  uint lowNib = (blk[4u + (ib >> 1u)] >> (4u * (ib & 1u))) & 0x0Fu;
  uint highBits = ((scalesH >> (2u * ib)) & 0x03u) << 4u;
  float dl = d * float(int(lowNib | highBits) - 32);
  uint32_t qw = read_u32_le(blk + 8u + ib * 16u + qOff);
  XPtr xp = x + ib * 32u + qOff;
  float4 qLo = float4(
    float(kIQ4NLValues[(qw >> 0u) & 0x0Fu]), float(kIQ4NLValues[(qw >> 8u) & 0x0Fu]),
    float(kIQ4NLValues[(qw >> 16u) & 0x0Fu]), float(kIQ4NLValues[(qw >> 24u) & 0x0Fu]));
  float4 qHi = float4(
    float(kIQ4NLValues[(qw >> 4u) & 0x0Fu]), float(kIQ4NLValues[(qw >> 12u) & 0x0Fu]),
    float(kIQ4NLValues[(qw >> 20u) & 0x0Fu]), float(kIQ4NLValues[(qw >> 28u) & 0x0Fu]));
  float4 xLo = float4(xp[0], xp[1], xp[2], xp[3]);
  float4 xHi = float4(xp[16], xp[17], xp[18], xp[19]);
  return dl * (dot(qLo, xLo) + dot(qHi, xHi));
}

// IQ2_XXS / IQ2_XS / IQ2_S / IQ3_XXS / IQ3_S (256 elems/blk): 32 lanes/blk × 8 elems/lane
// Apple Silicon では発散するレーン別 LUT 参照は constant キャッシュでシリアライズされるため
// device（L1 データキャッシュ）または threadgroup SRAM キャッシュを使用する。
template <typename XPtr>
inline float dot_iq2_xxs_lane(
    device const uint8_t* blk, uint lane, XPtr x, device const uint32_t* iqGrid) {
  uint ib32 = lane >> 2u;
  uint l = lane & 3u;
  float d = read_f16_le(blk);
  uint32_t aux0 = read_u32_le(blk + 2u + ib32 * 8u);
  uint32_t aux1 = read_u32_le(blk + 6u + ib32 * 8u);
  float scale = d * (0.5f + float(aux1 >> 28u)) * 0.25f;
  uint gIdx = (aux0 >> (l * 8u)) & 0xFFu;
  uint gLo = iqGrid[0u + (gIdx << 1u)];
  uint gHi = iqGrid[0u + (gIdx << 1u) + 1u];
  uint signs = iq_expand_ksign7(aux1 >> (7u * l));
  XPtr xp = x + ib32 * 32u + l * 8u;
  return scale * (iq_dot4_ptr(gLo, signs & 0x0Fu, xp) + iq_dot4_ptr(gHi, signs >> 4u, xp + 4u));
}

template <typename XPtr>
inline float dot_iq2_xs_lane(
    device const uint8_t* blk, uint lane, XPtr x, device const uint32_t* iqGrid) {
  uint ib32 = lane >> 2u;
  uint l = lane & 3u;
  float d = read_f16_le(blk);
  uint8_t scByte = blk[66u + ib32];
  float scale = d * (0.5f + float((l < 2u) ? (scByte & 0x0Fu) : (scByte >> 4u))) * 0.25f;
  uint q16 = read_u16_le(blk + 2u + (ib32 * 4u + l) * 2u);
  uint gIdx = q16 & 511u;
  uint gLo = iqGrid[512u + (gIdx << 1u)];
  uint gHi = iqGrid[512u + (gIdx << 1u) + 1u];
  uint signs = iq_expand_ksign7(q16 >> 9u);
  XPtr xp = x + ib32 * 32u + l * 8u;
  return scale * (iq_dot4_ptr(gLo, signs & 0x0Fu, xp) + iq_dot4_ptr(gHi, signs >> 4u, xp + 4u));
}

template <typename XPtr>
inline float dot_iq2_s_lane(
    device const uint8_t* blk, uint lane, XPtr x, device const uint32_t* iqGrid) {
  uint ib32 = lane >> 2u;
  uint l = lane & 3u;
  float d = read_f16_le(blk);
  uint8_t scByte = blk[74u + ib32];
  float scale = d * (0.5f + float((l < 2u) ? (scByte & 0x0Fu) : (scByte >> 4u))) * 0.25f;
  uint8_t qh = blk[66u + ib32];
  uint qLo = blk[2u + ib32 * 4u + l];
  uint gIdx = qLo | ((uint(qh) << (8u - 2u * l)) & 0x300u);
  uint gLo = iqGrid[1536u + (gIdx << 1u)];
  uint gHi = iqGrid[1536u + (gIdx << 1u) + 1u];
  uint signs = blk[34u + ib32 * 4u + l];
  XPtr xp = x + ib32 * 32u + l * 8u;
  return scale * (iq_dot4_ptr(gLo, signs & 0x0Fu, xp) + iq_dot4_ptr(gHi, signs >> 4u, xp + 4u));
}

template <typename XPtr>
inline float dot_iq3_xxs_lane(
    device const uint8_t* blk, uint lane, XPtr x, device const uint32_t* iqGrid) {
  uint ib32 = lane >> 2u;
  uint l = lane & 3u;
  float d = read_f16_le(blk);
  uint32_t aux32 = read_u32_le(blk + 66u + ib32 * 4u);
  float scale = d * (0.5f + float(aux32 >> 28u)) * 0.5f;
  uint q16 = read_u16_le(blk + 2u + ib32 * 8u + (l << 1u));
  uint gLo = iqGrid[3584u + (q16 & 0xFFu)];
  uint gHi = iqGrid[3584u + (q16 >> 8u)];
  uint signs = iq_expand_ksign7(aux32 >> (7u * l));
  XPtr xp = x + ib32 * 32u + l * 8u;
  return scale * (iq_dot4_ptr(gLo, signs & 0x0Fu, xp) + iq_dot4_ptr(gHi, signs >> 4u, xp + 4u));
}

template <typename XPtr>
inline float dot_iq3_s_lane(
    device const uint8_t* blk, uint lane, XPtr x, device const uint32_t* iqGrid) {
  uint ib32 = lane >> 2u;
  uint l = lane & 3u;
  float d = read_f16_le(blk);
  uint8_t scByte = blk[106u + (ib32 >> 1u)];
  uint scNib = ((ib32 & 1u) != 0u) ? (scByte >> 4u) : (scByte & 0x0Fu);
  float scale = d * float(1u + 2u * scNib);
  uint8_t qh = blk[66u + ib32];
  uint q16 = read_u16_le(blk + 2u + ib32 * 8u + (l << 1u));
  uint gIdx0 = (q16 & 0xFFu) | ((uint(qh) << (8u - 2u * l)) & 256u);
  uint gIdx1 = (q16 >> 8u) | ((uint(qh) << (7u - 2u * l)) & 256u);
  uint gLo = iqGrid[3840u + gIdx0];
  uint gHi = iqGrid[3840u + gIdx1];
  uint signs = blk[74u + ib32 * 4u + l];
  XPtr xp = x + ib32 * 32u + l * 8u;
  return scale * (iq_dot4_ptr(gLo, signs & 0x0Fu, xp) + iq_dot4_ptr(gHi, signs >> 4u, xp + 4u));
}

// 4-列共有入力向け (float4 x0, x1 レジスタ再利用) 32-lane ヘルパ
inline float dot_q5_k_lane_vec(device const uint8_t* blk, uint lane, float4 xLo, float4 xHi) {
  float d = read_f16_le(blk);
  float dmin = read_f16_le(blk + 2u);
  uint sp = lane >> 3u;
  uint j = (lane & 7u) << 2u;
  uint sc1, m1, sc2, m2;
  get_scale_min_k4(sp * 2u, blk + 4u, sc1, m1);
  get_scale_min_k4(sp * 2u + 1u, blk + 4u, sc2, m2);
  uint32_t qlw = read_u32_le(blk + 48u + sp * 32u + j);
  uint32_t qhw = read_u32_le(blk + 16u + j);
  uint sh1 = sp * 2u;
  uint sh2 = sh1 + 1u;
  uint h0 = (qhw >> 0u) & 0xFFu, h1 = (qhw >> 8u) & 0xFFu, h2 = (qhw >> 16u) & 0xFFu, h3 = (qhw >> 24u) & 0xFFu;
  float4 qLo = float4(
    float(((qlw >> 0u) & 0x0Fu) + (((h0 >> sh1) & 1u) << 4u)),
    float(((qlw >> 8u) & 0x0Fu) + (((h1 >> sh1) & 1u) << 4u)),
    float(((qlw >> 16u) & 0x0Fu) + (((h2 >> sh1) & 1u) << 4u)),
    float(((qlw >> 24u) & 0x0Fu) + (((h3 >> sh1) & 1u) << 4u)));
  float4 qHi = float4(
    float(((qlw >> 4u) & 0x0Fu) + (((h0 >> sh2) & 1u) << 4u)),
    float(((qlw >> 12u) & 0x0Fu) + (((h1 >> sh2) & 1u) << 4u)),
    float(((qlw >> 20u) & 0x0Fu) + (((h2 >> sh2) & 1u) << 4u)),
    float(((qlw >> 28u) & 0x0Fu) + (((h3 >> sh2) & 1u) << 4u)));
  float s1 = fma(d * float(sc1), dot(qLo, xLo), -(dmin * float(m1)) * ((xLo.x + xLo.y) + (xLo.z + xLo.w)));
  float s2 = fma(d * float(sc2), dot(qHi, xHi), -(dmin * float(m2)) * ((xHi.x + xHi.y) + (xHi.z + xHi.w)));
  return s1 + s2;
}

inline float dot_q4_k_lane_vec(device const uint8_t* blk, uint lane, float4 xLo, float4 xHi) {
  float d = read_f16_le(blk);
  float dmin = read_f16_le(blk + 2u);
  uint sp = lane >> 3u;
  uint j = (lane & 7u) << 2u;
  uint sc1, m1, sc2, m2;
  get_scale_min_k4(sp * 2u, blk + 4u, sc1, m1);
  get_scale_min_k4(sp * 2u + 1u, blk + 4u, sc2, m2);
  uint32_t qw = read_u32_le(blk + 16u + sp * 32u + j);
  float4 qLo = float4(float(qw & 0x0Fu), float((qw >> 8u) & 0x0Fu), float((qw >> 16u) & 0x0Fu), float((qw >> 24u) & 0x0Fu));
  float4 qHi = float4(float((qw >> 4u) & 0x0Fu), float((qw >> 12u) & 0x0Fu), float((qw >> 20u) & 0x0Fu), float((qw >> 28u) & 0x0Fu));
  float s1 = fma(d * float(sc1), dot(qLo, xLo), -(dmin * float(m1)) * ((xLo.x + xLo.y) + (xLo.z + xLo.w)));
  float s2 = fma(d * float(sc2), dot(qHi, xHi), -(dmin * float(m2)) * ((xHi.x + xHi.y) + (xHi.z + xHi.w)));
  return s1 + s2;
}

template <typename GridPtr>
inline float dot_iq3_s_lane_vec(
    device const uint8_t* blk, uint lane, float4 x0, float4 x1, GridPtr iqGrid, uint gridBase = 3840u) {
  uint ib32 = lane >> 2u;
  uint l = lane & 3u;
  float d = read_f16_le(blk);
  uint8_t scByte = blk[106u + (ib32 >> 1u)];
  uint scNib = ((ib32 & 1u) != 0u) ? (scByte >> 4u) : (scByte & 0x0Fu);
  float scale = d * float(1u + 2u * scNib);
  uint8_t qh = blk[66u + ib32];
  uint q16 = read_u16_le(blk + 2u + ib32 * 8u + (l << 1u));
  uint gIdx0 = (q16 & 0xFFu) | ((uint(qh) << (8u - 2u * l)) & 256u);
  uint gIdx1 = (q16 >> 8u) | ((uint(qh) << (7u - 2u * l)) & 256u);
  uint gLo = iqGrid[gridBase + gIdx0];
  uint gHi = iqGrid[gridBase + gIdx1];
  uint signs = blk[74u + ib32 * 4u + l];
  return scale * (iq_dot4_vec(gLo, signs & 0x0Fu, x0) + iq_dot4_vec(gHi, signs >> 4u, x1));
}

template <typename GridPtr>
inline float dot_iq3_xxs_lane_vec(
    device const uint8_t* blk, uint lane, float4 x0, float4 x1, GridPtr iqGrid, uint gridBase = 3584u) {
  uint ib32 = lane >> 2u;
  uint l = lane & 3u;
  float d = read_f16_le(blk);
  uint32_t aux32 = read_u32_le(blk + 66u + ib32 * 4u);
  float scale = d * (0.5f + float(aux32 >> 28u)) * 0.5f;
  uint q16 = read_u16_le(blk + 2u + ib32 * 8u + (l << 1u));
  uint gLo = iqGrid[gridBase + (q16 & 0xFFu)];
  uint gHi = iqGrid[gridBase + (q16 >> 8u)];
  uint signs = iq_expand_ksign7(aux32 >> (7u * l));
  return scale * (iq_dot4_vec(gLo, signs & 0x0Fu, x0) + iq_dot4_vec(gHi, signs >> 4u, x1));
}

inline float dot_iq2_s_lane_vec(
    device const uint8_t* blk, uint lane, float4 x0, float4 x1, device const uint32_t* iqGrid) {
  uint ib32 = lane >> 2u;
  uint l = lane & 3u;
  float d = read_f16_le(blk);
  uint8_t scByte = blk[74u + ib32];
  float scale = d * (0.5f + float((l < 2u) ? (scByte & 0x0Fu) : (scByte >> 4u))) * 0.25f;
  uint8_t qh = blk[66u + ib32];
  uint qLo = blk[2u + ib32 * 4u + l];
  uint gIdx = qLo | ((uint(qh) << (8u - 2u * l)) & 0x300u);
  uint gLo = iqGrid[1536u + (gIdx << 1u)];
  uint gHi = iqGrid[1536u + (gIdx << 1u) + 1u];
  uint signs = blk[34u + ib32 * 4u + l];
  return scale * (iq_dot4_vec(gLo, signs & 0x0Fu, x0) + iq_dot4_vec(gHi, signs >> 4u, x1));
}

inline float dot_iq4_xs_lane_vec(device const uint8_t* blk, uint lane, float4 xLo, float4 xHi) {
  uint ib = lane >> 2u;
  uint qOff = (lane & 3u) << 2u;
  float d = read_f16_le(blk);
  uint scalesH = read_u16_le(blk + 2u);
  uint lowNib = (blk[4u + (ib >> 1u)] >> (4u * (ib & 1u))) & 0x0Fu;
  uint highBits = ((scalesH >> (2u * ib)) & 0x03u) << 4u;
  float dl = d * float(int(lowNib | highBits) - 32);
  uint32_t qw = read_u32_le(blk + 8u + ib * 16u + qOff);
  float4 qLo = float4(
    float(kIQ4NLValues[(qw >> 0u) & 0x0Fu]), float(kIQ4NLValues[(qw >> 8u) & 0x0Fu]),
    float(kIQ4NLValues[(qw >> 16u) & 0x0Fu]), float(kIQ4NLValues[(qw >> 24u) & 0x0Fu]));
  float4 qHi = float4(
    float(kIQ4NLValues[(qw >> 4u) & 0x0Fu]), float(kIQ4NLValues[(qw >> 12u) & 0x0Fu]),
    float(kIQ4NLValues[(qw >> 20u) & 0x0Fu]), float(kIQ4NLValues[(qw >> 28u) & 0x0Fu]));
  return dl * (dot(qLo, xLo) + dot(qHi, xHi));
}

// 2 列共有入力 (x を 1 回だけロードして 2 重み行 [Dense 2 列 / MoE Gate+Up] でレジスタ再利用)
inline void dot_q4_k_subpair_2col(
    device const uint8_t* b0, device const uint8_t* b1, uint subPair, device const float* x,
    thread float& out0, thread float& out1) {
  float d0 = read_f16_le(b0), dm0 = read_f16_le(b0 + 2u);
  float d1 = read_f16_le(b1), dm1 = read_f16_le(b1 + 2u);
  uint sc10, m10, sc20, m20, sc11, m11, sc21, m21;
  get_scale_min_k4(subPair * 2u, b0 + 4u, sc10, m10);
  get_scale_min_k4(subPair * 2u + 1u, b0 + 4u, sc20, m20);
  get_scale_min_k4(subPair * 2u, b1 + 4u, sc11, m11);
  get_scale_min_k4(subPair * 2u + 1u, b1 + 4u, sc21, m21);
  device const uint32_t* q0 = reinterpret_cast<device const uint32_t*>(b0 + 16u + subPair * 32u);
  device const uint32_t* q1 = reinterpret_cast<device const uint32_t*>(b1 + 16u + subPair * 32u);
  float sq10 = 0.0f, sq20 = 0.0f, sq11 = 0.0f, sq21 = 0.0f;
  float sx1 = 0.0f, sx2 = 0.0f;
  for (uint i = 0u; i < 8u; ++i) {
    uint l = i << 2u;
    float4 x1 = float4(*reinterpret_cast<device const packed_float4*>(x + l));
    float4 x2 = float4(*reinterpret_cast<device const packed_float4*>(x + 32u + l));
    sx1 += (x1.x + x1.y) + (x1.z + x1.w);
    sx2 += (x2.x + x2.y) + (x2.z + x2.w);
    uint32_t w0 = q0[i], w1 = q1[i];
    sq10 += dot(float4(float(w0 & 0x0Fu), float((w0 >> 8u) & 0x0Fu), float((w0 >> 16u) & 0x0Fu), float((w0 >> 24u) & 0x0Fu)), x1);
    sq20 += dot(float4(float((w0 >> 4u) & 0x0Fu), float((w0 >> 12u) & 0x0Fu), float((w0 >> 20u) & 0x0Fu), float((w0 >> 28u) & 0x0Fu)), x2);
    sq11 += dot(float4(float(w1 & 0x0Fu), float((w1 >> 8u) & 0x0Fu), float((w1 >> 16u) & 0x0Fu), float((w1 >> 24u) & 0x0Fu)), x1);
    sq21 += dot(float4(float((w1 >> 4u) & 0x0Fu), float((w1 >> 12u) & 0x0Fu), float((w1 >> 20u) & 0x0Fu), float((w1 >> 28u) & 0x0Fu)), x2);
  }
  out0 += fma(d0 * float(sc10), sq10, -(dm0 * float(m10)) * sx1) + fma(d0 * float(sc20), sq20, -(dm0 * float(m20)) * sx2);
  out1 += fma(d1 * float(sc11), sq11, -(dm1 * float(m11)) * sx1) + fma(d1 * float(sc21), sq21, -(dm1 * float(m21)) * sx2);
}

inline void dot_q5_k_subpair_2col(
    device const uint8_t* b0, device const uint8_t* b1, uint subPair, device const float* x,
    thread float& out0, thread float& out1) {
  float d0 = read_f16_le(b0), dm0 = read_f16_le(b0 + 2u);
  float d1 = read_f16_le(b1), dm1 = read_f16_le(b1 + 2u);
  uint sc10, m10, sc20, m20, sc11, m11, sc21, m21;
  get_scale_min_k4(subPair * 2u, b0 + 4u, sc10, m10);
  get_scale_min_k4(subPair * 2u + 1u, b0 + 4u, sc20, m20);
  get_scale_min_k4(subPair * 2u, b1 + 4u, sc11, m11);
  get_scale_min_k4(subPair * 2u + 1u, b1 + 4u, sc21, m21);
  device const uint32_t* qh0 = reinterpret_cast<device const uint32_t*>(b0 + 16u);
  device const uint32_t* ql0 = reinterpret_cast<device const uint32_t*>(b0 + 48u + subPair * 32u);
  device const uint32_t* qh1 = reinterpret_cast<device const uint32_t*>(b1 + 16u);
  device const uint32_t* ql1 = reinterpret_cast<device const uint32_t*>(b1 + 48u + subPair * 32u);
  uint sh1 = subPair * 2u, sh2 = sh1 + 1u;
  float sq10 = 0.0f, sq20 = 0.0f, sq11 = 0.0f, sq21 = 0.0f;
  float sx1 = 0.0f, sx2 = 0.0f;
  for (uint i = 0u; i < 8u; ++i) {
    uint l = i << 2u;
    float4 x1 = float4(*reinterpret_cast<device const packed_float4*>(x + l));
    float4 x2 = float4(*reinterpret_cast<device const packed_float4*>(x + 32u + l));
    sx1 += (x1.x + x1.y) + (x1.z + x1.w);
    sx2 += (x2.x + x2.y) + (x2.z + x2.w);
    uint32_t lw0 = ql0[i], hw0 = qh0[i];
    sq10 += dot(float4(
      float(((lw0 >> 0u) & 0x0Fu) + ((((hw0 >> 0u) >> sh1) & 1u) << 4u)),
      float(((lw0 >> 8u) & 0x0Fu) + ((((hw0 >> 8u) >> sh1) & 1u) << 4u)),
      float(((lw0 >> 16u) & 0x0Fu) + ((((hw0 >> 16u) >> sh1) & 1u) << 4u)),
      float(((lw0 >> 24u) & 0x0Fu) + ((((hw0 >> 24u) >> sh1) & 1u) << 4u))), x1);
    sq20 += dot(float4(
      float(((lw0 >> 4u) & 0x0Fu) + ((((hw0 >> 0u) >> sh2) & 1u) << 4u)),
      float(((lw0 >> 12u) & 0x0Fu) + ((((hw0 >> 8u) >> sh2) & 1u) << 4u)),
      float(((lw0 >> 20u) & 0x0Fu) + ((((hw0 >> 16u) >> sh2) & 1u) << 4u)),
      float(((lw0 >> 28u) & 0x0Fu) + ((((hw0 >> 24u) >> sh2) & 1u) << 4u))), x2);
    uint32_t lw1 = ql1[i], hw1 = qh1[i];
    sq11 += dot(float4(
      float(((lw1 >> 0u) & 0x0Fu) + ((((hw1 >> 0u) >> sh1) & 1u) << 4u)),
      float(((lw1 >> 8u) & 0x0Fu) + ((((hw1 >> 8u) >> sh1) & 1u) << 4u)),
      float(((lw1 >> 16u) & 0x0Fu) + ((((hw1 >> 16u) >> sh1) & 1u) << 4u)),
      float(((lw1 >> 24u) & 0x0Fu) + ((((hw1 >> 24u) >> sh1) & 1u) << 4u))), x1);
    sq21 += dot(float4(
      float(((lw1 >> 4u) & 0x0Fu) + ((((hw1 >> 0u) >> sh2) & 1u) << 4u)),
      float(((lw1 >> 12u) & 0x0Fu) + ((((hw1 >> 8u) >> sh2) & 1u) << 4u)),
      float(((lw1 >> 20u) & 0x0Fu) + ((((hw1 >> 16u) >> sh2) & 1u) << 4u)),
      float(((lw1 >> 28u) & 0x0Fu) + ((((hw1 >> 24u) >> sh2) & 1u) << 4u))), x2);
  }
  out0 += fma(d0 * float(sc10), sq10, -(dm0 * float(m10)) * sx1) + fma(d0 * float(sc20), sq20, -(dm0 * float(m20)) * sx2);
  out1 += fma(d1 * float(sc11), sq11, -(dm1 * float(m11)) * sx1) + fma(d1 * float(sc21), sq21, -(dm1 * float(m21)) * sx2);
}

// ベクトル化 Q6_K 2 列共有入力 (uint32 ql/qh + packed_float4 x: ロード命令を 4 分の 1 に圧縮)
inline void dot_q6_k_lane_2col(
    device const uint8_t* b0, device const uint8_t* b1, uint lane, device const float* x,
    thread float& out0, thread float& out1) {
  uint halfIdx = lane >> 4u;
  uint isHi = (lane >> 3u) & 1u;
  uint j4 = (lane & 7u) << 2u;
  uint scOff = j4 >> 4u;
  device const float* xh = x + halfIdx * 128u + isHi * 64u + j4;
  float4 xA = float4(*reinterpret_cast<device const packed_float4*>(xh));
  float4 xB = float4(*reinterpret_cast<device const packed_float4*>(xh + 32u));
  uint shA = isHi * 4u;
  uint shB = shA + 2u;
  uint nibSh = isHi * 4u;
  {
    float d = read_f16_le(b0 + 208u);
    device const uint8_t* ql = b0 + halfIdx * 64u + j4;
    device const uint8_t* qh = b0 + 128u + halfIdx * 32u + j4;
    device const int8_t* sc = reinterpret_cast<device const int8_t*>(b0 + 192u + halfIdx * 8u);
    uint32_t ql0 = read_u32_le(ql);
    uint32_t ql32 = read_u32_le(ql + 32u);
    uint32_t qhw = read_u32_le(qh);
    float4 qA = float4(
      float(int((((ql0 >> (0u + nibSh)) & 0x0Fu) | (((qhw >> (0u + shA)) & 3u) << 4u))) - 32),
      float(int((((ql0 >> (8u + nibSh)) & 0x0Fu) | (((qhw >> (8u + shA)) & 3u) << 4u))) - 32),
      float(int((((ql0 >> (16u + nibSh)) & 0x0Fu) | (((qhw >> (16u + shA)) & 3u) << 4u))) - 32),
      float(int((((ql0 >> (24u + nibSh)) & 0x0Fu) | (((qhw >> (24u + shA)) & 3u) << 4u))) - 32));
    float4 qB = float4(
      float(int((((ql32 >> (0u + nibSh)) & 0x0Fu) | (((qhw >> (0u + shB)) & 3u) << 4u))) - 32),
      float(int((((ql32 >> (8u + nibSh)) & 0x0Fu) | (((qhw >> (8u + shB)) & 3u) << 4u))) - 32),
      float(int((((ql32 >> (16u + nibSh)) & 0x0Fu) | (((qhw >> (16u + shB)) & 3u) << 4u))) - 32),
      float(int((((ql32 >> (24u + nibSh)) & 0x0Fu) | (((qhw >> (24u + shB)) & 3u) << 4u))) - 32));
    float scA = float(sc[(isHi ? 4u : 0u) + scOff]);
    float scB = float(sc[(isHi ? 6u : 2u) + scOff]);
    out0 += d * (scA * dot(qA, xA) + scB * dot(qB, xB));
  }
  {
    float d = read_f16_le(b1 + 208u);
    device const uint8_t* ql = b1 + halfIdx * 64u + j4;
    device const uint8_t* qh = b1 + 128u + halfIdx * 32u + j4;
    device const int8_t* sc = reinterpret_cast<device const int8_t*>(b1 + 192u + halfIdx * 8u);
    uint32_t ql0 = read_u32_le(ql);
    uint32_t ql32 = read_u32_le(ql + 32u);
    uint32_t qhw = read_u32_le(qh);
    float4 qA = float4(
      float(int((((ql0 >> (0u + nibSh)) & 0x0Fu) | (((qhw >> (0u + shA)) & 3u) << 4u))) - 32),
      float(int((((ql0 >> (8u + nibSh)) & 0x0Fu) | (((qhw >> (8u + shA)) & 3u) << 4u))) - 32),
      float(int((((ql0 >> (16u + nibSh)) & 0x0Fu) | (((qhw >> (16u + shA)) & 3u) << 4u))) - 32),
      float(int((((ql0 >> (24u + nibSh)) & 0x0Fu) | (((qhw >> (24u + shA)) & 3u) << 4u))) - 32));
    float4 qB = float4(
      float(int((((ql32 >> (0u + nibSh)) & 0x0Fu) | (((qhw >> (0u + shB)) & 3u) << 4u))) - 32),
      float(int((((ql32 >> (8u + nibSh)) & 0x0Fu) | (((qhw >> (8u + shB)) & 3u) << 4u))) - 32),
      float(int((((ql32 >> (16u + nibSh)) & 0x0Fu) | (((qhw >> (16u + shB)) & 3u) << 4u))) - 32),
      float(int((((ql32 >> (24u + nibSh)) & 0x0Fu) | (((qhw >> (24u + shB)) & 3u) << 4u))) - 32));
    float scA = float(sc[(isHi ? 4u : 0u) + scOff]);
    float scB = float(sc[(isHi ? 6u : 2u) + scOff]);
    out1 += d * (scA * dot(qA, xA) + scB * dot(qB, xB));
  }
}

template <typename GridPtr>
inline void dot_iq3_xxs_sub_2col(
    device const uint8_t* b0, device const uint8_t* b1, uint ib32, device const float* x,
    GridPtr iqGrid, uint gridBase, thread float& out0, thread float& out1) {
  float d0 = read_f16_le(b0);
  uint32_t aux0 = read_u32_le(b0 + 66u + ib32 * 4u);
  float s0 = d0 * (0.5f + float(aux0 >> 28u)) * 0.5f;
  float d1 = read_f16_le(b1);
  uint32_t aux1 = read_u32_le(b1 + 66u + ib32 * 4u);
  float s1 = d1 * (0.5f + float(aux1 >> 28u)) * 0.5f;
  float acc0 = 0.0f, acc1 = 0.0f;
  for (uint l = 0u; l < 4u; ++l) {
    float4 x0 = float4(*reinterpret_cast<device const packed_float4*>(x + l * 8u));
    float4 x1 = float4(*reinterpret_cast<device const packed_float4*>(x + l * 8u + 4u));
    uint q0 = read_u16_le(b0 + 2u + ib32 * 8u + (l << 1u));
    uint sg0 = iq_expand_ksign7(aux0 >> (7u * l));
    acc0 += iq_dot4_vec(iqGrid[gridBase + (q0 & 0xFFu)], sg0 & 0x0Fu, x0)
          + iq_dot4_vec(iqGrid[gridBase + (q0 >> 8u)], sg0 >> 4u, x1);
    uint q1 = read_u16_le(b1 + 2u + ib32 * 8u + (l << 1u));
    uint sg1 = iq_expand_ksign7(aux1 >> (7u * l));
    acc1 += iq_dot4_vec(iqGrid[gridBase + (q1 & 0xFFu)], sg1 & 0x0Fu, x0)
          + iq_dot4_vec(iqGrid[gridBase + (q1 >> 8u)], sg1 >> 4u, x1);
  }
  out0 += s0 * acc0;
  out1 += s1 * acc1;
}

inline void dot_iq4_xs_sub_2col_sram(
    device const uint8_t* b0, device const uint8_t* b1, uint ib, device const float* x,
    threadgroup const float* sIQ4, thread float& out0, thread float& out1) {
  float d0 = read_f16_le(b0);
  uint sh0 = read_u16_le(b0 + 2u);
  float dl0 = d0 * float(int(((b0[4u + (ib >> 1u)] >> (4u * (ib & 1u))) & 0x0Fu) | (((sh0 >> (2u * ib)) & 0x03u) << 4u)) - 32);
  float d1 = read_f16_le(b1);
  uint sh1 = read_u16_le(b1 + 2u);
  float dl1 = d1 * float(int(((b1[4u + (ib >> 1u)] >> (4u * (ib & 1u))) & 0x0Fu) | (((sh1 >> (2u * ib)) & 0x03u) << 4u)) - 32);
  device const uint32_t* q0 = reinterpret_cast<device const uint32_t*>(b0 + 8u + ib * 16u);
  device const uint32_t* q1 = reinterpret_cast<device const uint32_t*>(b1 + 8u + ib * 16u);
  float acc0 = 0.0f, acc1 = 0.0f;
  for (uint i = 0u; i < 4u; ++i) {
    uint l = i << 2u;
    float4 xLo = float4(*reinterpret_cast<device const packed_float4*>(x + l));
    float4 xHi = float4(*reinterpret_cast<device const packed_float4*>(x + 16u + l));
    uint32_t w0 = q0[i];
    acc0 += dot(float4(sIQ4[(w0 >> 0u) & 0x0Fu], sIQ4[(w0 >> 8u) & 0x0Fu], sIQ4[(w0 >> 16u) & 0x0Fu], sIQ4[(w0 >> 24u) & 0x0Fu]), xLo)
          + dot(float4(sIQ4[(w0 >> 4u) & 0x0Fu], sIQ4[(w0 >> 12u) & 0x0Fu], sIQ4[(w0 >> 20u) & 0x0Fu], sIQ4[(w0 >> 28u) & 0x0Fu]), xHi);
    uint32_t w1 = q1[i];
    acc1 += dot(float4(sIQ4[(w1 >> 0u) & 0x0Fu], sIQ4[(w1 >> 8u) & 0x0Fu], sIQ4[(w1 >> 16u) & 0x0Fu], sIQ4[(w1 >> 24u) & 0x0Fu]), xLo)
          + dot(float4(sIQ4[(w1 >> 4u) & 0x0Fu], sIQ4[(w1 >> 12u) & 0x0Fu], sIQ4[(w1 >> 20u) & 0x0Fu], sIQ4[(w1 >> 28u) & 0x0Fu]), xHi);
  }
  out0 += dl0 * acc0;
  out1 += dl1 * acc1;
}
