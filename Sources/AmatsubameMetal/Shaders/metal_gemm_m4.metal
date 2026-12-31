// Apple Silicon Metal 4 Hardware Neural Accelerator (mpp::tensor_ops::matmul2d, BK=64)
// - cast_f32_to_f16_vec4 + gemm_m4_devA_t (device half A 直接入力, BK=64, 8 KiB smem, ~13+ TFLOPS)
// - hc_up_m4_sigmoid_mul_mean_t (Prefill Hyper-Connections Up + scaledSilu + Sigmoid*Normed + Mean 完全融合)
// - moe_gu_m4_t / moe_dn_m4_t (BM=16 [pp64..256] / BM=32 [pp512..2048+], BK=64 で 1 thread = 32 要素フルブロック,
//   レジスタ SwiGLU + 連続コアレス Cs 書き出し, IQ4/IQ3_XXS/IQ3_S/IQ2_S threadgroup SRAM LUT キャッシュ)
// 起動時 Capability 判定（supportsFamily(.metal4)）で Apple M5 以降に自動適用される。

#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp::tensor_ops;

struct CastF16Params {
  uint count;
  uint srcOffset;
};

kernel void cast_f32_to_f16_vec4(
    device const float* src [[buffer(0)]],
    device half* dst [[buffer(1)]],
    constant CastF16Params& pc [[buffer(2)]],
    uint gid [[thread_position_in_grid]]) {
  uint idx = gid * 4u;
  if (idx + 3u < pc.count) {
    float4 v = float4(*reinterpret_cast<device const packed_float4*>(src + pc.srcOffset + idx));
    *reinterpret_cast<device half4*>(dst + idx) = half4(v);
  } else {
    for (uint i = idx; i < pc.count; ++i) {
      dst[i] = half(src[pc.srcOffset + i]);
    }
  }
}

// 純 half4 IQ アンパック（FP32 変換を排除して IQ3_XXS / IQ3_S / IQ2_S のデクォンタイズを高速化）
inline void iq_unpack4_half_m4(uint gWord, uint s4, half hScale, threadgroup half* dst) {
  half4 av = half4(
    half(gWord & 0xFFu),
    half((gWord >> 8u) & 0xFFu),
    half((gWord >> 16u) & 0xFFu),
    half((gWord >> 24u) & 0xFFu));
  half negS = -hScale;
  half4 sv = half4(
    ((s4 & 1u) != 0u) ? negS : hScale,
    ((s4 & 2u) != 0u) ? negS : hScale,
    ((s4 & 4u) != 0u) ? negS : hScale,
    ((s4 & 8u) != 0u) ? negS : hScale);
  *reinterpret_cast<threadgroup half4*>(dst) = av * sv;
}

// BK=64 向け 32 連続要素一括デクォンタイズ:
// 1 スレッドが丸ごと 1 サブブロック（32 要素）を処理することで、ブロックヘッダ・スケール読出および
// IQ4_XS の q32 読出を半減し、さらに threadgroup SRAM 上の sIQ4[16] / sGrid[...] により
// Apple Silicon constant キャッシュの分岐シリアライズを完全排除する。
template <uint kFmt, typename GridPtr>
inline void dequant32_to_half_m4_t(
    device const uint8_t* wRow,
    uint k0,
    uint side32,
    GridPtr iqGrid,
    uint gridBase,
    threadgroup const half* sIQ4,
    threadgroup half* dst) {
  uint kStart = k0 + side32 * 32u;
  threadgroup half4* dst4 = reinterpret_cast<threadgroup half4*>(dst);
  if (kFmt == 3u) { // Q8_0: 1 フルブロック (32 要素)
    uint b = kStart >> 5u;
    device const uint8_t* blk = wRow + b * 34u;
    half4 dv = half4(*reinterpret_cast<device const half*>(blk));
    device const uint8_t* qs = blk + 2u;
    for (uint i = 0u; i < 8u; ++i) {
      dst4[i] = dv * half4(char4(*reinterpret_cast<device const packed_char4*>(qs + i * 4u)));
    }
  } else if (kFmt == 4u) { // Q4_K: 1 半サブペア (32 要素, isHi == side32)
    uint b = kStart >> 8u;
    uint kIn = kStart & 255u;
    uint sp = kIn >> 6u;
    uint isHi = (kIn >> 5u) & 1u;
    device const uint8_t* blk = wRow + b * 144u;
    uint sc, m;
    get_scale_min_k4(sp * 2u + isHi, blk + 4u, sc, m);
    half4 dl = half4(half(float(*reinterpret_cast<device const half*>(blk)) * float(sc)));
    half4 negMl = half4(-half(float(*reinterpret_cast<device const half*>(blk + 2u)) * float(m)));
    device const uint32_t* q32 = reinterpret_cast<device const uint32_t*>(blk + 16u + sp * 32u);
    if (isHi == 0u) {
      for (uint i = 0u; i < 8u; ++i) {
        uint32_t qw = q32[i];
        half4 qv = half4(half(qw & 0x0Fu), half((qw >> 8u) & 0x0Fu), half((qw >> 16u) & 0x0Fu), half((qw >> 24u) & 0x0Fu));
        dst4[i] = fma(dl, qv, negMl);
      }
    } else {
      for (uint i = 0u; i < 8u; ++i) {
        uint32_t qw = q32[i];
        half4 qv = half4(half((qw >> 4u) & 0x0Fu), half((qw >> 12u) & 0x0Fu), half((qw >> 20u) & 0x0Fu), half((qw >> 28u) & 0x0Fu));
        dst4[i] = fma(dl, qv, negMl);
      }
    }
  } else if (kFmt == 5u) { // Q5_K: 1 半サブペア (32 要素)
    uint b = kStart >> 8u;
    uint kIn = kStart & 255u;
    uint sp = kIn >> 6u;
    uint isHi = (kIn >> 5u) & 1u;
    device const uint8_t* blk = wRow + b * 176u;
    uint sc, m;
    get_scale_min_k4(sp * 2u + isHi, blk + 4u, sc, m);
    half4 dl = half4(half(float(*reinterpret_cast<device const half*>(blk)) * float(sc)));
    half4 negMl = half4(-half(float(*reinterpret_cast<device const half*>(blk + 2u)) * float(m)));
    device const uint32_t* qh32 = reinterpret_cast<device const uint32_t*>(blk + 16u);
    device const uint32_t* ql32 = reinterpret_cast<device const uint32_t*>(blk + 48u + sp * 32u);
    uint sh = sp * 2u + isHi;
    if (isHi == 0u) {
      for (uint i = 0u; i < 8u; ++i) {
        uint32_t qlw = ql32[i], qhw = qh32[i];
        half4 qv = half4(
          half(((qlw >> 0u) & 0x0Fu) + ((((qhw >> 0u) >> sh) & 1u) << 4u)),
          half(((qlw >> 8u) & 0x0Fu) + ((((qhw >> 8u) >> sh) & 1u) << 4u)),
          half(((qlw >> 16u) & 0x0Fu) + ((((qhw >> 16u) >> sh) & 1u) << 4u)),
          half(((qlw >> 24u) & 0x0Fu) + ((((qhw >> 24u) >> sh) & 1u) << 4u)));
        dst4[i] = fma(dl, qv, negMl);
      }
    } else {
      for (uint i = 0u; i < 8u; ++i) {
        uint32_t qlw = ql32[i], qhw = qh32[i];
        half4 qv = half4(
          half(((qlw >> 4u) & 0x0Fu) + ((((qhw >> 0u) >> sh) & 1u) << 4u)),
          half(((qlw >> 12u) & 0x0Fu) + ((((qhw >> 8u) >> sh) & 1u) << 4u)),
          half(((qlw >> 20u) & 0x0Fu) + ((((qhw >> 16u) >> sh) & 1u) << 4u)),
          half(((qlw >> 28u) & 0x0Fu) + ((((qhw >> 24u) >> sh) & 1u) << 4u)));
        dst4[i] = fma(dl, qv, negMl);
      }
    }
  } else if (kFmt == 6u) { // Q6_K: 1 フル quad (32 要素 = 2×16 要素)
    uint b = kStart >> 8u;
    uint kIn = kStart & 255u;
    uint halfIdx = kIn >> 7u;
    uint quad = (kIn >> 5u) & 3u;
    device const uint8_t* blk = wRow + b * 210u;
    float d = float(*reinterpret_cast<device const half*>(blk + 208u));
    device const uint8_t* ql = blk + halfIdx * 64u + ((quad & 1u) != 0u ? 32u : 0u);
    device const uint8_t* qh = blk + 128u + halfIdx * 32u;
    device const int8_t* scPtr = reinterpret_cast<device const int8_t*>(blk + 192u + halfIdx * 8u);
    half4 dsc0 = half4(half(d * float(scPtr[quad * 2u])));
    half4 dsc1 = half4(half(d * float(scPtr[quad * 2u + 1u])));
    uint qhShift = quad * 2u;
    if (quad < 2u) {
      for (uint i = 0u; i < 8u; ++i) {
        uint32_t qlw = read_u32_le(ql + i * 4u);
        uint32_t qhw = read_u32_le(qh + i * 4u);
        half4 qv = half4(
          half(int(((qlw >> 0u) & 0x0Fu) | (((qhw >> (0u + qhShift)) & 3u) << 4u)) - 32),
          half(int(((qlw >> 8u) & 0x0Fu) | (((qhw >> (8u + qhShift)) & 3u) << 4u)) - 32),
          half(int(((qlw >> 16u) & 0x0Fu) | (((qhw >> (16u + qhShift)) & 3u) << 4u)) - 32),
          half(int(((qlw >> 24u) & 0x0Fu) | (((qhw >> (24u + qhShift)) & 3u) << 4u)) - 32));
        dst4[i] = ((i < 4u) ? dsc0 : dsc1) * qv;
      }
    } else {
      for (uint i = 0u; i < 8u; ++i) {
        uint32_t qlw = read_u32_le(ql + i * 4u);
        uint32_t qhw = read_u32_le(qh + i * 4u);
        half4 qv = half4(
          half(int(((qlw >> 4u) & 0x0Fu) | (((qhw >> (0u + qhShift)) & 3u) << 4u)) - 32),
          half(int(((qlw >> 12u) & 0x0Fu) | (((qhw >> (8u + qhShift)) & 3u) << 4u)) - 32),
          half(int(((qlw >> 20u) & 0x0Fu) | (((qhw >> (16u + qhShift)) & 3u) << 4u)) - 32),
          half(int(((qlw >> 28u) & 0x0Fu) | (((qhw >> (24u + qhShift)) & 3u) << 4u)) - 32));
        dst4[i] = ((i < 4u) ? dsc0 : dsc1) * qv;
      }
    }
  } else if (kFmt == 10u) { // IQ4_XS: 1 フルサブブロック (32 要素, q32 1 回読出 + sIQ4 SRAM)
    uint b = kStart >> 8u;
    uint ib = (kStart & 255u) >> 5u;
    device const uint8_t* blk = wRow + b * 136u;
    float d = float(*reinterpret_cast<device const half*>(blk));
    uint scalesH = read_u16_le(blk + 2u);
    uint lowNib = (blk[4u + (ib >> 1u)] >> (4u * (ib & 1u))) & 0x0Fu;
    uint highBits = ((scalesH >> (2u * ib)) & 0x03u) << 4u;
    half4 dl = half4(half(d * float(int(lowNib | highBits) - 32)));
    device const uint32_t* q32 = reinterpret_cast<device const uint32_t*>(blk + 8u + ib * 16u);
    for (uint i = 0u; i < 4u; ++i) {
      uint32_t qw = q32[i];
      dst4[i] = dl * half4(
        sIQ4[(qw >> 0u) & 0x0Fu], sIQ4[(qw >> 8u) & 0x0Fu],
        sIQ4[(qw >> 16u) & 0x0Fu], sIQ4[(qw >> 24u) & 0x0Fu]);
      dst4[4u + i] = dl * half4(
        sIQ4[(qw >> 4u) & 0x0Fu], sIQ4[(qw >> 12u) & 0x0Fu],
        sIQ4[(qw >> 20u) & 0x0Fu], sIQ4[(qw >> 28u) & 0x0Fu]);
    }
  } else if (kFmt == 9u) { // IQ4_NL: 1 フルブロック (32 要素 + sIQ4 SRAM)
    uint b = kStart >> 5u;
    device const uint8_t* blk = wRow + b * 18u;
    half4 dv = half4(*reinterpret_cast<device const half*>(blk));
    device const uint8_t* q = blk + 2u;
    for (uint i = 0u; i < 4u; ++i) {
      uint32_t qw = read_u32_le(q + i * 4u);
      dst4[i] = dv * half4(
        sIQ4[(qw >> 0u) & 0x0Fu], sIQ4[(qw >> 8u) & 0x0Fu],
        sIQ4[(qw >> 16u) & 0x0Fu], sIQ4[(qw >> 24u) & 0x0Fu]);
      dst4[4u + i] = dv * half4(
        sIQ4[(qw >> 4u) & 0x0Fu], sIQ4[(qw >> 12u) & 0x0Fu],
        sIQ4[(qw >> 20u) & 0x0Fu], sIQ4[(qw >> 28u) & 0x0Fu]);
    }
  } else if (kFmt == 14u) { // IQ3_XXS: 1 フル ib32 (32 要素, d/aux32 1 回読出)
    uint b = kStart >> 8u;
    uint ib32 = (kStart & 255u) >> 5u;
    device const uint8_t* blk = wRow + b * 98u;
    float d = float(*reinterpret_cast<device const half*>(blk));
    uint32_t aux32 = read_u32_le(blk + 66u + ib32 * 4u);
    half hScale = half(d * (0.5f + float(aux32 >> 28u)) * 0.5f);
    for (uint l = 0u; l < 4u; ++l) {
      uint q16 = read_u16_le(blk + 2u + ib32 * 8u + (l << 1u));
      uint gLo = iqGrid[gridBase + (q16 & 0xFFu)];
      uint gHi = iqGrid[gridBase + (q16 >> 8u)];
      uint signs = iq_expand_ksign7(aux32 >> (7u * l));
      iq_unpack4_half_m4(gLo, signs & 0x0Fu, hScale, dst + l * 8u);
      iq_unpack4_half_m4(gHi, signs >> 4u, hScale, dst + l * 8u + 4u);
    }
  } else if (kFmt == 15u) { // IQ3_S: 1 フル ib32 (32 要素, d/scByte/qh 1 回読出)
    uint b = kStart >> 8u;
    uint ib32 = (kStart & 255u) >> 5u;
    device const uint8_t* blk = wRow + b * 110u;
    float d = float(*reinterpret_cast<device const half*>(blk));
    uint8_t scByte = blk[106u + (ib32 >> 1u)];
    uint scNib = ((ib32 & 1u) != 0u) ? (scByte >> 4u) : (scByte & 0x0Fu);
    half hScale = half(d * float(1u + 2u * scNib));
    uint8_t qh = blk[66u + ib32];
    for (uint l = 0u; l < 4u; ++l) {
      uint q16 = read_u16_le(blk + 2u + ib32 * 8u + (l << 1u));
      uint gIdx0 = (q16 & 0xFFu) | ((uint(qh) << (8u - 2u * l)) & 256u);
      uint gIdx1 = (q16 >> 8u) | ((uint(qh) << (7u - 2u * l)) & 256u);
      uint gLo = iqGrid[gridBase + gIdx0];
      uint gHi = iqGrid[gridBase + gIdx1];
      uint signs = blk[74u + ib32 * 4u + l];
      iq_unpack4_half_m4(gLo, signs & 0x0Fu, hScale, dst + l * 8u);
      iq_unpack4_half_m4(gHi, signs >> 4u, hScale, dst + l * 8u + 4u);
    }
  } else if (kFmt == 13u) { // IQ2_S: 1 フル ib32 (32 要素, d/scByte/qh 1 回読出)
    uint b = kStart >> 8u;
    uint ib32 = (kStart & 255u) >> 5u;
    device const uint8_t* blk = wRow + b * 82u;
    float d = float(*reinterpret_cast<device const half*>(blk));
    uint8_t scByte = blk[74u + ib32];
    half hScale0 = half(d * (0.5f + float(scByte & 0x0Fu)) * 0.25f);
    half hScale1 = half(d * (0.5f + float(scByte >> 4u)) * 0.25f);
    uint8_t qh = blk[66u + ib32];
    for (uint l = 0u; l < 4u; ++l) {
      half hScale = (l < 2u) ? hScale0 : hScale1;
      uint qLo = blk[2u + ib32 * 4u + l];
      uint gIdx = qLo | ((uint(qh) << (8u - 2u * l)) & 0x300u);
      uint gLo = iqGrid[gridBase + (gIdx << 1u)];
      uint gHi = iqGrid[gridBase + (gIdx << 1u) + 1u];
      uint signs = blk[34u + ib32 * 4u + l];
      iq_unpack4_half_m4(gLo, signs & 0x0Fu, hScale, dst + l * 8u);
      iq_unpack4_half_m4(gHi, signs >> 4u, hScale, dst + l * 8u + 4u);
    }
  } else if (kFmt == 0u) { // F32
    device const float* wf = reinterpret_cast<device const float*>(wRow) + kStart;
    for (uint i = 0u; i < 8u; ++i) {
      dst4[i] = half4(float4(*reinterpret_cast<device const packed_float4*>(wf + i * 4u)));
    }
  } else if (kFmt == 1u) { // F16
    device const half4* wh = reinterpret_cast<device const half4*>(reinterpret_cast<device const half*>(wRow) + kStart);
    for (uint i = 0u; i < 8u; ++i) dst4[i] = wh[i];
  } else if (kFmt == 2u) { // BF16
    device const uint16_t* wb = reinterpret_cast<device const uint16_t*>(wRow) + kStart;
    for (uint i = 0u; i < 8u; ++i) {
      dst4[i] = half4(
        half(as_type<float>(uint32_t(wb[i * 4u + 0u]) << 16u)),
        half(as_type<float>(uint32_t(wb[i * 4u + 1u]) << 16u)),
        half(as_type<float>(uint32_t(wb[i * 4u + 2u]) << 16u)),
        half(as_type<float>(uint32_t(wb[i * 4u + 3u]) << 16u)));
    }
  }
}

// BK=32 向け 16 連続要素デクォンタイズ（MoE bsPair 2-barrier / HC-Up 12 KiB 高占有率経路 + sIQ4 SRAM）
template <uint kFmt, typename GridPtr>
inline void dequant16_to_half_m4_t(
    device const uint8_t* wRow,
    uint k0,
    uint halfSide,
    GridPtr iqGrid,
    uint gridBase,
    threadgroup const half* sIQ4,
    threadgroup half* dst) {
  uint kStart = k0 + halfSide * 16u;
  threadgroup half4* dst4 = reinterpret_cast<threadgroup half4*>(dst);
  if (kFmt == 3u) { // Q8_0
    uint b = k0 >> 5u;
    device const uint8_t* blk = wRow + b * 34u;
    half4 dv = half4(*reinterpret_cast<device const half*>(blk));
    device const uint8_t* qs = blk + 2u + halfSide * 16u;
    dst4[0] = dv * half4(char4(*reinterpret_cast<device const packed_char4*>(qs + 0u)));
    dst4[1] = dv * half4(char4(*reinterpret_cast<device const packed_char4*>(qs + 4u)));
    dst4[2] = dv * half4(char4(*reinterpret_cast<device const packed_char4*>(qs + 8u)));
    dst4[3] = dv * half4(char4(*reinterpret_cast<device const packed_char4*>(qs + 12u)));
  } else if (kFmt == 4u) { // Q4_K
    uint b = k0 >> 8u;
    uint kIn = k0 & 255u;
    uint sp = kIn >> 6u;
    uint isHi = (kIn >> 5u) & 1u;
    device const uint8_t* blk = wRow + b * 144u;
    uint sc, m;
    get_scale_min_k4(sp * 2u + isHi, blk + 4u, sc, m);
    half4 dl = half4(half(float(*reinterpret_cast<device const half*>(blk)) * float(sc)));
    half4 negMl = half4(-half(float(*reinterpret_cast<device const half*>(blk + 2u)) * float(m)));
    device const uint32_t* q32 = reinterpret_cast<device const uint32_t*>(blk + 16u + sp * 32u + halfSide * 16u);
    if (isHi == 0u) {
      for (uint i = 0u; i < 4u; ++i) {
        uint32_t qw = q32[i];
        half4 qv = half4(half(qw & 0x0Fu), half((qw >> 8u) & 0x0Fu), half((qw >> 16u) & 0x0Fu), half((qw >> 24u) & 0x0Fu));
        dst4[i] = fma(dl, qv, negMl);
      }
    } else {
      for (uint i = 0u; i < 4u; ++i) {
        uint32_t qw = q32[i];
        half4 qv = half4(half((qw >> 4u) & 0x0Fu), half((qw >> 12u) & 0x0Fu), half((qw >> 20u) & 0x0Fu), half((qw >> 28u) & 0x0Fu));
        dst4[i] = fma(dl, qv, negMl);
      }
    }
  } else if (kFmt == 5u) { // Q5_K
    uint b = k0 >> 8u;
    uint kIn = k0 & 255u;
    uint sp = kIn >> 6u;
    uint isHi = (kIn >> 5u) & 1u;
    device const uint8_t* blk = wRow + b * 176u;
    uint sc, m;
    get_scale_min_k4(sp * 2u + isHi, blk + 4u, sc, m);
    half4 dl = half4(half(float(*reinterpret_cast<device const half*>(blk)) * float(sc)));
    half4 negMl = half4(-half(float(*reinterpret_cast<device const half*>(blk + 2u)) * float(m)));
    device const uint32_t* qh32 = reinterpret_cast<device const uint32_t*>(blk + 16u + halfSide * 16u);
    device const uint32_t* ql32 = reinterpret_cast<device const uint32_t*>(blk + 48u + sp * 32u + halfSide * 16u);
    uint sh = sp * 2u + isHi;
    if (isHi == 0u) {
      for (uint i = 0u; i < 4u; ++i) {
        uint32_t qlw = ql32[i], qhw = qh32[i];
        half4 qv = half4(
          half(((qlw >> 0u) & 0x0Fu) + ((((qhw >> 0u) >> sh) & 1u) << 4u)),
          half(((qlw >> 8u) & 0x0Fu) + ((((qhw >> 8u) >> sh) & 1u) << 4u)),
          half(((qlw >> 16u) & 0x0Fu) + ((((qhw >> 16u) >> sh) & 1u) << 4u)),
          half(((qlw >> 24u) & 0x0Fu) + ((((qhw >> 24u) >> sh) & 1u) << 4u)));
        dst4[i] = fma(dl, qv, negMl);
      }
    } else {
      for (uint i = 0u; i < 4u; ++i) {
        uint32_t qlw = ql32[i], qhw = qh32[i];
        half4 qv = half4(
          half(((qlw >> 4u) & 0x0Fu) + ((((qhw >> 0u) >> sh) & 1u) << 4u)),
          half(((qlw >> 12u) & 0x0Fu) + ((((qhw >> 8u) >> sh) & 1u) << 4u)),
          half(((qlw >> 20u) & 0x0Fu) + ((((qhw >> 16u) >> sh) & 1u) << 4u)),
          half(((qlw >> 28u) & 0x0Fu) + ((((qhw >> 24u) >> sh) & 1u) << 4u)));
        dst4[i] = fma(dl, qv, negMl);
      }
    }
  } else if (kFmt == 6u) { // Q6_K
    uint b = k0 >> 8u;
    uint kIn = k0 & 255u;
    uint halfIdx = kIn >> 7u;
    uint quad = (kIn >> 5u) & 3u;
    device const uint8_t* blk = wRow + b * 210u;
    float d = float(*reinterpret_cast<device const half*>(blk + 208u));
    device const uint8_t* ql = blk + halfIdx * 64u + ((quad & 1u) != 0u ? 32u : 0u) + halfSide * 16u;
    device const uint8_t* qh = blk + 128u + halfIdx * 32u + halfSide * 16u;
    int8_t scv = reinterpret_cast<device const int8_t*>(blk + 192u + halfIdx * 8u)[halfSide + quad * 2u];
    half4 dsc = half4(half(d * float(scv)));
    uint qhShift = quad * 2u;
    if (quad < 2u) {
      for (uint i = 0u; i < 4u; ++i) {
        uint32_t qlw = read_u32_le(ql + i * 4u);
        uint32_t qhw = read_u32_le(qh + i * 4u);
        half4 qv = half4(
          half(int(((qlw >> 0u) & 0x0Fu) | (((qhw >> (0u + qhShift)) & 3u) << 4u)) - 32),
          half(int(((qlw >> 8u) & 0x0Fu) | (((qhw >> (8u + qhShift)) & 3u) << 4u)) - 32),
          half(int(((qlw >> 16u) & 0x0Fu) | (((qhw >> (16u + qhShift)) & 3u) << 4u)) - 32),
          half(int(((qlw >> 24u) & 0x0Fu) | (((qhw >> (24u + qhShift)) & 3u) << 4u)) - 32));
        dst4[i] = dsc * qv;
      }
    } else {
      for (uint i = 0u; i < 4u; ++i) {
        uint32_t qlw = read_u32_le(ql + i * 4u);
        uint32_t qhw = read_u32_le(qh + i * 4u);
        half4 qv = half4(
          half(int(((qlw >> 4u) & 0x0Fu) | (((qhw >> (0u + qhShift)) & 3u) << 4u)) - 32),
          half(int(((qlw >> 12u) & 0x0Fu) | (((qhw >> (8u + qhShift)) & 3u) << 4u)) - 32),
          half(int(((qlw >> 20u) & 0x0Fu) | (((qhw >> (16u + qhShift)) & 3u) << 4u)) - 32),
          half(int(((qlw >> 28u) & 0x0Fu) | (((qhw >> (24u + qhShift)) & 3u) << 4u)) - 32));
        dst4[i] = dsc * qv;
      }
    }
  } else if (kFmt == 10u) { // IQ4_XS + sIQ4 SRAM
    uint b = k0 >> 8u;
    uint ib = (k0 & 255u) >> 5u;
    device const uint8_t* blk = wRow + b * 136u;
    float d = float(*reinterpret_cast<device const half*>(blk));
    uint scalesH = read_u16_le(blk + 2u);
    uint lowNib = (blk[4u + (ib >> 1u)] >> (4u * (ib & 1u))) & 0x0Fu;
    uint highBits = ((scalesH >> (2u * ib)) & 0x03u) << 4u;
    half4 dl = half4(half(d * float(int(lowNib | highBits) - 32)));
    device const uint32_t* q32 = reinterpret_cast<device const uint32_t*>(blk + 8u + ib * 16u);
    if (halfSide == 0u) {
      for (uint i = 0u; i < 4u; ++i) {
        uint32_t qw = q32[i];
        dst4[i] = dl * half4(
          sIQ4[(qw >> 0u) & 0x0Fu], sIQ4[(qw >> 8u) & 0x0Fu],
          sIQ4[(qw >> 16u) & 0x0Fu], sIQ4[(qw >> 24u) & 0x0Fu]);
      }
    } else {
      for (uint i = 0u; i < 4u; ++i) {
        uint32_t qw = q32[i];
        dst4[i] = dl * half4(
          sIQ4[(qw >> 4u) & 0x0Fu], sIQ4[(qw >> 12u) & 0x0Fu],
          sIQ4[(qw >> 20u) & 0x0Fu], sIQ4[(qw >> 28u) & 0x0Fu]);
      }
    }
  } else if (kFmt == 9u) { // IQ4_NL + sIQ4 SRAM
    uint b = k0 >> 5u;
    device const uint8_t* blk = wRow + b * 18u;
    half4 dv = half4(*reinterpret_cast<device const half*>(blk));
    device const uint8_t* q = blk + 2u;
    if (halfSide == 0u) {
      for (uint i = 0u; i < 4u; ++i) {
        uint32_t qw = read_u32_le(q + i * 4u);
        dst4[i] = dv * half4(
          sIQ4[(qw >> 0u) & 0x0Fu], sIQ4[(qw >> 8u) & 0x0Fu],
          sIQ4[(qw >> 16u) & 0x0Fu], sIQ4[(qw >> 24u) & 0x0Fu]);
      }
    } else {
      for (uint i = 0u; i < 4u; ++i) {
        uint32_t qw = read_u32_le(q + i * 4u);
        dst4[i] = dv * half4(
          sIQ4[(qw >> 4u) & 0x0Fu], sIQ4[(qw >> 12u) & 0x0Fu],
          sIQ4[(qw >> 20u) & 0x0Fu], sIQ4[(qw >> 28u) & 0x0Fu]);
      }
    }
  } else if (kFmt == 14u) { // IQ3_XXS
    uint b = k0 >> 8u;
    uint ib32 = (k0 & 255u) >> 5u;
    device const uint8_t* blk = wRow + b * 98u;
    float d = float(*reinterpret_cast<device const half*>(blk));
    uint32_t aux32 = read_u32_le(blk + 66u + ib32 * 4u);
    half hScale = half(d * (0.5f + float(aux32 >> 28u)) * 0.5f);
    uint l0 = halfSide * 2u;
    for (uint ll = 0u; ll < 2u; ++ll) {
      uint l = l0 + ll;
      uint q16 = read_u16_le(blk + 2u + ib32 * 8u + (l << 1u));
      uint gLo = iqGrid[gridBase + (q16 & 0xFFu)];
      uint gHi = iqGrid[gridBase + (q16 >> 8u)];
      uint signs = iq_expand_ksign7(aux32 >> (7u * l));
      iq_unpack4_half_m4(gLo, signs & 0x0Fu, hScale, dst + ll * 8u);
      iq_unpack4_half_m4(gHi, signs >> 4u, hScale, dst + ll * 8u + 4u);
    }
  } else if (kFmt == 15u) { // IQ3_S
    uint b = k0 >> 8u;
    uint ib32 = (k0 & 255u) >> 5u;
    device const uint8_t* blk = wRow + b * 110u;
    float d = float(*reinterpret_cast<device const half*>(blk));
    uint8_t scByte = blk[106u + (ib32 >> 1u)];
    uint scNib = ((ib32 & 1u) != 0u) ? (scByte >> 4u) : (scByte & 0x0Fu);
    half hScale = half(d * float(1u + 2u * scNib));
    uint8_t qh = blk[66u + ib32];
    uint l0 = halfSide * 2u;
    for (uint ll = 0u; ll < 2u; ++ll) {
      uint l = l0 + ll;
      uint q16 = read_u16_le(blk + 2u + ib32 * 8u + (l << 1u));
      uint gIdx0 = (q16 & 0xFFu) | ((uint(qh) << (8u - 2u * l)) & 256u);
      uint gIdx1 = (q16 >> 8u) | ((uint(qh) << (7u - 2u * l)) & 256u);
      uint gLo = iqGrid[gridBase + gIdx0];
      uint gHi = iqGrid[gridBase + gIdx1];
      uint signs = blk[74u + ib32 * 4u + l];
      iq_unpack4_half_m4(gLo, signs & 0x0Fu, hScale, dst + ll * 8u);
      iq_unpack4_half_m4(gHi, signs >> 4u, hScale, dst + ll * 8u + 4u);
    }
  } else if (kFmt == 13u) { // IQ2_S
    uint b = k0 >> 8u;
    uint ib32 = (k0 & 255u) >> 5u;
    device const uint8_t* blk = wRow + b * 82u;
    float d = float(*reinterpret_cast<device const half*>(blk));
    uint8_t scByte = blk[74u + ib32];
    half hScale = half(d * (0.5f + float(halfSide != 0u ? (scByte >> 4u) : (scByte & 0x0Fu))) * 0.25f);
    uint8_t qh = blk[66u + ib32];
    uint l0 = halfSide * 2u;
    for (uint ll = 0u; ll < 2u; ++ll) {
      uint l = l0 + ll;
      uint qLo = blk[2u + ib32 * 4u + l];
      uint gIdx = qLo | ((uint(qh) << (8u - 2u * l)) & 0x300u);
      uint gLo = iqGrid[gridBase + (gIdx << 1u)];
      uint gHi = iqGrid[gridBase + (gIdx << 1u) + 1u];
      uint signs = blk[34u + ib32 * 4u + l];
      iq_unpack4_half_m4(gLo, signs & 0x0Fu, hScale, dst + ll * 8u);
      iq_unpack4_half_m4(gHi, signs >> 4u, hScale, dst + ll * 8u + 4u);
    }
  } else if (kFmt == 0u) { // F32
    device const float* wf = reinterpret_cast<device const float*>(wRow) + kStart;
    dst4[0] = half4(float4(*reinterpret_cast<device const packed_float4*>(wf + 0u)));
    dst4[1] = half4(float4(*reinterpret_cast<device const packed_float4*>(wf + 4u)));
    dst4[2] = half4(float4(*reinterpret_cast<device const packed_float4*>(wf + 8u)));
    dst4[3] = half4(float4(*reinterpret_cast<device const packed_float4*>(wf + 12u)));
  } else if (kFmt == 1u) { // F16
    device const half4* wh = reinterpret_cast<device const half4*>(reinterpret_cast<device const half*>(wRow) + kStart);
    dst4[0] = wh[0]; dst4[1] = wh[1]; dst4[2] = wh[2]; dst4[3] = wh[3];
  } else if (kFmt == 2u) { // BF16
    device const uint16_t* wb = reinterpret_cast<device const uint16_t*>(wRow) + kStart;
    for (uint i = 0u; i < 4u; ++i) {
      dst4[i] = half4(
        half(as_type<float>(uint32_t(wb[i * 4u + 0u]) << 16u)),
        half(as_type<float>(uint32_t(wb[i * 4u + 1u]) << 16u)),
        half(as_type<float>(uint32_t(wb[i * 4u + 2u]) << 16u)),
        half(as_type<float>(uint32_t(wb[i * 4u + 3u]) << 16u)));
    }
  }
}

struct GemmM4Params {
  uint rows;
  uint outFeatures;
  uint inFeatures;
  uint rowByteSize;
  uint formatCode;
  uint xOffset;
  uint wByteOffset;
  uint yOffset;
};

// Metal 4 Dense Prefill GEMM (devHalfA, BK=64): 共有メモリ Bs 8 KiB のみでバリア半減・高占有率を達成。
template <uint kFmt, uint kBM>
kernel void gemm_m4_devA_t(
    device const half* xHalf [[buffer(0)]],
    device const uint8_t* wBytes [[buffer(1)]],
    device float* yData [[buffer(2)]],
    device const uint32_t* iqGrid [[buffer(3)]],
    constant GemmM4Params& pc [[buffer(4)]],
    uint2 tgId [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
  uint c0 = tgId.x * 64u;
  uint r0 = tgId.y * kBM;
  if (c0 >= pc.outFeatures || r0 >= pc.rows) return;

  constexpr uint kGridSize = (kFmt == 14u) ? 256u : ((kFmt == 15u) ? 512u : 1u);
  threadgroup uint32_t sGrid[kGridSize];
  if (kFmt == 14u) {
    sGrid[tid] = iqGrid[3584u + tid];
    sGrid[tid + 128u] = iqGrid[3584u + tid + 128u];
  } else if (kFmt == 15u) {
    for (uint i = tid; i < 512u; i += 128u) sGrid[i] = iqGrid[3840u + i];
  }

  constexpr uint kIQ4Size = (kFmt == 9u || kFmt == 10u) ? 16u : 1u;
  threadgroup half sIQ4[kIQ4Size];
  if ((kFmt == 9u || kFmt == 10u) && tid < 16u) {
    sIQ4[tid] = half(kIQ4NLValues[tid]);
  }

  threadgroup half Bs[64u * 64u];

  constexpr auto desc = matmul2d_descriptor(
    int(kBM), 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroups<4>> op;

  auto tAFull = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
    const_cast<device half*>(xHalf), dextents<int32_t, 2>(int(pc.inFeatures), int(pc.rows)));
  auto tB = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(Bs, dextents<int32_t, 2>(64, 64));
  auto cT = op.template get_destination_cooperative_tensor<decltype(tAFull.slice(0, 0)), decltype(tB), float>();
  for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
    if (cT.is_valid_element(i)) cT[i] = 0.0f;
  }

  uint bRowLocal = tid >> 1u;
  uint bSide32 = tid & 1u;
  bool bRowValid = (c0 + bRowLocal) < pc.outFeatures;
  device const uint8_t* wRowPtr = wBytes + size_t(pc.wByteOffset)
    + size_t(min(c0 + bRowLocal, pc.outFeatures - 1u)) * size_t(pc.rowByteSize);

  if (kFmt == 14u || kFmt == 15u || kFmt == 9u || kFmt == 10u) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  for (uint k0 = 0u; k0 < pc.inFeatures; k0 += 64u) {
    threadgroup half* bDst = Bs + bRowLocal * 64u + bSide32 * 32u;
    if (bRowValid) {
      if (kFmt == 14u || kFmt == 15u) {
        dequant32_to_half_m4_t<kFmt>(wRowPtr, k0, bSide32, sGrid, 0u, sIQ4, bDst);
      } else if (kFmt == 13u) {
        dequant32_to_half_m4_t<13u>(wRowPtr, k0, bSide32, iqGrid, 1536u, sIQ4, bDst);
      } else {
        dequant32_to_half_m4_t<kFmt>(wRowPtr, k0, bSide32, iqGrid, 0u, sIQ4, bDst);
      }
    } else {
      threadgroup half4* bDst4 = reinterpret_cast<threadgroup half4*>(bDst);
      for (uint i = 0u; i < 8u; ++i) bDst4[i] = half4(0.0h);
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    auto sA = tAFull.slice(int(k0), int(r0));
    op.run(sA, tB, cT);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  auto tC = tensor<device float, dextents<int32_t, 2>, tensor_inline>(
    yData + pc.yOffset, dextents<int32_t, 2>(int(pc.outFeatures), int(pc.rows)));
  auto sC = tC.slice(int(c0), int(r0));
  cT.store(sC);
}

#define INSTANTIATE_M4_DENSE(FMT_ID, NAME64, NAME32) \
  template [[host_name(NAME64)]] kernel void gemm_m4_devA_t<FMT_ID, 64u>( \
    device const half*, device const uint8_t*, device float*, device const uint32_t*, \
    constant GemmM4Params&, uint2, uint); \
  template [[host_name(NAME32)]] kernel void gemm_m4_devA_t<FMT_ID, 32u>( \
    device const half*, device const uint8_t*, device float*, device const uint32_t*, \
    constant GemmM4Params&, uint2, uint);

INSTANTIATE_M4_DENSE(0u, "gemm_m4_64_f32", "gemm_m4_32_f32")
INSTANTIATE_M4_DENSE(1u, "gemm_m4_64_f16", "gemm_m4_32_f16")
INSTANTIATE_M4_DENSE(2u, "gemm_m4_64_bf16", "gemm_m4_32_bf16")
INSTANTIATE_M4_DENSE(3u, "gemm_m4_64_q8_0", "gemm_m4_32_q8_0")
INSTANTIATE_M4_DENSE(4u, "gemm_m4_64_q4_k", "gemm_m4_32_q4_k")
INSTANTIATE_M4_DENSE(5u, "gemm_m4_64_q5_k", "gemm_m4_32_q5_k")
INSTANTIATE_M4_DENSE(6u, "gemm_m4_64_q6_k", "gemm_m4_32_q6_k")
INSTANTIATE_M4_DENSE(9u, "gemm_m4_64_iq4_nl", "gemm_m4_32_iq4_nl")
INSTANTIATE_M4_DENSE(10u, "gemm_m4_64_iq4_xs", "gemm_m4_32_iq4_xs")
INSTANTIATE_M4_DENSE(13u, "gemm_m4_64_iq2_s", "gemm_m4_32_iq2_s")
INSTANTIATE_M4_DENSE(14u, "gemm_m4_64_iq3_xxs", "gemm_m4_32_iq3_xxs")
INSTANTIATE_M4_DENSE(15u, "gemm_m4_64_iq3_s", "gemm_m4_32_iq3_s")

// MARK: - Metal 4 Fused Prefill Hyper-Connections Up + scaledSilu + Sigmoid * Normed + Mean (devHalfA, BM=32, BK=64)
// 1. scaled_silu_to_f16_strided: [seqLen, inFeatures] (stride = downRowStride) を 1 回だけ scaledSilu + FP16 変換。
// 2. hc_up_m4_devA_t: device half A 直接入力（Bs 8 KiB のみ・As 共有メモリ 0）で 4 ストリーム分を
//    レジスタ内 cooperative_tensor 累積し、中間 logits [seqLen, 8192] (640 MB/pp256) を完全排除する。

struct ScaledSiLUToF16Params {
  uint seqLen;
  uint inFeatures;
  uint downRowStride;
  uint downOffset;
  float downScale;
};

kernel void scaled_silu_to_f16_strided(
    device const float* src [[buffer(0)]],
    device half* dst [[buffer(1)]],
    constant ScaledSiLUToF16Params& pc [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]) {
  uint c4 = gid.x * 4u;
  uint r = gid.y;
  if (r >= pc.seqLen || c4 >= pc.inFeatures) return;
  device const float* sPtr = src + pc.downOffset + size_t(r) * size_t(pc.downRowStride) + c4;
  device half* dPtr = dst + size_t(r) * size_t(pc.inFeatures) + c4;
  if (c4 + 3u < pc.inFeatures) {
    float4 v = float4(*reinterpret_cast<device const packed_float4*>(sPtr));
    if (pc.downScale > 0.0f) {
      float4 xs = v * pc.downScale;
      v = xs / (1.0f + exp(-xs));
    }
    *reinterpret_cast<device half4*>(dPtr) = half4(v);
  } else {
    for (uint i = 0u; c4 + i < pc.inFeatures; ++i) {
      float v = sPtr[i];
      if (pc.downScale > 0.0f) {
        float xs = v * pc.downScale;
        v = xs / (1.0f + exp(-xs));
      }
      dPtr[i] = half(v);
    }
  }
}

struct HCUpM4Params {
  uint seqLen;
  uint hcCount;
  uint hiddenSize;
  uint inFeatures;
  uint downRowStride;
  uint upRowByteSize;
  float downScale;
  uint downOffset;
  uint upByteOffset;
  uint normedOffset;
  uint outOffset;
};

// Metal 4 Fused Prefill HC-Up (devHalfA, BM=64 [pp256+] / BM=32 [pp64], BK=64):
// レジスタ内 cooperative_tensor accT へストリーム s=0..hcCount-1 を厳密に累積して 1 回だけ store(sC) する
// （cT.store 後の同一カーネル内 device 再読出を一切行わず数値一貫性を 100% 保証）。
template <uint kFmt, uint kBM>
kernel void hc_up_m4_devA_t(
    device const half* downHalf [[buffer(0)]],
    device const uint8_t* upBytes [[buffer(1)]],
    device const float* normedData [[buffer(2)]],
    device float* outData [[buffer(3)]],
    device const uint32_t* iqGrid [[buffer(4)]],
    constant HCUpM4Params& pc [[buffer(5)]],
    uint2 tgId [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
  uint c0 = tgId.x * 64u;
  uint r0 = tgId.y * kBM;
  if (c0 >= pc.hiddenSize || r0 >= pc.seqLen) return;

  constexpr uint kIQ4Size = (kFmt == 9u || kFmt == 10u) ? 16u : 1u;
  threadgroup half sIQ4[kIQ4Size];
  if ((kFmt == 9u || kFmt == 10u) && tid < 16u) {
    sIQ4[tid] = half(kIQ4NLValues[tid]);
  }

  threadgroup half Bs[64u * 64u];

  constexpr auto desc = matmul2d_descriptor(
    int(kBM), 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroups<4>> op;

  auto tAFull = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
    const_cast<device half*>(downHalf), dextents<int32_t, 2>(int(pc.inFeatures), int(pc.seqLen)));
  auto tB = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(Bs, dextents<int32_t, 2>(64, 64));
  auto cT = op.template get_destination_cooperative_tensor<decltype(tAFull.slice(0, 0)), decltype(tB), float>();
  auto accT = op.template get_destination_cooperative_tensor<decltype(tAFull.slice(0, 0)), decltype(tB), float>();
  for (uint16_t i = 0; i < accT.get_capacity(); ++i) {
    if (accT.is_valid_element(i)) accT[i] = 0.0f;
  }

  uint bRowLocal = tid >> 1u;
  uint bSide32 = tid & 1u;
  bool bRowValid = (c0 + bRowLocal) < pc.hiddenSize;
  uint clampedCol = min(c0 + bRowLocal, pc.hiddenSize - 1u);

  if (kFmt == 9u || kFmt == 10u) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  uint hcStride = pc.hcCount * pc.hiddenSize;
  for (uint s = 0u; s < pc.hcCount; ++s) {
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
      if (cT.is_valid_element(i)) cT[i] = 0.0f;
    }
    device const uint8_t* wRowPtr = upBytes + size_t(pc.upByteOffset)
      + size_t(s * pc.hiddenSize + clampedCol) * size_t(pc.upRowByteSize);

    for (uint k0 = 0u; k0 < pc.inFeatures; k0 += 64u) {
      threadgroup half* bDst = Bs + bRowLocal * 64u + bSide32 * 32u;
      if (bRowValid) {
        dequant32_to_half_m4_t<kFmt>(wRowPtr, k0, bSide32, iqGrid, 0u, sIQ4, bDst);
      } else {
        threadgroup half4* b4 = reinterpret_cast<threadgroup half4*>(bDst);
        for (uint i = 0u; i < 8u; ++i) b4[i] = half4(0.0h);
      }

      threadgroup_barrier(mem_flags::mem_threadgroup);
      auto sA = tAFull.slice(int(k0), int(r0));
      op.run(sA, tB, cT);
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    uint nStreamOff = pc.normedOffset + s * pc.hiddenSize;
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
      if (cT.is_valid_element(i)) {
        auto coord = cT.get_multidimensional_index(i);
        uint gc = c0 + uint(coord[0]);
        uint gr = r0 + uint(coord[1]);
        if (gr < pc.seqLen && gc < pc.hiddenSize) {
          float u = cT[i];
          float nv = normedData[nStreamOff + size_t(gr) * size_t(hcStride) + gc];
          accT[i] += nv / (1.0f + exp(-u));
        }
      }
    }
  }

  float invHC = 1.0f / float(pc.hcCount);
  for (uint16_t i = 0; i < accT.get_capacity(); ++i) {
    if (accT.is_valid_element(i)) accT[i] *= invHC;
  }

  auto tC = tensor<device float, dextents<int32_t, 2>, tensor_inline>(
    outData + pc.outOffset, dextents<int32_t, 2>(int(pc.hiddenSize), int(pc.seqLen)));
  auto sC = tC.slice(int(c0), int(r0));
  accT.store(sC);
}

#define INSTANTIATE_M4_HC_UP(FMT_ID, NAME64, NAME32) \
  template [[host_name(NAME64)]] kernel void hc_up_m4_devA_t<FMT_ID, 64u>( \
    device const half*, device const uint8_t*, device const float*, device float*, \
    device const uint32_t*, constant HCUpM4Params&, uint2, uint); \
  template [[host_name(NAME32)]] kernel void hc_up_m4_devA_t<FMT_ID, 32u>( \
    device const half*, device const uint8_t*, device const float*, device float*, \
    device const uint32_t*, constant HCUpM4Params&, uint2, uint);

INSTANTIATE_M4_HC_UP(0u, "hc_up_m4_64_f32", "hc_up_m4_32_f32")
INSTANTIATE_M4_HC_UP(1u, "hc_up_m4_64_f16", "hc_up_m4_32_f16")
INSTANTIATE_M4_HC_UP(2u, "hc_up_m4_64_bf16", "hc_up_m4_32_bf16")
INSTANTIATE_M4_HC_UP(3u, "hc_up_m4_64_q8_0", "hc_up_m4_32_q8_0")
INSTANTIATE_M4_HC_UP(4u, "hc_up_m4_64_q4_k", "hc_up_m4_32_q4_k")
INSTANTIATE_M4_HC_UP(5u, "hc_up_m4_64_q5_k", "hc_up_m4_32_q5_k")
INSTANTIATE_M4_HC_UP(6u, "hc_up_m4_64_q6_k", "hc_up_m4_32_q6_k")

// MARK: - Metal 4 Grouped MoE Prefill (BM=16 [pp64..384], BM=32 [pp512..2048+], BK=32)

struct MoEExpertTile16M4 {
  uint expertIdx;
  uint count;
  uint tokens[16];
  uint slots[16];
};

struct MoEExpertTile32M4 {
  uint expertIdx;
  uint count;
  uint tokens[32];
  uint slots[32];
};

struct MoETileBuildParamsM4 {
  uint seqLen;
  uint topK;
  uint numExperts;
  uint gateUpGridX;
  uint downGridX;
};

struct DispatchIndirectArgsM4 {
  uint x;
  uint y;
  uint z;
};

kernel void moe_build_expert_tiles32_f32(
    device const uint32_t* topkPacked [[buffer(0)]],
    device MoEExpertTile32M4* tiles [[buffer(1)]],
    device DispatchIndirectArgsM4* indirectGateUp [[buffer(2)]],
    device DispatchIndirectArgsM4* indirectDown [[buffer(3)]],
    constant MoETileBuildParamsM4& pc [[buffer(4)]],
    uint tid [[thread_index_in_threadgroup]]) {
  threadgroup atomic_uint counts[256];
  threadgroup uint tileStarts[256];
  threadgroup atomic_uint writeCursor[256];

  if (tid < 256u) {
    atomic_store_explicit(&counts[tid], 0u, memory_order_relaxed);
    atomic_store_explicit(&writeCursor[tid], 0u, memory_order_relaxed);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  uint totalSlots = pc.seqLen * pc.topK;
  for (uint s = tid; s < totalSlots; s += 256u) {
    uint tok = s / pc.topK;
    uint k = s % pc.topK;
    uint e = topkPacked[tok * (2u * pc.topK) + k];
    if (e < pc.numExperts && e < 256u) {
      atomic_fetch_add_explicit(&counts[e], 1u, memory_order_relaxed);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (tid == 0u) {
    uint runningTiles = 0u;
    uint limitE = min(pc.numExperts, 256u);
    for (uint e = 0u; e < limitE; ++e) {
      uint c = atomic_load_explicit(&counts[e], memory_order_relaxed);
      uint nt = (c + 31u) >> 5u;
      tileStarts[e] = runningTiles;
      for (uint ti = 0u; ti < nt; ++ti) {
        uint tileIdx = runningTiles + ti;
        tiles[tileIdx].expertIdx = e;
        tiles[tileIdx].count = min(32u, c - ti * 32u);
      }
      runningTiles += nt;
    }
    indirectGateUp->x = pc.gateUpGridX;
    indirectGateUp->y = runningTiles;
    indirectGateUp->z = 1u;
    indirectDown->x = pc.downGridX;
    indirectDown->y = runningTiles;
    indirectDown->z = 1u;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (uint s = tid; s < totalSlots; s += 256u) {
    uint tok = s / pc.topK;
    uint k = s % pc.topK;
    uint e = topkPacked[tok * (2u * pc.topK) + k];
    if (e < pc.numExperts && e < 256u) {
      uint pos = atomic_fetch_add_explicit(&writeCursor[e], 1u, memory_order_relaxed);
      uint tileIdx = tileStarts[e] + (pos >> 5u);
      uint localPos = pos & 31u;
      tiles[tileIdx].tokens[localPos] = tok;
      tiles[tileIdx].slots[localPos] = s;
    }
  }
}

struct MoEGroupedGateUpParamsM4 {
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

struct MoEGroupedDownParamsM4 {
  uint outFeatures;
  uint inFeatures;
  uint rowByteSize;
  uint expertStride;
  uint formatCode;
  uint xOffset;
  uint wByteOffset;
  uint yOffset;
};

// Metal 4 Grouped MoE Gate + Up + Fused In-Register SwiGLU + Coalesced Cs Epilogue (BK=32, bsPair 2-barrier):
// Apple M5 実測で BK=32 + bsPair (2 バリア/K-step) + sIQ4/sGrid SRAM が占有率・帯域効率の最適点。
template <uint kFmt, uint kBM, typename TileType>
kernel void moe_gu_m4_t(
    device const float* xData [[buffer(0)]],
    device const uint8_t* gateBytes [[buffer(1)]],
    device const uint8_t* upBytes [[buffer(2)]],
    device const TileType* tiles [[buffer(3)]],
    device float* yData [[buffer(4)]],
    device const uint32_t* iqGrid [[buffer(5)]],
    constant MoEGroupedGateUpParamsM4& pc [[buffer(6)]],
    uint2 tgId [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
  uint c0 = tgId.x * 64u;
  uint tileIdx = tgId.y;
  if (c0 >= pc.outFeatures) return;

  device const TileType& tile = tiles[tileIdx];
  uint mCount = tile.count;
  uint expertIdx = tile.expertIdx;
  if (mCount == 0u) return;

  constexpr uint kGridSize = (kFmt == 14u) ? 256u : ((kFmt == 15u) ? 512u : ((kFmt == 13u) ? 2048u : 1u));
  threadgroup uint32_t sGrid[kGridSize];
  if (kFmt == 14u) {
    sGrid[tid] = iqGrid[3584u + tid];
    sGrid[tid + 128u] = iqGrid[3584u + tid + 128u];
  } else if (kFmt == 15u) {
    for (uint i = tid; i < 512u; i += 128u) sGrid[i] = iqGrid[3840u + i];
  } else if (kFmt == 13u) {
    for (uint i = tid; i < 2048u; i += 128u) sGrid[i] = iqGrid[1536u + i];
  }

  constexpr uint kIQ4Size = (kFmt == 9u || kFmt == 10u) ? 16u : 1u;
  threadgroup half sIQ4[kIQ4Size];
  if ((kFmt == 9u || kFmt == 10u) && tid < 16u) {
    sIQ4[tid] = half(kIQ4NLValues[tid]);
  }

  threadgroup half As[kBM * 32u];
  threadgroup half bsPair[128u * 32u];
  threadgroup half* BsG = bsPair;
  threadgroup half* BsU = bsPair + 64u * 32u;
  threadgroup uint sTok[kBM];
  threadgroup uint sSlot[kBM];

  if (tid < kBM) {
    sTok[tid] = (tid < mCount) ? tile.tokens[tid] : 0u;
    sSlot[tid] = (tid < mCount) ? tile.slots[tid] : 0u;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  constexpr auto desc = matmul2d_descriptor(
    int(kBM), 64, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroups<4>> op;

  auto tA = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(As, dextents<int32_t, 2>(32, int(kBM)));
  auto tBg = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(BsG, dextents<int32_t, 2>(32, 64));
  auto tBu = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(BsU, dextents<int32_t, 2>(32, 64));
  auto cG = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tBg), float>();
  auto cU = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tBu), float>();
  for (uint16_t i = 0; i < cG.get_capacity(); ++i) {
    if (cG.is_valid_element(i)) cG[i] = 0.0f;
    if (cU.is_valid_element(i)) cU[i] = 0.0f;
  }

  uint aRowLocal = (kBM == 32u) ? (tid >> 2u) : (tid >> 3u);
  uint aColBase = (kBM == 32u) ? ((tid & 3u) << 3u) : ((tid & 7u) << 2u);
  bool aRowValid = aRowLocal < mCount;
  device const float* xRowPtr = xData + pc.xOffset + size_t(sTok[aRowLocal]) * size_t(pc.inFeatures);

  uint bRowLocal = tid >> 1u;
  uint bHalfSide = tid & 1u;
  bool bRowValid = (c0 + bRowLocal) < pc.outFeatures;
  uint clampedCol = min(c0 + bRowLocal, pc.outFeatures - 1u);
  device const uint8_t* gRowPtr = gateBytes + size_t(pc.gateByteOffset)
    + size_t(expertIdx) * size_t(pc.gateExpertStride)
    + size_t(clampedCol) * size_t(pc.gateRowByteSize);
  device const uint8_t* uRowPtr = upBytes + size_t(pc.upByteOffset)
    + size_t(expertIdx) * size_t(pc.upExpertStride)
    + size_t(clampedCol) * size_t(pc.upRowByteSize);

  for (uint k0 = 0u; k0 < pc.inFeatures; k0 += 32u) {
    threadgroup half4* aDst4 = reinterpret_cast<threadgroup half4*>(As + aRowLocal * 32u + aColBase);
    if (aRowValid) {
      device const float* src = xRowPtr + k0 + aColBase;
      aDst4[0] = half4(float4(*reinterpret_cast<device const packed_float4*>(src)));
      if (kBM == 32u) {
        aDst4[1] = half4(float4(*reinterpret_cast<device const packed_float4*>(src + 4u)));
      }
    } else {
      aDst4[0] = half4(0.0h);
      if (kBM == 32u) aDst4[1] = half4(0.0h);
    }

    threadgroup half* bgDst = BsG + bRowLocal * 32u + bHalfSide * 16u;
    threadgroup half* buDst = BsU + bRowLocal * 32u + bHalfSide * 16u;
    if (bRowValid) {
      if (kFmt == 14u || kFmt == 15u || kFmt == 13u) {
        dequant16_to_half_m4_t<kFmt>(gRowPtr, k0, bHalfSide, sGrid, 0u, sIQ4, bgDst);
        dequant16_to_half_m4_t<kFmt>(uRowPtr, k0, bHalfSide, sGrid, 0u, sIQ4, buDst);
      } else {
        dequant16_to_half_m4_t<kFmt>(gRowPtr, k0, bHalfSide, iqGrid, 0u, sIQ4, bgDst);
        dequant16_to_half_m4_t<kFmt>(uRowPtr, k0, bHalfSide, iqGrid, 0u, sIQ4, buDst);
      }
    } else {
      threadgroup half4* bg4 = reinterpret_cast<threadgroup half4*>(bgDst);
      threadgroup half4* bu4 = reinterpret_cast<threadgroup half4*>(buDst);
      for (uint i = 0u; i < 4u; ++i) { bg4[i] = half4(0.0h); bu4[i] = half4(0.0h); }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    op.run(tA, tBg, cG);
    op.run(tA, tBu, cU);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  for (uint16_t i = 0; i < cG.get_capacity(); ++i) {
    if (cG.is_valid_element(i)) {
      float g = cG[i];
      cG[i] = (g / (1.0f + exp(-g))) * cU[i];
    }
  }

  threadgroup float* Cs = reinterpret_cast<threadgroup float*>(bsPair);
  auto tCs = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(Cs, dextents<int32_t, 2>(64, int(kBM)));
  cG.store(tCs);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (uint idx = tid; idx < mCount * 64u; idx += 128u) {
    uint lr = idx >> 6u;
    uint lc = idx & 63u;
    uint gc = c0 + lc;
    if (gc < pc.outFeatures) {
      yData[pc.yOffset + size_t(sSlot[lr]) * size_t(pc.outFeatures) + gc] = Cs[idx];
    }
  }
}

template <uint kFmt, uint kBM, typename TileType>
kernel void moe_dn_m4_t(
    device const float* xData [[buffer(0)]],
    device const uint8_t* wBytes [[buffer(1)]],
    device const TileType* tiles [[buffer(2)]],
    device float* yData [[buffer(3)]],
    device const uint32_t* iqGrid [[buffer(4)]],
    constant MoEGroupedDownParamsM4& pc [[buffer(5)]],
    uint2 tgId [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
  uint c0 = tgId.x * 64u;
  uint tileIdx = tgId.y;
  if (c0 >= pc.outFeatures) return;

  device const TileType& tile = tiles[tileIdx];
  uint mCount = tile.count;
  uint expertIdx = tile.expertIdx;
  if (mCount == 0u) return;

  constexpr uint kGridSize = (kFmt == 14u) ? 256u : ((kFmt == 15u) ? 512u : ((kFmt == 13u) ? 2048u : 1u));
  threadgroup uint32_t sGrid[kGridSize];
  if (kFmt == 14u) {
    sGrid[tid] = iqGrid[3584u + tid];
    sGrid[tid + 128u] = iqGrid[3584u + tid + 128u];
  } else if (kFmt == 15u) {
    for (uint i = tid; i < 512u; i += 128u) sGrid[i] = iqGrid[3840u + i];
  } else if (kFmt == 13u) {
    for (uint i = tid; i < 2048u; i += 128u) sGrid[i] = iqGrid[1536u + i];
  }

  constexpr uint kIQ4Size = (kFmt == 9u || kFmt == 10u) ? 16u : 1u;
  threadgroup half sIQ4[kIQ4Size];
  if ((kFmt == 9u || kFmt == 10u) && tid < 16u) {
    sIQ4[tid] = half(kIQ4NLValues[tid]);
  }

  threadgroup half As[kBM * 32u];
  constexpr uint kBsHalfCount = (kBM == 32u) ? (128u * 32u) : (64u * 32u);
  threadgroup half Bs[kBsHalfCount];
  threadgroup uint sSlot[kBM];

  if (tid < kBM) {
    sSlot[tid] = (tid < mCount) ? tile.slots[tid] : 0u;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  constexpr auto desc = matmul2d_descriptor(
    int(kBM), 64, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroups<4>> op;

  auto tA = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(As, dextents<int32_t, 2>(32, int(kBM)));
  auto tB = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(Bs, dextents<int32_t, 2>(32, 64));
  auto cT = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
  for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
    if (cT.is_valid_element(i)) cT[i] = 0.0f;
  }

  uint aRowLocal = (kBM == 32u) ? (tid >> 2u) : (tid >> 3u);
  uint aColBase = (kBM == 32u) ? ((tid & 3u) << 3u) : ((tid & 7u) << 2u);
  bool aRowValid = aRowLocal < mCount;
  device const float* xRowPtr = xData + pc.xOffset + size_t(sSlot[aRowLocal]) * size_t(pc.inFeatures);

  uint bRowLocal = tid >> 1u;
  uint bHalfSide = tid & 1u;
  bool bRowValid = (c0 + bRowLocal) < pc.outFeatures;
  uint clampedCol = min(c0 + bRowLocal, pc.outFeatures - 1u);
  device const uint8_t* wRowPtr = wBytes + size_t(pc.wByteOffset)
    + size_t(expertIdx) * size_t(pc.expertStride)
    + size_t(clampedCol) * size_t(pc.rowByteSize);

  for (uint k0 = 0u; k0 < pc.inFeatures; k0 += 32u) {
    threadgroup half4* aDst4 = reinterpret_cast<threadgroup half4*>(As + aRowLocal * 32u + aColBase);
    if (aRowValid) {
      device const float* src = xRowPtr + k0 + aColBase;
      aDst4[0] = half4(float4(*reinterpret_cast<device const packed_float4*>(src)));
      if (kBM == 32u) {
        aDst4[1] = half4(float4(*reinterpret_cast<device const packed_float4*>(src + 4u)));
      }
    } else {
      aDst4[0] = half4(0.0h);
      if (kBM == 32u) aDst4[1] = half4(0.0h);
    }

    threadgroup half* bDst = Bs + bRowLocal * 32u + bHalfSide * 16u;
    if (bRowValid) {
      if (kFmt == 14u || kFmt == 15u || kFmt == 13u) {
        dequant16_to_half_m4_t<kFmt>(wRowPtr, k0, bHalfSide, sGrid, 0u, sIQ4, bDst);
      } else {
        dequant16_to_half_m4_t<kFmt>(wRowPtr, k0, bHalfSide, iqGrid, 0u, sIQ4, bDst);
      }
    } else {
      threadgroup half4* b4 = reinterpret_cast<threadgroup half4*>(bDst);
      for (uint i = 0u; i < 4u; ++i) b4[i] = half4(0.0h);
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    op.run(tA, tB, cT);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  threadgroup float* Cs = reinterpret_cast<threadgroup float*>(Bs);
  auto tCs = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(Cs, dextents<int32_t, 2>(64, int(kBM)));
  cT.store(tCs);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (uint idx = tid; idx < mCount * 64u; idx += 128u) {
    uint lr = idx >> 6u;
    uint lc = idx & 63u;
    uint gc = c0 + lc;
    if (gc < pc.outFeatures) {
      yData[pc.yOffset + size_t(sSlot[lr]) * size_t(pc.outFeatures) + gc] = Cs[idx];
    }
  }
}

#define INSTANTIATE_M4_MOE(FMT_ID, GU16, DN16, GU32, DN32) \
  template [[host_name(GU16)]] kernel void moe_gu_m4_t<FMT_ID, 16u, MoEExpertTile16M4>( \
    device const float*, device const uint8_t*, device const uint8_t*, \
    device const MoEExpertTile16M4*, device float*, device const uint32_t*, \
    constant MoEGroupedGateUpParamsM4&, uint2, uint); \
  template [[host_name(DN16)]] kernel void moe_dn_m4_t<FMT_ID, 16u, MoEExpertTile16M4>( \
    device const float*, device const uint8_t*, \
    device const MoEExpertTile16M4*, device float*, device const uint32_t*, \
    constant MoEGroupedDownParamsM4&, uint2, uint); \
  template [[host_name(GU32)]] kernel void moe_gu_m4_t<FMT_ID, 32u, MoEExpertTile32M4>( \
    device const float*, device const uint8_t*, device const uint8_t*, \
    device const MoEExpertTile32M4*, device float*, device const uint32_t*, \
    constant MoEGroupedGateUpParamsM4&, uint2, uint); \
  template [[host_name(DN32)]] kernel void moe_dn_m4_t<FMT_ID, 32u, MoEExpertTile32M4>( \
    device const float*, device const uint8_t*, \
    device const MoEExpertTile32M4*, device float*, device const uint32_t*, \
    constant MoEGroupedDownParamsM4&, uint2, uint);

INSTANTIATE_M4_MOE(0u, "moe_gu_m4_16_f32", "moe_dn_m4_16_f32", "moe_gu_m4_32_f32", "moe_dn_m4_32_f32")
INSTANTIATE_M4_MOE(1u, "moe_gu_m4_16_f16", "moe_dn_m4_16_f16", "moe_gu_m4_32_f16", "moe_dn_m4_32_f16")
INSTANTIATE_M4_MOE(2u, "moe_gu_m4_16_bf16", "moe_dn_m4_16_bf16", "moe_gu_m4_32_bf16", "moe_dn_m4_32_bf16")
INSTANTIATE_M4_MOE(3u, "moe_gu_m4_16_q8_0", "moe_dn_m4_16_q8_0", "moe_gu_m4_32_q8_0", "moe_dn_m4_32_q8_0")
INSTANTIATE_M4_MOE(4u, "moe_gu_m4_16_q4_k", "moe_dn_m4_16_q4_k", "moe_gu_m4_32_q4_k", "moe_dn_m4_32_q4_k")
INSTANTIATE_M4_MOE(5u, "moe_gu_m4_16_q5_k", "moe_dn_m4_16_q5_k", "moe_gu_m4_32_q5_k", "moe_dn_m4_32_q5_k")
INSTANTIATE_M4_MOE(6u, "moe_gu_m4_16_q6_k", "moe_dn_m4_16_q6_k", "moe_gu_m4_32_q6_k", "moe_dn_m4_32_q6_k")
INSTANTIATE_M4_MOE(9u, "moe_gu_m4_16_iq4_nl", "moe_dn_m4_16_iq4_nl", "moe_gu_m4_32_iq4_nl", "moe_dn_m4_32_iq4_nl")
INSTANTIATE_M4_MOE(10u, "moe_gu_m4_16_iq4_xs", "moe_dn_m4_16_iq4_xs", "moe_gu_m4_32_iq4_xs", "moe_dn_m4_32_iq4_xs")
INSTANTIATE_M4_MOE(13u, "moe_gu_m4_16_iq2_s", "moe_dn_m4_16_iq2_s", "moe_gu_m4_32_iq2_s", "moe_dn_m4_32_iq2_s")
INSTANTIATE_M4_MOE(14u, "moe_gu_m4_16_iq3_xxs", "moe_dn_m4_16_iq3_xxs", "moe_gu_m4_32_iq3_xxs", "moe_dn_m4_32_iq3_xxs")
INSTANTIATE_M4_MOE(15u, "moe_gu_m4_16_iq3_s", "moe_dn_m4_16_iq3_s", "moe_gu_m4_32_iq3_s", "moe_dn_m4_32_iq3_s")
