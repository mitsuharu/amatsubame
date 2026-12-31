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

// 純 half4 SWAR IQ アンパック（uchar4 ハードウェア一括変換でシフト・マスク ALU を大幅削減）
inline void iq_unpack4_half_m4(uint gWord, uint s4, half hScale, threadgroup half* dst) {
  half4 av = half4(as_type<uchar4>(gWord));
  half4 sv = select(half4(hScale), half4(-hScale),
    bool4((s4 & 1u) != 0u, (s4 & 2u) != 0u, (s4 & 4u) != 0u, (s4 & 8u) != 0u));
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
  if (kFmt == 3u) { // Q8_0: 1 フルブロック (32 要素, 2B 整列 packed_ushort4 で 8B 一括ロード)
    uint b = kStart >> 5u;
    device const uint8_t* blk = wRow + b * 34u;
    half4 dv = half4(*reinterpret_cast<device const half*>(blk));
    device const uint8_t* qs = blk + 2u;
    for (uint i = 0u; i < 4u; ++i) {
      ushort4 raw = *reinterpret_cast<device const packed_ushort4*>(qs + i * 8u);
      dst4[i * 2u + 0u] = dv * half4(as_type<char4>(raw.xy));
      dst4[i * 2u + 1u] = dv * half4(as_type<char4>(raw.zw));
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
    device const uint4* q32v = reinterpret_cast<device const uint4*>(blk + 16u + sp * 32u);
    uint4 qv0 = q32v[0], qv1 = q32v[1];
    uint32_t qs[8] = { qv0.x, qv0.y, qv0.z, qv0.w, qv1.x, qv1.y, qv1.z, qv1.w };
    uint nibSh = isHi << 2u;
    for (uint i = 0u; i < 8u; ++i) {
      dst4[i] = fma(dl, half4(as_type<uchar4>((qs[i] >> nibSh) & 0x0F0F0F0Fu)), negMl);
    }
  } else if (kFmt == 5u) { // Q5_K: 1 半サブペア (32 要素, uint4 + SWAR uchar4)
    uint b = kStart >> 8u;
    uint kIn = kStart & 255u;
    uint sp = kIn >> 6u;
    uint isHi = (kIn >> 5u) & 1u;
    device const uint8_t* blk = wRow + b * 176u;
    uint sc, m;
    get_scale_min_k4(sp * 2u + isHi, blk + 4u, sc, m);
    half4 dl = half4(half(float(*reinterpret_cast<device const half*>(blk)) * float(sc)));
    half4 negMl = half4(-half(float(*reinterpret_cast<device const half*>(blk + 2u)) * float(m)));
    device const uint4* qh32v = reinterpret_cast<device const uint4*>(blk + 16u);
    device const uint4* ql32v = reinterpret_cast<device const uint4*>(blk + 48u + sp * 32u);
    uint4 qhv0 = qh32v[0], qhv1 = qh32v[1];
    uint4 qlv0 = ql32v[0], qlv1 = ql32v[1];
    uint32_t qhs[8] = { qhv0.x, qhv0.y, qhv0.z, qhv0.w, qhv1.x, qhv1.y, qhv1.z, qhv1.w };
    uint32_t qls[8] = { qlv0.x, qlv0.y, qlv0.z, qlv0.w, qlv1.x, qlv1.y, qlv1.z, qlv1.w };
    uint sh = sp * 2u + isHi;
    uint nibSh = isHi << 2u;
    for (uint i = 0u; i < 8u; ++i) {
      uint32_t u4 = ((qls[i] >> nibSh) & 0x0F0F0F0Fu) | (((qhs[i] >> sh) & 0x01010101u) << 4u);
      dst4[i] = fma(dl, half4(as_type<uchar4>(u4)), negMl);
    }
  } else if (kFmt == 6u) { // Q6_K: 1 フル quad (32 要素, SWAR uchar4)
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
    uint nibSh = (quad >= 2u) ? 4u : 0u;
    for (uint i = 0u; i < 8u; ++i) {
      uint32_t qlw = read_u32_le(ql + i * 4u);
      uint32_t qhw = read_u32_le(qh + i * 4u);
      uint32_t u4 = ((qlw >> nibSh) & 0x0F0F0F0Fu) | (((qhw >> qhShift) & 0x03030303u) << 4u);
      half4 qv = half4(as_type<uchar4>(u4)) - half4(32.0h);
      dst4[i] = ((i < 4u) ? dsc0 : dsc1) * qv;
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
  if (kFmt == 3u) { // Q8_0 (2B 整列 packed_ushort4 8B 一括ロード)
    uint b = k0 >> 5u;
    device const uint8_t* blk = wRow + b * 34u;
    half4 dv = half4(*reinterpret_cast<device const half*>(blk));
    device const uint8_t* qs = blk + 2u + halfSide * 16u;
    ushort4 r0 = *reinterpret_cast<device const packed_ushort4*>(qs + 0u);
    ushort4 r1 = *reinterpret_cast<device const packed_ushort4*>(qs + 8u);
    dst4[0] = dv * half4(as_type<char4>(r0.xy));
    dst4[1] = dv * half4(as_type<char4>(r0.zw));
    dst4[2] = dv * half4(as_type<char4>(r1.xy));
    dst4[3] = dv * half4(as_type<char4>(r1.zw));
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
    uint4 qv = *reinterpret_cast<device const uint4*>(blk + 16u + sp * 32u + halfSide * 16u);
    uint nibSh = isHi << 2u;
    dst4[0] = fma(dl, half4(as_type<uchar4>((qv.x >> nibSh) & 0x0F0F0F0Fu)), negMl);
    dst4[1] = fma(dl, half4(as_type<uchar4>((qv.y >> nibSh) & 0x0F0F0F0Fu)), negMl);
    dst4[2] = fma(dl, half4(as_type<uchar4>((qv.z >> nibSh) & 0x0F0F0F0Fu)), negMl);
    dst4[3] = fma(dl, half4(as_type<uchar4>((qv.w >> nibSh) & 0x0F0F0F0Fu)), negMl);
  } else if (kFmt == 5u) { // Q5_K (uint4 + SWAR uchar4)
    uint b = k0 >> 8u;
    uint kIn = k0 & 255u;
    uint sp = kIn >> 6u;
    uint isHi = (kIn >> 5u) & 1u;
    device const uint8_t* blk = wRow + b * 176u;
    uint sc, m;
    get_scale_min_k4(sp * 2u + isHi, blk + 4u, sc, m);
    half4 dl = half4(half(float(*reinterpret_cast<device const half*>(blk)) * float(sc)));
    half4 negMl = half4(-half(float(*reinterpret_cast<device const half*>(blk + 2u)) * float(m)));
    uint4 qhv = *reinterpret_cast<device const uint4*>(blk + 16u + halfSide * 16u);
    uint4 qlv = *reinterpret_cast<device const uint4*>(blk + 48u + sp * 32u + halfSide * 16u);
    uint sh = sp * 2u + isHi;
    uint nibSh = isHi << 2u;
    dst4[0] = fma(dl, half4(as_type<uchar4>(((qlv.x >> nibSh) & 0x0F0F0F0Fu) | (((qhv.x >> sh) & 0x01010101u) << 4u))), negMl);
    dst4[1] = fma(dl, half4(as_type<uchar4>(((qlv.y >> nibSh) & 0x0F0F0F0Fu) | (((qhv.y >> sh) & 0x01010101u) << 4u))), negMl);
    dst4[2] = fma(dl, half4(as_type<uchar4>(((qlv.z >> nibSh) & 0x0F0F0F0Fu) | (((qhv.z >> sh) & 0x01010101u) << 4u))), negMl);
    dst4[3] = fma(dl, half4(as_type<uchar4>(((qlv.w >> nibSh) & 0x0F0F0F0Fu) | (((qhv.w >> sh) & 0x01010101u) << 4u))), negMl);
  } else if (kFmt == 6u) { // Q6_K (SWAR uchar4)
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
    uint nibSh = (quad >= 2u) ? 4u : 0u;
    for (uint i = 0u; i < 4u; ++i) {
      uint32_t qlw = read_u32_le(ql + i * 4u);
      uint32_t qhw = read_u32_le(qh + i * 4u);
      uint32_t u4 = ((qlw >> nibSh) & 0x0F0F0F0Fu) | (((qhw >> qhShift) & 0x03030303u) << 4u);
      dst4[i] = dsc * (half4(as_type<uchar4>(u4)) - half4(32.0h));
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

// Metal 4 細長 N (outFeatures <= 512, inFeatures >= 2048: hc_down [260x8192] / sharedExpert [512x2048] 等) 向け
// BM=32, BN=32, BK=64 (4 KiB Bs/Cs 共用): pp64 で 5 TG → 18 TG (3.6×) へ増やし M5 10 コアの遊休を解消する。
template <uint kFmt>
kernel void gemm_m4_32x32_devA_t(
    device const half* aHalf [[buffer(0)]],
    device const uint8_t* wBytes [[buffer(1)]],
    device float* yData [[buffer(2)]],
    device const uint32_t* iqGrid [[buffer(3)]],
    constant GemmM4Params& pc [[buffer(4)]],
    uint2 tgId [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
  uint c0 = tgId.x * 32u;
  uint r0 = tgId.y * 32u;
  if (c0 >= pc.outFeatures || r0 >= pc.rows) return;

  constexpr uint kIQ4Size = (kFmt == 9u || kFmt == 10u) ? 16u : 1u;
  threadgroup half sIQ4[kIQ4Size];
  if ((kFmt == 9u || kFmt == 10u) && tid < 16u) {
    sIQ4[tid] = half(kIQ4NLValues[tid]);
  }

  // Bs (32x64 half = 4 KiB) とエピローグ Cs (32x32 float = 4 KiB) を完全共用
  threadgroup half Bs[32u * 64u];

  constexpr auto desc = matmul2d_descriptor(
    32, 32, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroups<4>> op;

  auto tAFull = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
    const_cast<device half*>(aHalf), dextents<int32_t, 2>(int(pc.inFeatures), int(pc.rows)));
  auto tB = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(Bs, dextents<int32_t, 2>(64, 32));
  auto cT = op.template get_destination_cooperative_tensor<decltype(tAFull.slice(0, 0)), decltype(tB), float>();
  for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
    if (cT.is_valid_element(i)) cT[i] = 0.0f;
  }

  uint bRowLocal = tid >> 2u;       // 0..31
  uint bSide32 = (tid >> 1u) & 1u;  // 0..1
  uint bHalfSide = tid & 1u;        // 0..1
  bool bRowValid = (c0 + bRowLocal) < pc.outFeatures;
  uint clampedCol = min(c0 + bRowLocal, pc.outFeatures - 1u);
  device const uint8_t* wRowPtr = wBytes + size_t(pc.wByteOffset) + size_t(clampedCol) * size_t(pc.rowByteSize);

  if (kFmt == 9u || kFmt == 10u) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  for (uint k0 = 0u; k0 < pc.inFeatures; k0 += 64u) {
    threadgroup half* bDst = Bs + bRowLocal * 64u + bSide32 * 32u + bHalfSide * 16u;
    if (bRowValid) {
      dequant16_to_half_m4_t<kFmt>(wRowPtr, k0 + bSide32 * 32u, bHalfSide, iqGrid, 0u, sIQ4, bDst);
    } else {
      threadgroup half4* b4 = reinterpret_cast<threadgroup half4*>(bDst);
      for (uint i = 0u; i < 4u; ++i) b4[i] = half4(0.0h);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    auto sA = tAFull.slice(int(k0), int(r0));
    op.run(sA, tB, cT);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  threadgroup float* Cs = reinterpret_cast<threadgroup float*>(Bs);
  auto tCs = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(Cs, dextents<int32_t, 2>(32, 32));
  cT.store(tCs);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  uint rValid = min(32u, pc.rows - r0);
  for (uint idx = tid; idx < rValid * 32u; idx += 128u) {
    uint lr = idx >> 5u;
    uint lc = idx & 31u;
    uint gc = c0 + lc;
    if (gc < pc.outFeatures) {
      yData[pc.yOffset + size_t(r0 + lr) * size_t(pc.outFeatures) + gc] = Cs[idx];
    }
  }
}

template [[host_name("gemm_m4_32x32_f32")]] kernel void gemm_m4_32x32_devA_t<0u>(device const half*, device const uint8_t*, device float*, device const uint32_t*, constant GemmM4Params&, uint2, uint);
template [[host_name("gemm_m4_32x32_f16")]] kernel void gemm_m4_32x32_devA_t<1u>(device const half*, device const uint8_t*, device float*, device const uint32_t*, constant GemmM4Params&, uint2, uint);
template [[host_name("gemm_m4_32x32_bf16")]] kernel void gemm_m4_32x32_devA_t<2u>(device const half*, device const uint8_t*, device float*, device const uint32_t*, constant GemmM4Params&, uint2, uint);
template [[host_name("gemm_m4_32x32_q8_0")]] kernel void gemm_m4_32x32_devA_t<3u>(device const half*, device const uint8_t*, device float*, device const uint32_t*, constant GemmM4Params&, uint2, uint);
template [[host_name("gemm_m4_32x32_q4_k")]] kernel void gemm_m4_32x32_devA_t<4u>(device const half*, device const uint8_t*, device float*, device const uint32_t*, constant GemmM4Params&, uint2, uint);
template [[host_name("gemm_m4_32x32_q5_k")]] kernel void gemm_m4_32x32_devA_t<5u>(device const half*, device const uint8_t*, device float*, device const uint32_t*, constant GemmM4Params&, uint2, uint);
template [[host_name("gemm_m4_32x32_q6_k")]] kernel void gemm_m4_32x32_devA_t<6u>(device const half*, device const uint8_t*, device float*, device const uint32_t*, constant GemmM4Params&, uint2, uint);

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

// Metal 4 Fused Prefill HC-Up (devHalfA, BM=64 [pp64+] / BM=32 [<=32], BN=32, BK=64):
// BN=32 に絞ることで cT+accT を 32 float/thread へ半減してレジスタスピルを完全解消し、
// エピローグで outData (FP32) と outHalf (gemm_m4_a_half FP16 シャドウ) を同時書き出して 80 回の cast を削減する。
template <uint kFmt, uint kBM>
kernel void hc_up_m4_devA_t(
    device const half* downHalf [[buffer(0)]],
    device const uint8_t* upBytes [[buffer(1)]],
    device const float* normedData [[buffer(2)]],
    device float* outData [[buffer(3)]],
    device half* outHalf [[buffer(4)]],
    device const uint32_t* iqGrid [[buffer(5)]],
    constant HCUpM4Params& pc [[buffer(6)]],
    uint2 tgId [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
  uint c0 = tgId.x * 32u;
  uint r0 = tgId.y * kBM;
  if (c0 >= pc.hiddenSize || r0 >= pc.seqLen) return;

  constexpr uint kIQ4Size = (kFmt == 9u || kFmt == 10u) ? 16u : 1u;
  threadgroup half sIQ4[kIQ4Size];
  if ((kFmt == 9u || kFmt == 10u) && tid < 16u) {
    sIQ4[tid] = half(kIQ4NLValues[tid]);
  }

  // Bs (32x64 half = 4 KiB) とエピローグ Cs (kBMx32 float = 4 or 8 KiB) を共用
  constexpr uint kBufHalves = (kBM == 64u) ? (64u * 64u) : (32u * 64u);
  threadgroup half BsBuf[kBufHalves];

  constexpr auto desc = matmul2d_descriptor(
    int(kBM), 32, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroups<4>> op;

  auto tAFull = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
    const_cast<device half*>(downHalf), dextents<int32_t, 2>(int(pc.inFeatures), int(pc.seqLen)));
  auto tB = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(BsBuf, dextents<int32_t, 2>(64, 32));
  auto cT = op.template get_destination_cooperative_tensor<decltype(tAFull.slice(0, 0)), decltype(tB), float>();
  auto accT = op.template get_destination_cooperative_tensor<decltype(tAFull.slice(0, 0)), decltype(tB), float>();
  for (uint16_t i = 0; i < accT.get_capacity(); ++i) {
    if (accT.is_valid_element(i)) accT[i] = 0.0f;
  }

  uint bRowLocal = tid >> 2u;       // 0..31
  uint bSide32 = (tid >> 1u) & 1u;  // 0..1
  uint bHalfSide = tid & 1u;        // 0..1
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
      threadgroup half* bDst = BsBuf + bRowLocal * 64u + bSide32 * 32u + bHalfSide * 16u;
      if (bRowValid) {
        dequant16_to_half_m4_t<kFmt>(wRowPtr, k0 + bSide32 * 32u, bHalfSide, iqGrid, 0u, sIQ4, bDst);
      } else {
        threadgroup half4* b4 = reinterpret_cast<threadgroup half4*>(bDst);
        for (uint i = 0u; i < 4u; ++i) b4[i] = half4(0.0h);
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

  threadgroup float* Cs = reinterpret_cast<threadgroup float*>(BsBuf);
  auto tCs = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(Cs, dextents<int32_t, 2>(32, int(kBM)));
  accT.store(tCs);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  uint rValid = min(kBM, pc.seqLen - r0);
  for (uint idx = tid; idx < rValid * 32u; idx += 128u) {
    uint lr = idx >> 5u;
    uint lc = idx & 31u;
    uint gc = c0 + lc;
    if (gc < pc.hiddenSize) {
      float val = Cs[idx];
      size_t pos = size_t(r0 + lr) * size_t(pc.hiddenSize) + gc;
      outData[pc.outOffset + pos] = val;
      outHalf[pos] = half(val);
    }
  }
}

#define INSTANTIATE_M4_HC_UP(FMT_ID, NAME64, NAME32) \
  template [[host_name(NAME64)]] kernel void hc_up_m4_devA_t<FMT_ID, 64u>( \
    device const half*, device const uint8_t*, device const float*, device float*, device half*, \
    device const uint32_t*, constant HCUpM4Params&, uint2, uint); \
  template [[host_name(NAME32)]] kernel void hc_up_m4_devA_t<FMT_ID, 32u>( \
    device const half*, device const uint8_t*, device const float*, device float*, device half*, \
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
  uint topK;
  uint xOffset;
  uint wByteOffset;
  uint yOffset;
};

// Superblock-hoisted 16-elem helpers (d/dm/qh/ql 再読出排除用)
inline void dequant16_q4k_reg_m4(
    uint32_t qw0, uint32_t qw1, uint32_t qw2, uint32_t qw3,
    half4 dl, half4 negMl, uint isHi, threadgroup half* dst) {
  threadgroup half4* dst4 = reinterpret_cast<threadgroup half4*>(dst);
  uint nibSh = isHi << 2u;
  dst4[0] = fma(dl, half4(as_type<uchar4>((qw0 >> nibSh) & 0x0F0F0F0Fu)), negMl);
  dst4[1] = fma(dl, half4(as_type<uchar4>((qw1 >> nibSh) & 0x0F0F0F0Fu)), negMl);
  dst4[2] = fma(dl, half4(as_type<uchar4>((qw2 >> nibSh) & 0x0F0F0F0Fu)), negMl);
  dst4[3] = fma(dl, half4(as_type<uchar4>((qw3 >> nibSh) & 0x0F0F0F0Fu)), negMl);
}

inline void dequant16_q5k_reg_m4(
    uint32_t ql0, uint32_t ql1, uint32_t ql2, uint32_t ql3,
    uint32_t qh0, uint32_t qh1, uint32_t qh2, uint32_t qh3,
    half4 dl, half4 negMl, uint sh, uint isHi, threadgroup half* dst) {
  threadgroup half4* dst4 = reinterpret_cast<threadgroup half4*>(dst);
  uint nibSh = isHi << 2u;
  dst4[0] = fma(dl, half4(as_type<uchar4>(((ql0 >> nibSh) & 0x0F0F0F0Fu) | (((qh0 >> sh) & 0x01010101u) << 4u))), negMl);
  dst4[1] = fma(dl, half4(as_type<uchar4>(((ql1 >> nibSh) & 0x0F0F0F0Fu) | (((qh1 >> sh) & 0x01010101u) << 4u))), negMl);
  dst4[2] = fma(dl, half4(as_type<uchar4>(((ql2 >> nibSh) & 0x0F0F0F0Fu) | (((qh2 >> sh) & 0x01010101u) << 4u))), negMl);
  dst4[3] = fma(dl, half4(as_type<uchar4>(((ql3 >> nibSh) & 0x0F0F0F0Fu) | (((qh3 >> sh) & 0x01010101u) << 4u))), negMl);
}

template <typename GridPtr>
inline void dequant16_iq3xxs_d_m4(
    device const uint8_t* blk, float d, uint ib32, uint halfSide,
    GridPtr iqGrid, uint gridBase, threadgroup half* dst) {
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
}

template <typename GridPtr>
inline void dequant16_iq3s_d_m4(
    device const uint8_t* blk, float d, uint ib32, uint halfSide,
    GridPtr iqGrid, uint gridBase, threadgroup half* dst) {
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
}

template <typename GridPtr>
inline void dequant16_iq2s_d_m4(
    device const uint8_t* blk, float d, uint ib32, uint halfSide,
    GridPtr iqGrid, uint gridBase, threadgroup half* dst) {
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
}

inline void dequant16_iq4xs_d_m4(
    device const uint8_t* blk, float d, uint scalesH, uint ib, uint halfSide,
    threadgroup const half* sIQ4, threadgroup half* dst) {
  threadgroup half4* dst4 = reinterpret_cast<threadgroup half4*>(dst);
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
}

#define LOAD_MOE_A_HALF(kOff) do { \
  threadgroup half4* aDst4 = reinterpret_cast<threadgroup half4*>(As + aRowLocal * 32u + aColBase); \
  if (aRowValid) { \
    device const half* src = xRowPtr + (kOff) + aColBase; \
    aDst4[0] = *reinterpret_cast<device const half4*>(src); \
    if (kBM == 32u) aDst4[1] = *reinterpret_cast<device const half4*>(src + 4u); \
  } else { \
    aDst4[0] = half4(0.0h); \
    if (kBM == 32u) aDst4[1] = half4(0.0h); \
  } \
} while (0)

// Metal 4 Grouped MoE Gate + Up + Fused In-Register SwiGLU + FP16 actBuf 出力 (BK=32, スーパーブロック巻き上げ):
// - FP16 入力 xHalf (gemm_m4_a_half 共有) & FP16 出力 yHalf (actBuf 帯域半減)
// - Q4_K / Q5_K は 256 要素スーパーブロック単位で d/dm/qh(8×削減)/ql(2×削減) をレジスタ巻き上げ
// - IQ3_XXS / IQ3_S / IQ2_S / IQ4_XS は d/scalesH を 8× 削減 + sGrid/sIQ4 SRAM キャッシュ
template <uint kFmt, uint kBM, typename TileType>
kernel void moe_gu_m4_t(
    device const half* xHalf [[buffer(0)]],
    device const uint8_t* gateBytes [[buffer(1)]],
    device const uint8_t* upBytes [[buffer(2)]],
    device const TileType* tiles [[buffer(3)]],
    device half* yHalf [[buffer(4)]],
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
  device const half* xRowPtr = xHalf + size_t(sTok[aRowLocal]) * size_t(pc.inFeatures);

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

  threadgroup half* bgDst = BsG + bRowLocal * 32u + bHalfSide * 16u;
  threadgroup half* buDst = BsU + bRowLocal * 32u + bHalfSide * 16u;
  if (!bRowValid) {
    threadgroup half4* bg4 = reinterpret_cast<threadgroup half4*>(bgDst);
    threadgroup half4* bu4 = reinterpret_cast<threadgroup half4*>(buDst);
    for (uint i = 0u; i < 4u; ++i) { bg4[i] = half4(0.0h); bu4[i] = half4(0.0h); }
  }

  if (kFmt == 5u && (pc.inFeatures & 255u) == 0u) { // Q5_K hoisted (8× fewer qh, 2× fewer ql, 8× fewer d/dm: -22% 実測!)
    uint numBlocks = pc.inFeatures >> 8u;
    for (uint b = 0u; b < numBlocks; ++b) {
      device const uint8_t* gb = gRowPtr + b * 176u;
      device const uint8_t* ub = uRowPtr + b * 176u;
      float gd = bRowValid ? float(*reinterpret_cast<device const half*>(gb)) : 0.0f;
      float gdm = bRowValid ? float(*reinterpret_cast<device const half*>(gb + 2u)) : 0.0f;
      float ud = bRowValid ? float(*reinterpret_cast<device const half*>(ub)) : 0.0f;
      float udm = bRowValid ? float(*reinterpret_cast<device const half*>(ub + 2u)) : 0.0f;
      uint32_t gh0 = 0u, gh1 = 0u, gh2 = 0u, gh3 = 0u;
      uint32_t uh0 = 0u, uh1 = 0u, uh2 = 0u, uh3 = 0u;
      if (bRowValid) {
        device const uint32_t* ghp = reinterpret_cast<device const uint32_t*>(gb + 16u + bHalfSide * 16u);
        device const uint32_t* uhp = reinterpret_cast<device const uint32_t*>(ub + 16u + bHalfSide * 16u);
        gh0 = ghp[0]; gh1 = ghp[1]; gh2 = ghp[2]; gh3 = ghp[3];
        uh0 = uhp[0]; uh1 = uhp[1]; uh2 = uhp[2]; uh3 = uhp[3];
      }
      for (uint sp = 0u; sp < 4u; ++sp) {
        uint32_t gl0 = 0u, gl1 = 0u, gl2 = 0u, gl3 = 0u;
        uint32_t ul0 = 0u, ul1 = 0u, ul2 = 0u, ul3 = 0u;
        if (bRowValid) {
          device const uint32_t* glp = reinterpret_cast<device const uint32_t*>(gb + 48u + sp * 32u + bHalfSide * 16u);
          device const uint32_t* ulp = reinterpret_cast<device const uint32_t*>(ub + 48u + sp * 32u + bHalfSide * 16u);
          gl0 = glp[0]; gl1 = glp[1]; gl2 = glp[2]; gl3 = glp[3];
          ul0 = ulp[0]; ul1 = ulp[1]; ul2 = ulp[2]; ul3 = ulp[3];
        }
        for (uint isHi = 0u; isHi < 2u; ++isHi) {
          LOAD_MOE_A_HALF(b * 256u + sp * 64u + isHi * 32u);
          if (bRowValid) {
            uint sh = sp * 2u + isHi;
            uint gsc, gm, usc, um;
            get_scale_min_k4(sh, gb + 4u, gsc, gm);
            get_scale_min_k4(sh, ub + 4u, usc, um);
            dequant16_q5k_reg_m4(gl0, gl1, gl2, gl3, gh0, gh1, gh2, gh3, half4(half(gd * float(gsc))), half4(-half(gdm * float(gm))), sh, isHi, bgDst);
            dequant16_q5k_reg_m4(ul0, ul1, ul2, ul3, uh0, uh1, uh2, uh3, half4(half(ud * float(usc))), half4(-half(udm * float(um))), sh, isHi, buDst);
          }
          threadgroup_barrier(mem_flags::mem_threadgroup);
          op.run(tA, tBg, cG);
          op.run(tA, tBu, cU);
          threadgroup_barrier(mem_flags::mem_threadgroup);
        }
      }
    }
  } else if ((kFmt == 14u || kFmt == 15u || kFmt == 13u) && (pc.inFeatures & 255u) == 0u) {
    uint numBlocks = pc.inFeatures >> 8u;
    uint blkBytes = (kFmt == 14u) ? 98u : ((kFmt == 15u) ? 110u : 82u);
    for (uint b = 0u; b < numBlocks; ++b) {
      device const uint8_t* gb = gRowPtr + b * blkBytes;
      device const uint8_t* ub = uRowPtr + b * blkBytes;
      float gd = bRowValid ? float(*reinterpret_cast<device const half*>(gb)) : 0.0f;
      float ud = bRowValid ? float(*reinterpret_cast<device const half*>(ub)) : 0.0f;
      for (uint ib = 0u; ib < 8u; ++ib) {
        LOAD_MOE_A_HALF(b * 256u + ib * 32u);
        if (bRowValid) {
          if (kFmt == 14u) {
            dequant16_iq3xxs_d_m4(gb, gd, ib, bHalfSide, sGrid, 0u, bgDst);
            dequant16_iq3xxs_d_m4(ub, ud, ib, bHalfSide, sGrid, 0u, buDst);
          } else if (kFmt == 15u) {
            dequant16_iq3s_d_m4(gb, gd, ib, bHalfSide, sGrid, 0u, bgDst);
            dequant16_iq3s_d_m4(ub, ud, ib, bHalfSide, sGrid, 0u, buDst);
          } else {
            dequant16_iq2s_d_m4(gb, gd, ib, bHalfSide, sGrid, 0u, bgDst);
            dequant16_iq2s_d_m4(ub, ud, ib, bHalfSide, sGrid, 0u, buDst);
          }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        op.run(tA, tBg, cG);
        op.run(tA, tBu, cU);
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }
    }
  } else {
    for (uint k0 = 0u; k0 < pc.inFeatures; k0 += 32u) {
      LOAD_MOE_A_HALF(k0);
      if (bRowValid) {
        if (kFmt == 14u || kFmt == 15u || kFmt == 13u) {
          dequant16_to_half_m4_t<kFmt>(gRowPtr, k0, bHalfSide, sGrid, 0u, sIQ4, bgDst);
          dequant16_to_half_m4_t<kFmt>(uRowPtr, k0, bHalfSide, sGrid, 0u, sIQ4, buDst);
        } else {
          dequant16_to_half_m4_t<kFmt>(gRowPtr, k0, bHalfSide, iqGrid, 0u, sIQ4, bgDst);
          dequant16_to_half_m4_t<kFmt>(uRowPtr, k0, bHalfSide, iqGrid, 0u, sIQ4, buDst);
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      op.run(tA, tBg, cG);
      op.run(tA, tBu, cU);
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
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
      yHalf[pc.yOffset + size_t(sSlot[lr]) * size_t(pc.outFeatures) + gc] = half(Cs[idx]);
    }
  }
}

// Metal 4 Grouped MoE Down + Fused Hardware atomic_float Weighted Reduce into accum:
// - FP16 入力 xHalf (actBuf 帯域半減 & float->half 変換ゼロ)
// - スーパーブロック巻き上げ（Q5_K の qh 8× 削減・ql 2× 削減、Q4_K/IQ3_S/IQ3_XXS のヘッダ 8× 削減）
// - エピローグで expOut 中間バッファ（pp256: 640 MB / pp2048: 5.1 GB）と moe_reduce_weighted_id を完全排除
template <uint kFmt, uint kBM, typename TileType>
kernel void moe_dn_m4_t(
    device const half* xHalf [[buffer(0)]],
    device const uint8_t* wBytes [[buffer(1)]],
    device const TileType* tiles [[buffer(2)]],
    device const uint32_t* topkPacked [[buffer(3)]],
    device atomic_float* accum [[buffer(4)]],
    device const uint32_t* iqGrid [[buffer(5)]],
    constant MoEGroupedDownParamsM4& pc [[buffer(6)]],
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
  threadgroup uint sTok[kBM];
  threadgroup uint sSlot[kBM];
  threadgroup float sWeight[kBM];

  if (tid < kBM) {
    if (tid < mCount) {
      uint tok = tile.tokens[tid];
      uint slot = tile.slots[tid];
      uint kIdx = slot - tok * pc.topK;
      sTok[tid] = tok;
      sSlot[tid] = slot;
      sWeight[tid] = as_type<float>(topkPacked[tok * (2u * pc.topK) + pc.topK + kIdx]);
    } else {
      sTok[tid] = 0u;
      sSlot[tid] = 0u;
      sWeight[tid] = 0.0f;
    }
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
  device const half* xRowPtr = xHalf + pc.xOffset + size_t(sSlot[aRowLocal]) * size_t(pc.inFeatures);

  uint bRowLocal = tid >> 1u;
  uint bHalfSide = tid & 1u;
  bool bRowValid = (c0 + bRowLocal) < pc.outFeatures;
  uint clampedCol = min(c0 + bRowLocal, pc.outFeatures - 1u);
  device const uint8_t* wRowPtr = wBytes + size_t(pc.wByteOffset)
    + size_t(expertIdx) * size_t(pc.expertStride)
    + size_t(clampedCol) * size_t(pc.rowByteSize);

  threadgroup half* bDst = Bs + bRowLocal * 32u + bHalfSide * 16u;
  if (!bRowValid) {
    threadgroup half4* b4 = reinterpret_cast<threadgroup half4*>(bDst);
    for (uint i = 0u; i < 4u; ++i) b4[i] = half4(0.0h);
  }

  if (kFmt == 5u && (pc.inFeatures & 255u) == 0u) { // Q5_K hoisted (8× fewer qh, 2× fewer ql, 8× fewer d/dm!)
    uint numBlocks = pc.inFeatures >> 8u;
    for (uint b = 0u; b < numBlocks; ++b) {
      device const uint8_t* blk = wRowPtr + b * 176u;
      float d = bRowValid ? float(*reinterpret_cast<device const half*>(blk)) : 0.0f;
      float dm = bRowValid ? float(*reinterpret_cast<device const half*>(blk + 2u)) : 0.0f;
      uint32_t qh0 = 0u, qh1 = 0u, qh2 = 0u, qh3 = 0u;
      if (bRowValid) {
        device const uint32_t* qhp = reinterpret_cast<device const uint32_t*>(blk + 16u + bHalfSide * 16u);
        qh0 = qhp[0]; qh1 = qhp[1]; qh2 = qhp[2]; qh3 = qhp[3];
      }
      for (uint sp = 0u; sp < 4u; ++sp) {
        uint32_t ql0 = 0u, ql1 = 0u, ql2 = 0u, ql3 = 0u;
        if (bRowValid) {
          device const uint32_t* qlp = reinterpret_cast<device const uint32_t*>(blk + 48u + sp * 32u + bHalfSide * 16u);
          ql0 = qlp[0]; ql1 = qlp[1]; ql2 = qlp[2]; ql3 = qlp[3];
        }
        for (uint isHi = 0u; isHi < 2u; ++isHi) {
          LOAD_MOE_A_HALF(b * 256u + sp * 64u + isHi * 32u);
          if (bRowValid) {
            uint sh = sp * 2u + isHi;
            uint sc, m;
            get_scale_min_k4(sh, blk + 4u, sc, m);
            dequant16_q5k_reg_m4(ql0, ql1, ql2, ql3, qh0, qh1, qh2, qh3, half4(half(d * float(sc))), half4(-half(dm * float(m))), sh, isHi, bDst);
          }
          threadgroup_barrier(mem_flags::mem_threadgroup);
          op.run(tA, tB, cT);
          threadgroup_barrier(mem_flags::mem_threadgroup);
        }
      }
    }
  } else if (kFmt == 4u && (pc.inFeatures & 255u) == 0u) { // Q4_K hoisted
    uint numBlocks = pc.inFeatures >> 8u;
    for (uint b = 0u; b < numBlocks; ++b) {
      device const uint8_t* blk = wRowPtr + b * 144u;
      float d = bRowValid ? float(*reinterpret_cast<device const half*>(blk)) : 0.0f;
      float dm = bRowValid ? float(*reinterpret_cast<device const half*>(blk + 2u)) : 0.0f;
      for (uint sp = 0u; sp < 4u; ++sp) {
        uint32_t qw0 = 0u, qw1 = 0u, qw2 = 0u, qw3 = 0u;
        if (bRowValid) {
          device const uint32_t* qp = reinterpret_cast<device const uint32_t*>(blk + 16u + sp * 32u + bHalfSide * 16u);
          qw0 = qp[0]; qw1 = qp[1]; qw2 = qp[2]; qw3 = qp[3];
        }
        for (uint isHi = 0u; isHi < 2u; ++isHi) {
          LOAD_MOE_A_HALF(b * 256u + sp * 64u + isHi * 32u);
          if (bRowValid) {
            uint sc, m;
            get_scale_min_k4(sp * 2u + isHi, blk + 4u, sc, m);
            dequant16_q4k_reg_m4(qw0, qw1, qw2, qw3, half4(half(d * float(sc))), half4(-half(dm * float(m))), isHi, bDst);
          }
          threadgroup_barrier(mem_flags::mem_threadgroup);
          op.run(tA, tB, cT);
          threadgroup_barrier(mem_flags::mem_threadgroup);
        }
      }
    }
  } else if ((kFmt == 14u || kFmt == 15u || kFmt == 13u || kFmt == 10u) && (pc.inFeatures & 255u) == 0u) {
    uint numBlocks = pc.inFeatures >> 8u;
    uint blkBytes = (kFmt == 14u) ? 98u : ((kFmt == 15u) ? 110u : ((kFmt == 13u) ? 82u : 136u));
    for (uint b = 0u; b < numBlocks; ++b) {
      device const uint8_t* blk = wRowPtr + b * blkBytes;
      float d = bRowValid ? float(*reinterpret_cast<device const half*>(blk)) : 0.0f;
      uint scH = (kFmt == 10u && bRowValid) ? read_u16_le(blk + 2u) : 0u;
      for (uint ib = 0u; ib < 8u; ++ib) {
        LOAD_MOE_A_HALF(b * 256u + ib * 32u);
        if (bRowValid) {
          if (kFmt == 14u) {
            dequant16_iq3xxs_d_m4(blk, d, ib, bHalfSide, sGrid, 0u, bDst);
          } else if (kFmt == 15u) {
            dequant16_iq3s_d_m4(blk, d, ib, bHalfSide, sGrid, 0u, bDst);
          } else if (kFmt == 13u) {
            dequant16_iq2s_d_m4(blk, d, ib, bHalfSide, sGrid, 0u, bDst);
          } else {
            dequant16_iq4xs_d_m4(blk, d, scH, ib, bHalfSide, sIQ4, bDst);
          }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        op.run(tA, tB, cT);
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }
    }
  } else {
    for (uint k0 = 0u; k0 < pc.inFeatures; k0 += 32u) {
      LOAD_MOE_A_HALF(k0);
      if (bRowValid) {
        if (kFmt == 14u || kFmt == 15u || kFmt == 13u) {
          dequant16_to_half_m4_t<kFmt>(wRowPtr, k0, bHalfSide, sGrid, 0u, sIQ4, bDst);
        } else {
          dequant16_to_half_m4_t<kFmt>(wRowPtr, k0, bHalfSide, iqGrid, 0u, sIQ4, bDst);
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      op.run(tA, tB, cT);
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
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
      float w = sWeight[lr];
      if (w != 0.0f) {
        atomic_fetch_add_explicit(
          accum + pc.yOffset + size_t(sTok[lr]) * size_t(pc.outFeatures) + gc,
          Cs[idx] * w,
          memory_order_relaxed);
      }
    }
  }
}

#undef LOAD_MOE_A_HALF

#define INSTANTIATE_M4_MOE(FMT_ID, GU16, DN16, GU32, DN32) \
  template [[host_name(GU16)]] kernel void moe_gu_m4_t<FMT_ID, 16u, MoEExpertTile16M4>( \
    device const half*, device const uint8_t*, device const uint8_t*, \
    device const MoEExpertTile16M4*, device half*, device const uint32_t*, \
    constant MoEGroupedGateUpParamsM4&, uint2, uint); \
  template [[host_name(DN16)]] kernel void moe_dn_m4_t<FMT_ID, 16u, MoEExpertTile16M4>( \
    device const half*, device const uint8_t*, \
    device const MoEExpertTile16M4*, device const uint32_t*, device atomic_float*, device const uint32_t*, \
    constant MoEGroupedDownParamsM4&, uint2, uint); \
  template [[host_name(GU32)]] kernel void moe_gu_m4_t<FMT_ID, 32u, MoEExpertTile32M4>( \
    device const half*, device const uint8_t*, device const uint8_t*, \
    device const MoEExpertTile32M4*, device half*, device const uint32_t*, \
    constant MoEGroupedGateUpParamsM4&, uint2, uint); \
  template [[host_name(DN32)]] kernel void moe_dn_m4_t<FMT_ID, 32u, MoEExpertTile32M4>( \
    device const half*, device const uint8_t*, \
    device const MoEExpertTile32M4*, device const uint32_t*, device atomic_float*, device const uint32_t*, \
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

// MARK: - Metal 4 GQA-Grouped Tiled FlashAttention (FP16 KV, headDim == 256, M=16, BK_KV=32)
// 1 Threadgroup (128 threads, 15.2 KiB smem) = 1 KV head × (16 / gqaGroup) query tokens × gqaGroup Q heads = 16 Q rows:
// - Q[16, 256] を scaled FP16 で SRAM へ 1 回常駐（KV ループ内の Q 再読出ゼロ）
// - Q@K^T (4× matmul2d 16x32x64) と P@V (4× matmul2d 16x64x32) を Neural Accelerator で直接実行
// - K/V を 16 Q rows で共有再利用し、pp256〜pp2048 の Full Attention を 5〜10 倍高速化する。
struct GQAM4Params {
  uint seqLen;
  uint numQHeads;
  uint numKVHeads;
  uint headDim;
  uint totalKVLen;
  uint pastLen;
  float scale;
  uint kvMode;
  uint qOffset;
  uint kByteOffset;
  uint vByteOffset;
  uint outOffset;
  uint numSplits;
  uint budgetGroups;
  uint compressRatio;
  uint selectedStride;
};

kernel void gqa_attention_m4_f16kv_f32(
    device const float* qData [[buffer(0)]],
    device const uint8_t* kBytes [[buffer(1)]],
    device const uint8_t* vBytes [[buffer(2)]],
    device float* outData [[buffer(3)]],
    constant GQAM4Params& pc [[buffer(4)]],
    uint2 tgId [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
  uint kh = tgId.x;
  uint gqaGroup = pc.numQHeads / pc.numKVHeads;
  uint bq = 16u / gqaGroup;
  uint q0 = tgId.y * bq;
  if (kh >= pc.numKVHeads || q0 >= pc.seqLen) return;

  threadgroup half Qs[16u * 256u];
  threadgroup half KVs[32u * 64u];
  threadgroup float Ss[16u * 32u];
  threadgroup half Ps[16u * 32u];
  threadgroup float sRowM[16u];
  threadgroup float sRowL[16u];
  threadgroup float sRowAlpha[16u];

  // 1. Q[16, 256] を pc.scale 乗算済み half4 で SRAM 常駐
  threadgroup half4* Qs4 = reinterpret_cast<threadgroup half4*>(Qs);
  for (uint idx4 = tid; idx4 < 1024u; idx4 += 128u) {
    uint m = idx4 >> 6u;
    uint d = (idx4 & 63u) << 2u;
    uint qi = q0 + (m / gqaGroup);
    uint qh = kh * gqaGroup + (m % gqaGroup);
    if (qi < pc.seqLen) {
      device const float* qp = qData + pc.qOffset + (size_t(qi) * size_t(pc.numQHeads) + size_t(qh)) * 256u + d;
      Qs4[idx4] = half4(float4(*reinterpret_cast<device const packed_float4*>(qp)) * pc.scale);
    } else {
      Qs4[idx4] = half4(0.0h);
    }
  }
  if (tid < 16u) {
    sRowM[tid] = -INFINITY;
    sRowL[tid] = 0.0f;
    sRowAlpha[tid] = 1.0f;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  constexpr auto descQK = matmul2d_descriptor(
    16, 32, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  constexpr auto descPV = matmul2d_descriptor(
    16, 64, 32, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<descQK, execution_simdgroups<4>> opQK;
  matmul2d<descPV, execution_simdgroups<4>> opPV;

  auto tQFull = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(Qs, dextents<int32_t, 2>(256, 16));
  auto tK = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(KVs, dextents<int32_t, 2>(64, 32));
  auto tV = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(KVs, dextents<int32_t, 2>(64, 32));
  auto tPs = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(Ps, dextents<int32_t, 2>(32, 16));
  auto tSs = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(Ss, dextents<int32_t, 2>(32, 16));

  auto sT = opQK.template get_destination_cooperative_tensor<decltype(tQFull.slice(0, 0)), decltype(tK), float>();
  auto o0 = opPV.template get_destination_cooperative_tensor<decltype(tPs), decltype(tV), float>();
  auto o1 = opPV.template get_destination_cooperative_tensor<decltype(tPs), decltype(tV), float>();
  auto o2 = opPV.template get_destination_cooperative_tensor<decltype(tPs), decltype(tV), float>();
  auto o3 = opPV.template get_destination_cooperative_tensor<decltype(tPs), decltype(tV), float>();
  for (uint16_t i = 0; i < o0.get_capacity(); ++i) {
    if (o0.is_valid_element(i)) { o0[i] = 0.0f; o1[i] = 0.0f; o2[i] = 0.0f; o3[i] = 0.0f; }
  }

  device const half* kHalf = reinterpret_cast<device const half*>(kBytes + pc.kByteOffset);
  device const half* vHalf = reinterpret_cast<device const half*>(vBytes + pc.vByteOffset);
  uint lastQI = min(q0 + bq - 1u, pc.seqLen - 1u);
  uint maxValidKV = min(pc.pastLen + lastQI + 1u, pc.totalKVLen);
  threadgroup half4* KVs4 = reinterpret_cast<threadgroup half4*>(KVs);

  uint mRow = tid >> 3u;
  uint lane8 = tid & 7u;
  uint mQI = q0 + (mRow / gqaGroup);
  uint rowCausalLimit = (mQI < pc.seqLen) ? min(pc.pastLen + mQI + 1u, pc.totalKVLen) : 0u;

  for (uint kv0 = 0u; kv0 < maxValidKV; kv0 += 32u) {
    // 2. S[16, 32] = Q[16, 256] @ K[kv0..kv0+31, 256]^T
    for (uint16_t i = 0; i < sT.get_capacity(); ++i) {
      if (sT.is_valid_element(i)) sT[i] = 0.0f;
    }
    for (uint dOff = 0u; dOff < 256u; dOff += 64u) {
      for (uint idx4 = tid; idx4 < 512u; idx4 += 128u) {
        uint lk = idx4 >> 4u;
        uint ld = (idx4 & 15u) << 2u;
        uint gkv = kv0 + lk;
        if (gkv < maxValidKV) {
          device const half* kp = kHalf + (size_t(gkv) * size_t(pc.numKVHeads) + size_t(kh)) * 256u + dOff + ld;
          KVs4[idx4] = *reinterpret_cast<device const half4*>(kp);
        } else {
          KVs4[idx4] = half4(0.0h);
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      auto sQ = tQFull.slice(int(dOff), 0);
      opQK.run(sQ, tK, sT);
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    sT.store(tSs);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 3. Causal Mask + Online Softmax (8 threads/row, 3-step butterfly, zero barrier)
    uint cBase = lane8 << 2u;
    float sc0 = ((kv0 + cBase + 0u) < rowCausalLimit) ? Ss[mRow * 32u + cBase + 0u] : -INFINITY;
    float sc1 = ((kv0 + cBase + 1u) < rowCausalLimit) ? Ss[mRow * 32u + cBase + 1u] : -INFINITY;
    float sc2 = ((kv0 + cBase + 2u) < rowCausalLimit) ? Ss[mRow * 32u + cBase + 2u] : -INFINITY;
    float sc3 = ((kv0 + cBase + 3u) < rowCausalLimit) ? Ss[mRow * 32u + cBase + 3u] : -INFINITY;
    float tileMax = max(max(sc0, sc1), max(sc2, sc3));
    tileMax = max(tileMax, simd_shuffle_xor(tileMax, 4u));
    tileMax = max(tileMax, simd_shuffle_xor(tileMax, 2u));
    tileMax = max(tileMax, simd_shuffle_xor(tileMax, 1u));

    float mOld = sRowM[mRow];
    float mNew = max(mOld, tileMax);
    float alpha = (mNew == -INFINITY) ? 0.0f : exp(mOld - mNew);
    float p0 = (sc0 == -INFINITY) ? 0.0f : exp(sc0 - mNew);
    float p1 = (sc1 == -INFINITY) ? 0.0f : exp(sc1 - mNew);
    float p2 = (sc2 == -INFINITY) ? 0.0f : exp(sc2 - mNew);
    float p3 = (sc3 == -INFINITY) ? 0.0f : exp(sc3 - mNew);
    *reinterpret_cast<threadgroup half4*>(Ps + mRow * 32u + cBase) = half4(p0, p1, p2, p3);

    float tileSum = (p0 + p1) + (p2 + p3);
    tileSum += simd_shuffle_xor(tileSum, 4u);
    tileSum += simd_shuffle_xor(tileSum, 2u);
    tileSum += simd_shuffle_xor(tileSum, 1u);
    if (lane8 == 0u) {
      sRowM[mRow] = mNew;
      sRowL[mRow] = fma(sRowL[mRow], alpha, tileSum);
      sRowAlpha[mRow] = alpha;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 4. Rescale running O accumulators (kv0 > 0)
    if (kv0 > 0u) {
      for (uint16_t i = 0; i < o0.get_capacity(); ++i) {
        if (o0.is_valid_element(i)) {
          float a = sRowAlpha[uint(o0.get_multidimensional_index(i)[1])];
          o0[i] *= a; o1[i] *= a; o2[i] *= a; o3[i] *= a;
        }
      }
    }

    // 5. O += P[16, 32] @ V[kv0..kv0+31, 256] (4× 64-dim slices)
    for (uint sIdx = 0u; sIdx < 4u; ++sIdx) {
      uint dOff = sIdx * 64u;
      for (uint idx4 = tid; idx4 < 512u; idx4 += 128u) {
        uint lk = idx4 >> 4u;
        uint ld = (idx4 & 15u) << 2u;
        uint gkv = kv0 + lk;
        if (gkv < maxValidKV) {
          device const half* vp = vHalf + (size_t(gkv) * size_t(pc.numKVHeads) + size_t(kh)) * 256u + dOff + ld;
          KVs4[idx4] = *reinterpret_cast<device const half4*>(vp);
        } else {
          KVs4[idx4] = half4(0.0h);
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (sIdx == 0u) { opPV.run(tPs, tV, o0); }
      else if (sIdx == 1u) { opPV.run(tPs, tV, o1); }
      else if (sIdx == 2u) { opPV.run(tPs, tV, o2); }
      else { opPV.run(tPs, tV, o3); }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }

  // 6. 正規化 + KVs (4 KiB = 16x64 float) 経由でコアレスド書き出し
  for (uint16_t i = 0; i < o0.get_capacity(); ++i) {
    if (o0.is_valid_element(i)) {
      float lv = sRowL[uint(o0.get_multidimensional_index(i)[1])];
      float invL = (lv > 0.0f) ? (1.0f / lv) : 0.0f;
      o0[i] *= invL; o1[i] *= invL; o2[i] *= invL; o3[i] *= invL;
    }
  }

  threadgroup float* Os = reinterpret_cast<threadgroup float*>(KVs);
  auto tOs = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(Os, dextents<int32_t, 2>(64, 16));
  for (uint sIdx = 0u; sIdx < 4u; ++sIdx) {
    if (sIdx == 0u) { o0.store(tOs); }
    else if (sIdx == 1u) { o1.store(tOs); }
    else if (sIdx == 2u) { o2.store(tOs); }
    else { o3.store(tOs); }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint dOff = sIdx * 64u;
    for (uint idx4 = tid; idx4 < 256u; idx4 += 128u) {
      uint m = idx4 >> 4u;
      uint ld = (idx4 & 15u) << 2u;
      uint qi = q0 + (m / gqaGroup);
      uint qh = kh * gqaGroup + (m % gqaGroup);
      if (qi < pc.seqLen) {
        device float* dst = outData + pc.outOffset + (size_t(qi) * size_t(pc.numQHeads) + size_t(qh)) * 256u + dOff + ld;
        *reinterpret_cast<device packed_float4*>(dst) = packed_float4(
          Os[m * 64u + ld + 0u], Os[m * 64u + ld + 1u], Os[m * 64u + ld + 2u], Os[m * 64u + ld + 3u]);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}
