// Apple Silicon Hardware Matrix (simdgroup_half8x8 -> simdgroup_float8x8) Tiled GEMM Kernels
// フォーマットごとにテンプレート特殊化（[[host_name]]）することでデクォンタイズの動的分岐と
// レジスタスピルを完全に排除し、Apple M5 の行列エンジン占有率を最大化する。

inline void iq_unpack4_half(uint gWord, uint s4, float scale, threadgroup half* dst) {
  float a0 = float(gWord & 0xFFu);
  float a1 = float((gWord >> 8u) & 0xFFu);
  float a2 = float((gWord >> 16u) & 0xFFu);
  float a3 = float((gWord >> 24u) & 0xFFu);
  dst[0] = half(scale * (((s4 & 1u) != 0u) ? -a0 : a0));
  dst[1] = half(scale * (((s4 & 2u) != 0u) ? -a1 : a1));
  dst[2] = half(scale * (((s4 & 4u) != 0u) ? -a2 : a2));
  dst[3] = half(scale * (((s4 & 8u) != 0u) ? -a3 : a3));
}

template <uint kFmt>
inline void dequant16_to_half_t(
    device const uint8_t* wRow,
    uint k0,
    uint halfSide,
    device const uint32_t* iqGrid,
    threadgroup half* dst) {
  uint kStart = k0 + halfSide * 16u;
  if (kFmt == 3u) { // Q8_0
    uint b = k0 >> 5u;
    device const uint8_t* blk = wRow + b * 34u;
    half d = *reinterpret_cast<device const half*>(blk);
    device const int8_t* qs = reinterpret_cast<device const int8_t*>(blk + 2u + halfSide * 16u);
    for (uint i = 0u; i < 16u; ++i) dst[i] = d * half(qs[i]);
  } else if (kFmt == 4u) { // Q4_K
    uint b = k0 >> 8u;
    uint kIn = k0 & 255u;
    uint sp = kIn >> 6u;
    uint isHi = (kIn >> 5u) & 1u;
    device const uint8_t* blk = wRow + b * 144u;
    uint sc, m;
    get_scale_min_k4(sp * 2u + isHi, blk + 4u, sc, m);
    half dl = half(float(*reinterpret_cast<device const half*>(blk)) * float(sc));
    half ml = half(float(*reinterpret_cast<device const half*>(blk + 2u)) * float(m));
    device const uint32_t* q32 = reinterpret_cast<device const uint32_t*>(blk + 16u + sp * 32u + halfSide * 16u);
    if (isHi == 0u) {
      for (uint i = 0u; i < 4u; ++i) {
        uint32_t qw = q32[i];
        dst[i * 4u + 0u] = fma(dl, half(qw & 0x0Fu), -ml);
        dst[i * 4u + 1u] = fma(dl, half((qw >> 8u) & 0x0Fu), -ml);
        dst[i * 4u + 2u] = fma(dl, half((qw >> 16u) & 0x0Fu), -ml);
        dst[i * 4u + 3u] = fma(dl, half((qw >> 24u) & 0x0Fu), -ml);
      }
    } else {
      for (uint i = 0u; i < 4u; ++i) {
        uint32_t qw = q32[i];
        dst[i * 4u + 0u] = fma(dl, half((qw >> 4u) & 0x0Fu), -ml);
        dst[i * 4u + 1u] = fma(dl, half((qw >> 12u) & 0x0Fu), -ml);
        dst[i * 4u + 2u] = fma(dl, half((qw >> 20u) & 0x0Fu), -ml);
        dst[i * 4u + 3u] = fma(dl, half((qw >> 28u) & 0x0Fu), -ml);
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
    half dl = half(float(*reinterpret_cast<device const half*>(blk)) * float(sc));
    half ml = half(float(*reinterpret_cast<device const half*>(blk + 2u)) * float(m));
    device const uint8_t* qh = blk + 16u + halfSide * 16u;
    device const uint8_t* ql = blk + 48u + sp * 32u + halfSide * 16u;
    uint8_t uBit = uint8_t(1u << (sp * 2u + isHi));
    if (isHi == 0u) {
      for (uint i = 0u; i < 16u; ++i) {
        uint v = (ql[i] & 0x0Fu) + ((qh[i] & uBit) != 0u ? 16u : 0u);
        dst[i] = fma(dl, half(v), -ml);
      }
    } else {
      for (uint i = 0u; i < 16u; ++i) {
        uint v = (ql[i] >> 4u) + ((qh[i] & uBit) != 0u ? 16u : 0u);
        dst[i] = fma(dl, half(v), -ml);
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
    half dsc = half(d * float(scv));
    uint qhShift = quad * 2u;
    if (quad < 2u) {
      for (uint i = 0u; i < 16u; ++i) {
        int q = int((ql[i] & 0x0Fu) | (((qh[i] >> qhShift) & 3u) << 4u)) - 32;
        dst[i] = dsc * half(q);
      }
    } else {
      for (uint i = 0u; i < 16u; ++i) {
        int q = int((ql[i] >> 4u) | (((qh[i] >> qhShift) & 3u) << 4u)) - 32;
        dst[i] = dsc * half(q);
      }
    }
  } else if (kFmt == 10u) { // IQ4_XS
    uint b = k0 >> 8u;
    uint ib = (k0 & 255u) >> 5u;
    device const uint8_t* blk = wRow + b * 136u;
    float d = float(*reinterpret_cast<device const half*>(blk));
    uint scalesH = read_u16_le(blk + 2u);
    uint lowNib = (blk[4u + (ib >> 1u)] >> (4u * (ib & 1u))) & 0x0Fu;
    uint highBits = ((scalesH >> (2u * ib)) & 0x03u) << 4u;
    half dl = half(d * float(int(lowNib | highBits) - 32));
    device const uint8_t* q = blk + 8u + ib * 16u;
    if (halfSide == 0u) {
      for (uint i = 0u; i < 16u; ++i) dst[i] = dl * half(kIQ4NLValues[q[i] & 0x0Fu]);
    } else {
      for (uint i = 0u; i < 16u; ++i) dst[i] = dl * half(kIQ4NLValues[q[i] >> 4u]);
    }
  } else if (kFmt == 9u) { // IQ4_NL
    uint b = k0 >> 5u;
    device const uint8_t* blk = wRow + b * 18u;
    half d = *reinterpret_cast<device const half*>(blk);
    device const uint8_t* q = blk + 2u;
    if (halfSide == 0u) {
      for (uint i = 0u; i < 16u; ++i) dst[i] = d * half(kIQ4NLValues[q[i] & 0x0Fu]);
    } else {
      for (uint i = 0u; i < 16u; ++i) dst[i] = d * half(kIQ4NLValues[q[i] >> 4u]);
    }
  } else if (kFmt == 14u) { // IQ3_XXS
    uint b = k0 >> 8u;
    uint ib32 = (k0 & 255u) >> 5u;
    device const uint8_t* blk = wRow + b * 98u;
    float d = float(*reinterpret_cast<device const half*>(blk));
    uint32_t aux32 = read_u32_le(blk + 66u + ib32 * 4u);
    float scale = d * (0.5f + float(aux32 >> 28u)) * 0.5f;
    uint l0 = halfSide * 2u;
    for (uint ll = 0u; ll < 2u; ++ll) {
      uint l = l0 + ll;
      uint q16 = read_u16_le(blk + 2u + ib32 * 8u + (l << 1u));
      uint gLo = iqGrid[3584u + (q16 & 0xFFu)];
      uint gHi = iqGrid[3584u + (q16 >> 8u)];
      uint signs = iq_expand_ksign7(aux32 >> (7u * l));
      iq_unpack4_half(gLo, signs & 0x0Fu, scale, dst + ll * 8u);
      iq_unpack4_half(gHi, signs >> 4u, scale, dst + ll * 8u + 4u);
    }
  } else if (kFmt == 15u) { // IQ3_S
    uint b = k0 >> 8u;
    uint ib32 = (k0 & 255u) >> 5u;
    device const uint8_t* blk = wRow + b * 110u;
    float d = float(*reinterpret_cast<device const half*>(blk));
    uint8_t scByte = blk[106u + (ib32 >> 1u)];
    uint scNib = ((ib32 & 1u) != 0u) ? (scByte >> 4u) : (scByte & 0x0Fu);
    float scale = d * float(1u + 2u * scNib);
    uint8_t qh = blk[66u + ib32];
    uint l0 = halfSide * 2u;
    for (uint ll = 0u; ll < 2u; ++ll) {
      uint l = l0 + ll;
      uint q16 = read_u16_le(blk + 2u + ib32 * 8u + (l << 1u));
      uint gIdx0 = (q16 & 0xFFu) | ((uint(qh) << (8u - 2u * l)) & 256u);
      uint gIdx1 = (q16 >> 8u) | ((uint(qh) << (7u - 2u * l)) & 256u);
      uint gLo = iqGrid[3840u + gIdx0];
      uint gHi = iqGrid[3840u + gIdx1];
      uint signs = blk[74u + ib32 * 4u + l];
      iq_unpack4_half(gLo, signs & 0x0Fu, scale, dst + ll * 8u);
      iq_unpack4_half(gHi, signs >> 4u, scale, dst + ll * 8u + 4u);
    }
  } else if (kFmt == 13u) { // IQ2_S
    uint b = k0 >> 8u;
    uint ib32 = (k0 & 255u) >> 5u;
    device const uint8_t* blk = wRow + b * 82u;
    float d = float(*reinterpret_cast<device const half*>(blk));
    uint8_t scByte = blk[74u + ib32];
    float scale = d * (0.5f + float(halfSide != 0u ? (scByte >> 4u) : (scByte & 0x0Fu))) * 0.25f;
    uint8_t qh = blk[66u + ib32];
    uint l0 = halfSide * 2u;
    for (uint ll = 0u; ll < 2u; ++ll) {
      uint l = l0 + ll;
      uint qLo = blk[2u + ib32 * 4u + l];
      uint gIdx = qLo | ((uint(qh) << (8u - 2u * l)) & 0x300u);
      uint gLo = iqGrid[1536u + (gIdx << 1u)];
      uint gHi = iqGrid[1536u + (gIdx << 1u) + 1u];
      uint signs = blk[34u + ib32 * 4u + l];
      iq_unpack4_half(gLo, signs & 0x0Fu, scale, dst + ll * 8u);
      iq_unpack4_half(gHi, signs >> 4u, scale, dst + ll * 8u + 4u);
    }
  } else if (kFmt == 0u) { // F32
    device const float* wf = reinterpret_cast<device const float*>(wRow) + kStart;
    for (uint i = 0u; i < 16u; ++i) dst[i] = half(wf[i]);
  } else if (kFmt == 1u) { // F16
    device const half* wh = reinterpret_cast<device const half*>(wRow) + kStart;
    for (uint i = 0u; i < 16u; ++i) dst[i] = wh[i];
  } else if (kFmt == 2u) { // BF16
    device const uint16_t* wb = reinterpret_cast<device const uint16_t*>(wRow) + kStart;
    for (uint i = 0u; i < 16u; ++i) dst[i] = half(as_type<float>(uint32_t(wb[i]) << 16u));
  }
}

struct GemmSGParams {
  uint rows;
  uint outFeatures;
  uint inFeatures;
  uint rowByteSize;
  uint formatCode;
  uint xOffset;
  uint wByteOffset;
  uint yOffset;
};

// テンプレート特殊化 Dense Prefill Tiled GEMM: BM=64, BN=64, BK=32, 8 simdgroups (4x2), 256 threads/TG.
// tid 0..127 が As[64x32] をロード、tid 128..255 が Bs[64x32] を並列デクォンタイズし、
// 重み DRAM 帯域を 64 分の 1 に圧縮。内部タイルは直接 simdgroup_store、端タイルは smem 再利用で 9.2 KiB のみ使用。
template <uint kFmt>
kernel void gemm_quant_sg_t(
    device const float* xData [[buffer(0)]],
    device const uint8_t* wBytes [[buffer(1)]],
    device float* yData [[buffer(2)]],
    device const uint32_t* iqGrid [[buffer(3)]],
    constant GemmSGParams& pc [[buffer(4)]],
    uint2 tgId [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simdId [[simdgroup_index_in_threadgroup]]) {
  uint c0 = tgId.x * 64u;
  uint r0 = tgId.y * 64u;
  if (c0 >= pc.outFeatures || r0 >= pc.rows) return;

  constexpr uint kStride = 36u;
  // 共有メモリを As[64*36] + Bs[64*36] = 4608 halfs = 9216 bytes (= 2304 floats) に集約し、
  // 端タイル Epilogue 時は先頭 2048 floats (32x64) として再利用する。
  threadgroup half smem[128u * kStride];
  threadgroup half* As = smem;
  threadgroup half* Bs = smem + 64u * kStride;

  uint sgRow = simdId >> 1u; // 0..3 (各 16 行 = 2x8)
  uint sgCol = simdId & 1u;  // 0..1 (各 32 列 = 4x8)

  simdgroup_float8x8 acc[2][4];
  for (uint mi = 0u; mi < 2u; ++mi) {
    for (uint ni = 0u; ni < 4u; ++ni) {
      acc[mi][ni] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }
  }

  // tid 0..127 -> A [64, 32] (各スレッド 16 要素 = 2 threads/row)
  // tid 128..255 -> B [64, 32] (各スレッド 16 要素 = 2 threads/row)
  bool isLoaderA = (tid < 128u);
  uint localTid = tid & 127u;
  uint rowLocal = localTid >> 1u; // 0..63
  uint halfSide = localTid & 1u;  // 0 or 1

  bool aRowValid = (r0 + rowLocal) < pc.rows;
  bool bRowValid = (c0 + rowLocal) < pc.outFeatures;
  device const float* xRowPtr = xData + pc.xOffset + size_t(min(r0 + rowLocal, pc.rows - 1u)) * size_t(pc.inFeatures);
  device const uint8_t* wRowPtr = wBytes + size_t(pc.wByteOffset) + size_t(min(c0 + rowLocal, pc.outFeatures - 1u)) * size_t(pc.rowByteSize);

  for (uint k0 = 0u; k0 < pc.inFeatures; k0 += 32u) {
    if (isLoaderA) {
      threadgroup half* aDst = As + rowLocal * kStride + halfSide * 16u;
      if (aRowValid) {
        device const float* src = xRowPtr + k0 + halfSide * 16u;
        for (uint i = 0u; i < 16u; ++i) aDst[i] = half(src[i]);
      } else {
        for (uint i = 0u; i < 16u; ++i) aDst[i] = half(0.0h);
      }
    } else {
      threadgroup half* bDst = Bs + rowLocal * kStride + halfSide * 16u;
      if (bRowValid) {
        dequant16_to_half_t<kFmt>(wRowPtr, k0, halfSide, iqGrid, bDst);
      } else {
        for (uint i = 0u; i < 16u; ++i) bDst[i] = half(0.0h);
      }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint kk = 0u; kk < 32u; kk += 8u) {
      simdgroup_half8x8 ma0, ma1;
      simdgroup_load(ma0, As + (sgRow * 16u + 0u) * kStride + kk, kStride);
      simdgroup_load(ma1, As + (sgRow * 16u + 8u) * kStride + kk, kStride);

      simdgroup_half8x8 mb0, mb1, mb2, mb3;
      simdgroup_load(mb0, Bs + (sgCol * 32u + 0u) * kStride + kk, kStride, ulong2(0, 0), true);
      simdgroup_load(mb1, Bs + (sgCol * 32u + 8u) * kStride + kk, kStride, ulong2(0, 0), true);
      simdgroup_load(mb2, Bs + (sgCol * 32u + 16u) * kStride + kk, kStride, ulong2(0, 0), true);
      simdgroup_load(mb3, Bs + (sgCol * 32u + 24u) * kStride + kk, kStride, ulong2(0, 0), true);

      simdgroup_multiply_accumulate(acc[0][0], ma0, mb0, acc[0][0]);
      simdgroup_multiply_accumulate(acc[0][1], ma0, mb1, acc[0][1]);
      simdgroup_multiply_accumulate(acc[0][2], ma0, mb2, acc[0][2]);
      simdgroup_multiply_accumulate(acc[0][3], ma0, mb3, acc[0][3]);
      simdgroup_multiply_accumulate(acc[1][0], ma1, mb0, acc[1][0]);
      simdgroup_multiply_accumulate(acc[1][1], ma1, mb1, acc[1][1]);
      simdgroup_multiply_accumulate(acc[1][2], ma1, mb2, acc[1][2]);
      simdgroup_multiply_accumulate(acc[1][3], ma1, mb3, acc[1][3]);
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  // 高速 Epilogue: 内部タイルは直接 device メモリへ simdgroup_store（バリア・共有メモリ往復ゼロ！）
  if ((r0 + 64u) <= pc.rows && (c0 + 64u) <= pc.outFeatures) {
    for (uint mi = 0u; mi < 2u; ++mi) {
      uint gr = r0 + sgRow * 16u + mi * 8u;
      for (uint ni = 0u; ni < 4u; ++ni) {
        uint gc = c0 + sgCol * 32u + ni * 8u;
        simdgroup_store(
          acc[mi][ni],
          yData + pc.yOffset + size_t(gr) * size_t(pc.outFeatures) + gc,
          pc.outFeatures
        );
      }
    }
    return;
  }

  // 端タイルフォールバック: smem を 32x64 float バッファとして上半分・下半分の 2 回に分けて安全書き出し。
  threadgroup float* Cs = reinterpret_cast<threadgroup float*>(smem);
  for (uint halfM = 0u; halfM < 2u; ++halfM) {
    if ((sgRow >> 1u) == halfM) {
      uint localSgRow = sgRow & 1u;
      for (uint mi = 0u; mi < 2u; ++mi) {
        for (uint ni = 0u; ni < 4u; ++ni) {
          uint sr = localSgRow * 16u + mi * 8u;
          uint sc = sgCol * 32u + ni * 8u;
          simdgroup_store(acc[mi][ni], Cs + sr * 64u + sc, 64u);
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint idx = tid; idx < 32u * 64u; idx += 256u) {
      uint lr = idx >> 6u;
      uint lc = idx & 63u;
      uint gr = r0 + halfM * 32u + lr;
      uint gc = c0 + lc;
      if (gr < pc.rows && gc < pc.outFeatures) {
        yData[pc.yOffset + size_t(gr) * size_t(pc.outFeatures) + gc] = Cs[idx];
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

#define INSTANTIATE_DENSE_GEMM(FMT_ID, NAME) \
  template [[host_name(NAME)]] kernel void gemm_quant_sg_t<FMT_ID>( \
    device const float*, device const uint8_t*, device float*, device const uint32_t*, \
    constant GemmSGParams&, uint2, uint, uint);

INSTANTIATE_DENSE_GEMM(0u, "gemm_sg_f32")
INSTANTIATE_DENSE_GEMM(1u, "gemm_sg_f16")
INSTANTIATE_DENSE_GEMM(2u, "gemm_sg_bf16")
INSTANTIATE_DENSE_GEMM(3u, "gemm_sg_q8_0")
INSTANTIATE_DENSE_GEMM(4u, "gemm_sg_q4_k")
INSTANTIATE_DENSE_GEMM(5u, "gemm_sg_q5_k")
INSTANTIATE_DENSE_GEMM(6u, "gemm_sg_q6_k")
INSTANTIATE_DENSE_GEMM(9u, "gemm_sg_iq4_nl")
INSTANTIATE_DENSE_GEMM(10u, "gemm_sg_iq4_xs")
INSTANTIATE_DENSE_GEMM(13u, "gemm_sg_iq2_s")
INSTANTIATE_DENSE_GEMM(14u, "gemm_sg_iq3_xxs")
INSTANTIATE_DENSE_GEMM(15u, "gemm_sg_iq3_s")

// MARK: - Grouped MoE Prefill (BM=16, BN=64, テンプレート特殊化でレジスタスピルゼロ・高占有率!)

struct MoEExpertTile16 {
  uint expertIdx;
  uint count;
  uint tokens[16];
  uint slots[16];
};

struct MoETileBuildParams {
  uint seqLen;
  uint topK;
  uint numExperts;
  uint gateUpGridX;
  uint downGridX;
};

struct DispatchIndirectArgs {
  uint x;
  uint y;
  uint z;
};

kernel void moe_build_expert_tiles_f32(
    device const uint32_t* topkPacked [[buffer(0)]],
    device MoEExpertTile16* tiles [[buffer(1)]],
    device DispatchIndirectArgs* indirectGateUp [[buffer(2)]],
    device DispatchIndirectArgs* indirectDown [[buffer(3)]],
    constant MoETileBuildParams& pc [[buffer(4)]],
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
      uint nt = (c + 15u) >> 4u;
      tileStarts[e] = runningTiles;
      for (uint ti = 0u; ti < nt; ++ti) {
        uint tileIdx = runningTiles + ti;
        tiles[tileIdx].expertIdx = e;
        tiles[tileIdx].count = min(16u, c - ti * 16u);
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
      uint tileIdx = tileStarts[e] + (pos >> 4u);
      uint localPos = pos & 15u;
      tiles[tileIdx].tokens[localPos] = tok;
      tiles[tileIdx].slots[localPos] = s;
    }
  }
}

struct MoEGroupedGateUpParams {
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

// BM=16, BN=64, BK=32, 4 simdgroups (2x2: 各 SG が 8行×32列 -> accG[4] + accU[4] = 計 8 タイルのみ、レジスタスピルゼロ！)
template <uint kFmt>
kernel void moe_grouped_gu_sg_t(
    device const float* xData [[buffer(0)]],
    device const uint8_t* gateBytes [[buffer(1)]],
    device const uint8_t* upBytes [[buffer(2)]],
    device const MoEExpertTile16* tiles [[buffer(3)]],
    device float* yData [[buffer(4)]],
    device const uint32_t* iqGrid [[buffer(5)]],
    constant MoEGroupedGateUpParams& pc [[buffer(6)]],
    uint2 tgId [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simdId [[simdgroup_index_in_threadgroup]]) {
  uint c0 = tgId.x * 64u;
  uint tileIdx = tgId.y;
  if (c0 >= pc.outFeatures) return;

  device const MoEExpertTile16& tile = tiles[tileIdx];
  uint mCount = tile.count;
  uint expertIdx = tile.expertIdx;
  if (mCount == 0u) return;

  constexpr uint kStride = 36u;
  threadgroup half As[16u * kStride];
  threadgroup half Bs[64u * kStride];
  threadgroup uint sTok[16];
  threadgroup uint sSlot[16];

  if (tid < 16u) {
    sTok[tid] = (tid < mCount) ? tile.tokens[tid] : 0u;
    sSlot[tid] = (tid < mCount) ? tile.slots[tid] : 0u;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  uint sgRow = simdId >> 1u; // 0 or 1 (each handles 8 rows)
  uint sgCol = simdId & 1u;  // 0 or 1 (each handles 32 cols = 4x8)

  simdgroup_float8x8 accG[4];
  simdgroup_float8x8 accU[4];
  for (uint ni = 0u; ni < 4u; ++ni) {
    accG[ni] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    accU[ni] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  }

  uint aRowLocal = tid >> 3u;       // 0..15 (8 threads/row -> 4 elems/thread)
  uint aColBase = (tid & 7u) << 2u; // 0, 4, 8, ..., 28
  uint bRowLocal = tid >> 1u;       // 0..63
  uint bHalfSide = tid & 1u;

  bool aRowValid = aRowLocal < mCount;
  bool bRowValid = (c0 + bRowLocal) < pc.outFeatures;
  device const float* xRowPtr = xData + pc.xOffset + size_t(sTok[aRowLocal]) * size_t(pc.inFeatures);
  uint clampedCol = min(c0 + bRowLocal, pc.outFeatures - 1u);
  device const uint8_t* gRowPtr = gateBytes + size_t(pc.gateByteOffset)
    + size_t(expertIdx) * size_t(pc.gateExpertStride)
    + size_t(clampedCol) * size_t(pc.gateRowByteSize);
  device const uint8_t* uRowPtr = upBytes + size_t(pc.upByteOffset)
    + size_t(expertIdx) * size_t(pc.upExpertStride)
    + size_t(clampedCol) * size_t(pc.upRowByteSize);

  for (uint k0 = 0u; k0 < pc.inFeatures; k0 += 32u) {
    threadgroup half* aDst = As + aRowLocal * kStride + aColBase;
    if (aRowValid) {
      device const float* src = xRowPtr + k0 + aColBase;
      aDst[0] = half(src[0]); aDst[1] = half(src[1]); aDst[2] = half(src[2]); aDst[3] = half(src[3]);
    } else {
      aDst[0] = half(0.0h); aDst[1] = half(0.0h); aDst[2] = half(0.0h); aDst[3] = half(0.0h);
    }

    threadgroup half* bDst = Bs + bRowLocal * kStride + bHalfSide * 16u;
    if (bRowValid) {
      dequant16_to_half_t<kFmt>(gRowPtr, k0, bHalfSide, iqGrid, bDst);
    } else {
      for (uint i = 0u; i < 16u; ++i) bDst[i] = half(0.0h);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint kk = 0u; kk < 32u; kk += 8u) {
      simdgroup_half8x8 ma, mb0, mb1, mb2, mb3;
      simdgroup_load(ma, As + (sgRow * 8u) * kStride + kk, kStride);
      simdgroup_load(mb0, Bs + (sgCol * 32u + 0u) * kStride + kk, kStride, ulong2(0, 0), true);
      simdgroup_load(mb1, Bs + (sgCol * 32u + 8u) * kStride + kk, kStride, ulong2(0, 0), true);
      simdgroup_load(mb2, Bs + (sgCol * 32u + 16u) * kStride + kk, kStride, ulong2(0, 0), true);
      simdgroup_load(mb3, Bs + (sgCol * 32u + 24u) * kStride + kk, kStride, ulong2(0, 0), true);
      simdgroup_multiply_accumulate(accG[0], ma, mb0, accG[0]);
      simdgroup_multiply_accumulate(accG[1], ma, mb1, accG[1]);
      simdgroup_multiply_accumulate(accG[2], ma, mb2, accG[2]);
      simdgroup_multiply_accumulate(accG[3], ma, mb3, accG[3]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (bRowValid) {
      dequant16_to_half_t<kFmt>(uRowPtr, k0, bHalfSide, iqGrid, bDst);
    } else {
      for (uint i = 0u; i < 16u; ++i) bDst[i] = half(0.0h);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint kk = 0u; kk < 32u; kk += 8u) {
      simdgroup_half8x8 ma, mb0, mb1, mb2, mb3;
      simdgroup_load(ma, As + (sgRow * 8u) * kStride + kk, kStride);
      simdgroup_load(mb0, Bs + (sgCol * 32u + 0u) * kStride + kk, kStride, ulong2(0, 0), true);
      simdgroup_load(mb1, Bs + (sgCol * 32u + 8u) * kStride + kk, kStride, ulong2(0, 0), true);
      simdgroup_load(mb2, Bs + (sgCol * 32u + 16u) * kStride + kk, kStride, ulong2(0, 0), true);
      simdgroup_load(mb3, Bs + (sgCol * 32u + 24u) * kStride + kk, kStride, ulong2(0, 0), true);
      simdgroup_multiply_accumulate(accU[0], ma, mb0, accU[0]);
      simdgroup_multiply_accumulate(accU[1], ma, mb1, accU[1]);
      simdgroup_multiply_accumulate(accU[2], ma, mb2, accU[2]);
      simdgroup_multiply_accumulate(accU[3], ma, mb3, accU[3]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  threadgroup float Cg[16u * 64u];
  threadgroup float Cu[16u * 64u];
  for (uint ni = 0u; ni < 4u; ++ni) {
    uint sr = sgRow * 8u;
    uint sc = sgCol * 32u + ni * 8u;
    simdgroup_store(accG[ni], Cg + sr * 64u + sc, 64u);
    simdgroup_store(accU[ni], Cu + sr * 64u + sc, 64u);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (uint idx = tid; idx < mCount * 64u; idx += 128u) {
    uint lr = idx >> 6u;
    uint lc = idx & 63u;
    uint gc = c0 + lc;
    if (gc < pc.outFeatures) {
      float g = Cg[idx];
      float u = Cu[idx];
      uint dstSlot = sSlot[lr];
      yData[pc.yOffset + size_t(dstSlot) * size_t(pc.outFeatures) + gc] = (g / (1.0f + exp(-g))) * u;
    }
  }
}

struct MoEGroupedDownParams {
  uint outFeatures;
  uint inFeatures;
  uint rowByteSize;
  uint expertStride;
  uint formatCode;
  uint xOffset;
  uint wByteOffset;
  uint yOffset;
};

template <uint kFmt>
kernel void moe_grouped_dn_sg_t(
    device const float* xData [[buffer(0)]],
    device const uint8_t* wBytes [[buffer(1)]],
    device const MoEExpertTile16* tiles [[buffer(2)]],
    device float* yData [[buffer(3)]],
    device const uint32_t* iqGrid [[buffer(4)]],
    constant MoEGroupedDownParams& pc [[buffer(5)]],
    uint2 tgId [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simdId [[simdgroup_index_in_threadgroup]]) {
  uint c0 = tgId.x * 64u;
  uint tileIdx = tgId.y;
  if (c0 >= pc.outFeatures) return;

  device const MoEExpertTile16& tile = tiles[tileIdx];
  uint mCount = tile.count;
  uint expertIdx = tile.expertIdx;
  if (mCount == 0u) return;

  constexpr uint kStride = 36u;
  threadgroup half As[16u * kStride];
  threadgroup half Bs[64u * kStride];
  threadgroup uint sSlot[16];

  if (tid < 16u) {
    sSlot[tid] = (tid < mCount) ? tile.slots[tid] : 0u;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  uint sgRow = simdId >> 1u;
  uint sgCol = simdId & 1u;

  simdgroup_float8x8 acc[4];
  for (uint ni = 0u; ni < 4u; ++ni) {
    acc[ni] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  }

  uint aRowLocal = tid >> 3u;
  uint aColBase = (tid & 7u) << 2u;
  uint bRowLocal = tid >> 1u;
  uint bHalfSide = tid & 1u;

  bool aRowValid = aRowLocal < mCount;
  bool bRowValid = (c0 + bRowLocal) < pc.outFeatures;
  device const float* xRowPtr = xData + pc.xOffset + size_t(sSlot[aRowLocal]) * size_t(pc.inFeatures);
  uint clampedCol = min(c0 + bRowLocal, pc.outFeatures - 1u);
  device const uint8_t* wRowPtr = wBytes + size_t(pc.wByteOffset)
    + size_t(expertIdx) * size_t(pc.expertStride)
    + size_t(clampedCol) * size_t(pc.rowByteSize);

  for (uint k0 = 0u; k0 < pc.inFeatures; k0 += 32u) {
    threadgroup half* aDst = As + aRowLocal * kStride + aColBase;
    if (aRowValid) {
      device const float* src = xRowPtr + k0 + aColBase;
      aDst[0] = half(src[0]); aDst[1] = half(src[1]); aDst[2] = half(src[2]); aDst[3] = half(src[3]);
    } else {
      aDst[0] = half(0.0h); aDst[1] = half(0.0h); aDst[2] = half(0.0h); aDst[3] = half(0.0h);
    }

    threadgroup half* bDst = Bs + bRowLocal * kStride + bHalfSide * 16u;
    if (bRowValid) {
      dequant16_to_half_t<kFmt>(wRowPtr, k0, bHalfSide, iqGrid, bDst);
    } else {
      for (uint i = 0u; i < 16u; ++i) bDst[i] = half(0.0h);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint kk = 0u; kk < 32u; kk += 8u) {
      simdgroup_half8x8 ma, mb0, mb1, mb2, mb3;
      simdgroup_load(ma, As + (sgRow * 8u) * kStride + kk, kStride);
      simdgroup_load(mb0, Bs + (sgCol * 32u + 0u) * kStride + kk, kStride, ulong2(0, 0), true);
      simdgroup_load(mb1, Bs + (sgCol * 32u + 8u) * kStride + kk, kStride, ulong2(0, 0), true);
      simdgroup_load(mb2, Bs + (sgCol * 32u + 16u) * kStride + kk, kStride, ulong2(0, 0), true);
      simdgroup_load(mb3, Bs + (sgCol * 32u + 24u) * kStride + kk, kStride, ulong2(0, 0), true);
      simdgroup_multiply_accumulate(acc[0], ma, mb0, acc[0]);
      simdgroup_multiply_accumulate(acc[1], ma, mb1, acc[1]);
      simdgroup_multiply_accumulate(acc[2], ma, mb2, acc[2]);
      simdgroup_multiply_accumulate(acc[3], ma, mb3, acc[3]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  threadgroup float Cs[16u * 64u];
  for (uint ni = 0u; ni < 4u; ++ni) {
    uint sr = sgRow * 8u;
    uint sc = sgCol * 32u + ni * 8u;
    simdgroup_store(acc[ni], Cs + sr * 64u + sc, 64u);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (uint idx = tid; idx < mCount * 64u; idx += 128u) {
    uint lr = idx >> 6u;
    uint lc = idx & 63u;
    uint gc = c0 + lc;
    if (gc < pc.outFeatures) {
      uint dstSlot = sSlot[lr];
      yData[pc.yOffset + size_t(dstSlot) * size_t(pc.outFeatures) + gc] = Cs[idx];
    }
  }
}

#define INSTANTIATE_MOE_SG(FMT_ID, GU_NAME, DN_NAME) \
  template [[host_name(GU_NAME)]] kernel void moe_grouped_gu_sg_t<FMT_ID>( \
    device const float*, device const uint8_t*, device const uint8_t*, \
    device const MoEExpertTile16*, device float*, device const uint32_t*, \
    constant MoEGroupedGateUpParams&, uint2, uint, uint); \
  template [[host_name(DN_NAME)]] kernel void moe_grouped_dn_sg_t<FMT_ID>( \
    device const float*, device const uint8_t*, \
    device const MoEExpertTile16*, device float*, device const uint32_t*, \
    constant MoEGroupedDownParams&, uint2, uint, uint);

INSTANTIATE_MOE_SG(0u, "moe_gu_sg_f32", "moe_dn_sg_f32")
INSTANTIATE_MOE_SG(1u, "moe_gu_sg_f16", "moe_dn_sg_f16")
INSTANTIATE_MOE_SG(2u, "moe_gu_sg_bf16", "moe_dn_sg_bf16")
INSTANTIATE_MOE_SG(3u, "moe_gu_sg_q8_0", "moe_dn_sg_q8_0")
INSTANTIATE_MOE_SG(4u, "moe_gu_sg_q4_k", "moe_dn_sg_q4_k")
INSTANTIATE_MOE_SG(5u, "moe_gu_sg_q5_k", "moe_dn_sg_q5_k")
INSTANTIATE_MOE_SG(6u, "moe_gu_sg_q6_k", "moe_dn_sg_q6_k")
INSTANTIATE_MOE_SG(9u, "moe_gu_sg_iq4_nl", "moe_dn_sg_iq4_nl")
INSTANTIATE_MOE_SG(10u, "moe_gu_sg_iq4_xs", "moe_dn_sg_iq4_xs")
INSTANTIATE_MOE_SG(13u, "moe_gu_sg_iq2_s", "moe_dn_sg_iq2_s")
INSTANTIATE_MOE_SG(14u, "moe_gu_sg_iq3_xxs", "moe_dn_sg_iq3_xxs")
INSTANTIATE_MOE_SG(15u, "moe_gu_sg_iq3_s", "moe_dn_sg_iq3_s")
