// GGML IQ2_XXS / IQ2_XS / IQ2_S / IQ3_XXS / IQ3_S 共通アンパック補助関数。
// 全 5 形式のグリッド LUT を単一 17 KiB ストレージバッファ iqGridU32[]（4,352 u32）へ格納し、
// SPIR-V 肥大化とドライバによるスレッドローカルコピーを回避する。
// Decode 経路では 1〜8 KiB の LUT が L1 キャッシュへ常駐するため、SMEM コピー＋barrier() なしの
// 直接参照＋IQ3_XXS/IQ3_S の readU16LE 2 バイト統合読込が最速（実機 A/B 実証済み）。
//   offset    0.. 511: iq2xxs_grid (256 x 2 u32)
//   offset  512..1535: iq2xs_grid  (512 x 2 u32)
//   offset 1536..3583: iq2s_grid   (1024 x 2 u32)
//   offset 3584..3839: iq3xxs_grid (256 x 1 u32)
//   offset 3840..4351: iq3s_grid   (512 x 1 u32)

#if defined(FORMAT_IQ2_XXS)
const uint IQ_BLOCK_BYTES = 66u;
#elif defined(FORMAT_IQ2_XS)
const uint IQ_BLOCK_BYTES = 74u;
#elif defined(FORMAT_IQ2_S)
const uint IQ_BLOCK_BYTES = 82u;
#elif defined(FORMAT_IQ3_XXS)
const uint IQ_BLOCK_BYTES = 98u;
#elif defined(FORMAT_IQ3_S)
const uint IQ_BLOCK_BYTES = 110u;
#endif

// 7-bit 符号インデックスから公式 ksigns_iq2xs（bit7 = popcount(s7) & 1 の偶数パリティ）を復元する。
uint iqExpandKSign7(uint s7) {
  uint v = s7 & 127u;
  return v | ((uint(bitCount(v)) & 1u) << 7u);
}

// 4 バイト unsigned グリッド値（全形式 1..62 で 0 なし）に 4-bit 符号マスクを適用し int8x4 へ変換する。
// 各バイトの絶対値が 1..62 であるため ((gWord ^ (neg * 0xFFu)) + neg) でバイト間キャリーは一切発生しない。
int iqApplySign4x8(uint gWord, uint s4) {
  uint neg = ((s4 & 0x0Fu) * 0x00204081u) & 0x01010101u;
  return int((gWord ^ (neg * 0xFFu)) + neg);
}

// 主バッファ（readU8 / readU16LE / readU32LE 定義済み前提）から 8 要素分のグリッド・符号・スケールを取り出す。
void iqDecode8(uint blk, float d, uint ib32, uint l,
               out uint gLo, out uint gHi, out uint signs, out float scale) {
#if defined(FORMAT_IQ2_XXS)
  uint aux0 = readU32LE(blk + 2u + ib32 * 8u);
  uint aux1 = readU32LE(blk + 6u + ib32 * 8u);
  scale = d * (0.5 + float(aux1 >> 28u)) * 0.25;
  uint gIdx = (aux0 >> (l * 8u)) & 0xFFu;
  gLo = iqGridU32[0u + (gIdx << 1u)];
  gHi = iqGridU32[0u + (gIdx << 1u) + 1u];
  signs = iqExpandKSign7(aux1 >> (7u * l));
#elif defined(FORMAT_IQ2_XS)
  uint scByte = readU8(blk + 66u + ib32);
  uint scNib = (l < 2u) ? (scByte & 0x0Fu) : (scByte >> 4u);
  scale = d * (0.5 + float(scNib)) * 0.25;
  uint q16 = readU16LE(blk + 2u + (ib32 * 4u + l) * 2u);
  uint gIdx = q16 & 511u;
  gLo = iqGridU32[512u + (gIdx << 1u)];
  gHi = iqGridU32[512u + (gIdx << 1u) + 1u];
  signs = iqExpandKSign7(q16 >> 9u);
#elif defined(FORMAT_IQ2_S)
  uint scByte = readU8(blk + 74u + ib32);
  uint scNib = (l < 2u) ? (scByte & 0x0Fu) : (scByte >> 4u);
  scale = d * (0.5 + float(scNib)) * 0.25;
  uint qh = readU8(blk + 66u + ib32);
  uint qLo = readU8(blk + 2u + ib32 * 4u + l);
  uint gIdx = qLo | ((qh << (8u - 2u * l)) & 0x300u);
  gLo = iqGridU32[1536u + (gIdx << 1u)];
  gHi = iqGridU32[1536u + (gIdx << 1u) + 1u];
  signs = readU8(blk + 34u + ib32 * 4u + l);
#elif defined(FORMAT_IQ3_XXS)
  uint aux32 = readU32LE(blk + 66u + ib32 * 4u);
  scale = d * (0.5 + float(aux32 >> 28u)) * 0.5;
  uint q16 = readU16LE(blk + 2u + ib32 * 8u + (l << 1u));
  uint q0 = q16 & 0xFFu;
  uint q1 = q16 >> 8u;
  gLo = iqGridU32[3584u + q0];
  gHi = iqGridU32[3584u + q1];
  signs = iqExpandKSign7(aux32 >> (7u * l));
#elif defined(FORMAT_IQ3_S)
  uint scByte = readU8(blk + 106u + (ib32 >> 1u));
  uint scNib = ((ib32 & 1u) != 0u) ? (scByte >> 4u) : (scByte & 0x0Fu);
  scale = d * float(1u + 2u * scNib);
  uint qh = readU8(blk + 66u + ib32);
  uint q16 = readU16LE(blk + 2u + ib32 * 8u + (l << 1u));
  uint gIdx0 = (q16 & 0xFFu) | ((qh << (8u - 2u * l)) & 256u);
  uint gIdx1 = (q16 >> 8u) | ((qh << (7u - 2u * l)) & 256u);
  gLo = iqGridU32[3840u + gIdx0];
  gHi = iqGridU32[3840u + gIdx1];
  signs = readU8(blk + 74u + ib32 * 4u + l);
#endif
}

#ifdef IQ_HAS_UP_WEIGHTS
void iqDecode8Up(uint blk, float d, uint ib32, uint l,
                 out uint gLo, out uint gHi, out uint signs, out float scale) {
#if defined(FORMAT_IQ2_XXS)
  uint aux0 = readUpU32LE(blk + 2u + ib32 * 8u);
  uint aux1 = readUpU32LE(blk + 6u + ib32 * 8u);
  scale = d * (0.5 + float(aux1 >> 28u)) * 0.25;
  uint gIdx = (aux0 >> (l * 8u)) & 0xFFu;
  gLo = iqGridU32[0u + (gIdx << 1u)];
  gHi = iqGridU32[0u + (gIdx << 1u) + 1u];
  signs = iqExpandKSign7(aux1 >> (7u * l));
#elif defined(FORMAT_IQ2_XS)
  uint scByte = readUpU8(blk + 66u + ib32);
  uint scNib = (l < 2u) ? (scByte & 0x0Fu) : (scByte >> 4u);
  scale = d * (0.5 + float(scNib)) * 0.25;
  uint q16 = readUpU16LE(blk + 2u + (ib32 * 4u + l) * 2u);
  uint gIdx = q16 & 511u;
  gLo = iqGridU32[512u + (gIdx << 1u)];
  gHi = iqGridU32[512u + (gIdx << 1u) + 1u];
  signs = iqExpandKSign7(q16 >> 9u);
#elif defined(FORMAT_IQ2_S)
  uint scByte = readUpU8(blk + 74u + ib32);
  uint scNib = (l < 2u) ? (scByte & 0x0Fu) : (scByte >> 4u);
  scale = d * (0.5 + float(scNib)) * 0.25;
  uint qh = readUpU8(blk + 66u + ib32);
  uint qLo = readUpU8(blk + 2u + ib32 * 4u + l);
  uint gIdx = qLo | ((qh << (8u - 2u * l)) & 0x300u);
  gLo = iqGridU32[1536u + (gIdx << 1u)];
  gHi = iqGridU32[1536u + (gIdx << 1u) + 1u];
  signs = readUpU8(blk + 34u + ib32 * 4u + l);
#elif defined(FORMAT_IQ3_XXS)
  uint aux32 = readUpU32LE(blk + 66u + ib32 * 4u);
  scale = d * (0.5 + float(aux32 >> 28u)) * 0.5;
  uint q16 = readUpU16LE(blk + 2u + ib32 * 8u + (l << 1u));
  uint q0 = q16 & 0xFFu;
  uint q1 = q16 >> 8u;
  gLo = iqGridU32[3584u + q0];
  gHi = iqGridU32[3584u + q1];
  signs = iqExpandKSign7(aux32 >> (7u * l));
#elif defined(FORMAT_IQ3_S)
  uint scByte = readUpU8(blk + 106u + (ib32 >> 1u));
  uint scNib = ((ib32 & 1u) != 0u) ? (scByte >> 4u) : (scByte & 0x0Fu);
  scale = d * float(1u + 2u * scNib);
  uint qh = readUpU8(blk + 66u + ib32);
  uint q16 = readUpU16LE(blk + 2u + ib32 * 8u + (l << 1u));
  uint gIdx0 = (q16 & 0xFFu) | ((qh << (8u - 2u * l)) & 256u);
  uint gIdx1 = (q16 >> 8u) | ((qh << (7u - 2u * l)) & 256u);
  gLo = iqGridU32[3840u + gIdx0];
  gHi = iqGridU32[3840u + gIdx1];
  signs = readUpU8(blk + 74u + ib32 * 4u + l);
#endif
}
#endif

#ifdef IQ_USE_SHUFFLE_LOAD
// Wave32 1-Load コアレス（32 レーン × 1 u32 = 最大 128B で 66〜110B の全 IQ2/IQ3 ブロックを一括読込）から
// 全 32 レーン一様の subgroupShuffle で任意オフセットの U8 / U16 / U32 を復元する補助関数群。
uint iqShflU8(uint w, uint bOff, uint localByte) {
  uint absB = bOff + localByte;
  uint val = subgroupShuffle(w, absB >> 2u);
  return (val >> ((absB & 3u) << 3u)) & 0xFFu;
}

// localByte が常に偶数かつ 2B 整列（bOff = 0 または 2）の 16-bit 読出専用:
// 全 GGML IQ2/IQ3 ブロック（66/74/82/98/110B）は先頭 ggml_fp16_t d を持つ偶数サイズのため、
// 2B 整列ガード下の 16-bit フィールドは 32-bit 境界を一切跨がない。
// 分岐ゼロ・1 SHFL.IDX で 16-bit 値を取り出し、レジスタ圧の厳しい b4 / grouped_2col で
// Blackwell の命令スケジューリング崩れを防ぐ。
uint iqShflU16(uint w, uint bOff, uint localByte) {
  uint absB = bOff + localByte;
  uint lo = subgroupShuffle(w, absB >> 2u);
  return ((absB & 2u) != 0u) ? (lo >> 16u) : (lo & 0xFFFFu);
}

// localByte & 3u == 2u かつ 2B 整列（bOff = 0 または 2）の 32-bit 読出専用:
// bOff == 0 なら固定 16-bit 連結（Blackwell SHF.R.W.B32 1 命令）、bOff == 2 なら lo 直接取得へ
// 完全分岐レスに還元する（可変シフト sh / 32-sh と min() の ALU を削減）。
uint iqShflU32Align2(uint w, uint bOff, uint localByte) {
  uint absB = bOff + localByte;
  uint wIdx = absB >> 2u;
  uint lo = subgroupShuffle(w, wIdx);
  uint hi = subgroupShuffle(w, wIdx + 1u);
  return (bOff == 0u) ? ((lo >> 16u) | (hi << 16u)) : lo;
}

void iqDecode8Shfl(uint w, uint bOff, uint ib32, uint l,
                   out uint gLo, out uint gHi, out uint signs, out float scale) {
  uint wHead = subgroupShuffle(w, 0u);
  float d = unpackHalf2x16((bOff == 0u) ? (wHead & 0xFFFFu) : (wHead >> 16u)).x;
#if defined(FORMAT_IQ2_XXS)
  // aux0（localByte = 2 + ib32*8）と aux1（localByte = 6 + ib32*8）で中間ワード wB を共有し
  // SHFL.IDX を 4 → 3 回へ削減（bOff = 0 なら wA/wB/wC 固定 16-bit 連結、bOff = 2 なら wA/wB 直読）。
  uint wIdx0 = (bOff + 2u + ib32 * 8u) >> 2u;
  uint wA = subgroupShuffle(w, wIdx0);
  uint wB = subgroupShuffle(w, wIdx0 + 1u);
  uint wC = subgroupShuffle(w, wIdx0 + 2u);
  uint aux0 = (bOff == 0u) ? ((wA >> 16u) | (wB << 16u)) : wA;
  uint aux1 = (bOff == 0u) ? ((wB >> 16u) | (wC << 16u)) : wB;
  scale = d * (0.125 + 0.25 * float(aux1 >> 28u));
  uint gIdx = (aux0 >> (l * 8u)) & 0xFFu;
  gLo = iqGridU32[0u + (gIdx << 1u)];
  gHi = iqGridU32[0u + (gIdx << 1u) + 1u];
  signs = iqExpandKSign7(aux1 >> (7u * l));
#elif defined(FORMAT_IQ2_XS)
  uint scByte = iqShflU8(w, bOff, 66u + ib32);
  uint scNib = (l < 2u) ? (scByte & 0x0Fu) : (scByte >> 4u);
  scale = d * (0.125 + 0.25 * float(scNib));
  uint q16 = iqShflU16(w, bOff, 2u + (ib32 * 4u + l) * 2u);
  uint gIdx = q16 & 511u;
  gLo = iqGridU32[512u + (gIdx << 1u)];
  gHi = iqGridU32[512u + (gIdx << 1u) + 1u];
  signs = iqExpandKSign7(q16 >> 9u);
#elif defined(FORMAT_IQ2_S)
  uint scByte = iqShflU8(w, bOff, 74u + ib32);
  uint scNib = (l < 2u) ? (scByte & 0x0Fu) : (scByte >> 4u);
  scale = d * (0.125 + 0.25 * float(scNib));
  uint qh = iqShflU8(w, bOff, 66u + ib32);
  uint qLo = iqShflU8(w, bOff, 2u + ib32 * 4u + l);
  uint gIdx = qLo | ((qh << (8u - 2u * l)) & 0x300u);
  gLo = iqGridU32[1536u + (gIdx << 1u)];
  gHi = iqGridU32[1536u + (gIdx << 1u) + 1u];
  signs = iqShflU8(w, bOff, 34u + ib32 * 4u + l);
#elif defined(FORMAT_IQ3_XXS)
  uint aux32 = iqShflU32Align2(w, bOff, 66u + ib32 * 4u);
  scale = d * (0.25 + 0.5 * float(aux32 >> 28u));
  uint q16 = iqShflU16(w, bOff, 2u + ib32 * 8u + (l << 1u));
  uint q0 = q16 & 0xFFu;
  uint q1 = q16 >> 8u;
  gLo = iqGridU32[3584u + q0];
  gHi = iqGridU32[3584u + q1];
  signs = iqExpandKSign7(aux32 >> (7u * l));
#elif defined(FORMAT_IQ3_S)
  uint scByte = iqShflU8(w, bOff, 106u + (ib32 >> 1u));
  uint scNib = ((ib32 & 1u) != 0u) ? (scByte >> 4u) : (scByte & 0x0Fu);
  scale = d * float(1u + (scNib << 1u));
  uint qh = iqShflU8(w, bOff, 66u + ib32);
  uint q16 = iqShflU16(w, bOff, 2u + ib32 * 8u + (l << 1u));
  uint gIdx0 = (q16 & 0xFFu) | ((qh << (8u - 2u * l)) & 256u);
  uint gIdx1 = (q16 >> 8u) | ((qh << (7u - 2u * l)) & 256u);
  gLo = iqGridU32[3840u + gIdx0];
  gHi = iqGridU32[3840u + gIdx1];
  signs = iqShflU8(w, bOff, 74u + ib32 * 4u + l);
#endif
}
#endif
