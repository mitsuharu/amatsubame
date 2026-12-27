// GGML Q8_K / IQ1_S / IQ1_M / TQ1_0 / TQ2_0 共通アンパック補助関数。
// 全 5 形式とも 256 要素 / ブロックであり、laneId (0..31) がブロック内の
// 連続 8 要素（laneId * 8 .. laneId * 8 + 7）を担当する。
// IQ1_S / IQ1_M は共有 33 KiB LUT バッファ iqGridU32[] のオフセット 4352..8447
// （2,048 エントリ × 2 u32、符号付き int8x4 in {-1, 0, +1}）を参照する。

#if defined(FORMAT_Q8_K)
const uint UL_BLOCK_BYTES = 292u;
#elif defined(FORMAT_IQ1_S)
const uint UL_BLOCK_BYTES = 50u;
#define UL_HAS_DELTA
#elif defined(FORMAT_IQ1_M)
const uint UL_BLOCK_BYTES = 56u;
#define UL_HAS_DELTA
#elif defined(FORMAT_TQ1_0)
const uint UL_BLOCK_BYTES = 54u;
#elif defined(FORMAT_TQ2_0)
const uint UL_BLOCK_BYTES = 66u;
#endif

const uint IQ1S_GRID_OFFSET = 4352u;
const uint TQ1_POW3[5] = uint[5](1u, 3u, 9u, 27u, 81u);

uint tq1ByteToI8(uint bVal, uint mul) {
  uint q = (bVal * mul) & 0xFFu;
  uint xi = (q * 3u) >> 8u;
  return (xi - 1u) & 0xFFu;
}

uint tq2ByteToI8(uint bVal, uint shift) {
  uint q = (bVal >> shift) & 3u;
  return (q - 1u) & 0xFFu;
}

void ulDecode8(uint blk, uint laneId, out int qLo, out int qHi, out float scale, out float delta) {
  delta = 0.0;
#if defined(FORMAT_Q8_K)
  scale = uintBitsToFloat(readU32LE(blk));
  uint elemOff = laneId << 3u;
  qLo = int(readU32LE(blk + 4u + elemOff));
  qHi = int(readU32LE(blk + 4u + elemOff + 4u));
#elif defined(FORMAT_IQ1_S)
  float d = unpackHalf2x16(readU16LE(blk)).x;
  uint ib = laneId >> 2u;
  uint l = laneId & 3u;
  uint qh = readU16LE(blk + 34u + ib * 2u);
  scale = d * float(2u * ((qh >> 12u) & 7u) + 1u);
  delta = ((qh & 0x8000u) != 0u) ? -0.125 : 0.125;
  uint gIdx = readU8(blk + 2u + ib * 4u + l) | (((qh >> (3u * l)) & 7u) << 8u);
  qLo = int(iqGridU32[IQ1S_GRID_OFFSET + (gIdx << 1u)]);
  qHi = int(iqGridU32[IQ1S_GRID_OFFSET + (gIdx << 1u) + 1u]);
#elif defined(FORMAT_IQ1_M)
  uint sc0 = readU16LE(blk + 48u);
  uint sc1 = readU16LE(blk + 50u);
  uint sc2 = readU16LE(blk + 52u);
  uint sc3 = readU16LE(blk + 54u);
  uint scaleBits = (sc0 >> 12u) | ((sc1 >> 8u) & 0x00F0u)
                 | ((sc2 >> 4u) & 0x0F00u) | (sc3 & 0xF000u);
  float d = unpackHalf2x16(scaleBits).x;
  uint ib = laneId >> 2u;
  uint l = laneId & 3u;
  uint scWord = readU16LE(blk + 48u + (ib >> 1u) * 2u);
  uint shift = 6u * (ib & 1u) + ((l >= 2u) ? 3u : 0u);
  scale = d * float(2u * ((scWord >> shift) & 7u) + 1u);
  uint qhByte = readU8(blk + 32u + ib * 2u + (l >> 1u));
  uint qhNib = ((l & 1u) != 0u) ? (qhByte >> 4u) : (qhByte & 0x0Fu);
  delta = ((qhNib & 8u) != 0u) ? -0.125 : 0.125;
  uint gIdx = readU8(blk + ib * 4u + l) | ((qhNib & 7u) << 8u);
  qLo = int(iqGridU32[IQ1S_GRID_OFFSET + (gIdx << 1u)]);
  qHi = int(iqGridU32[IQ1S_GRID_OFFSET + (gIdx << 1u) + 1u]);
#elif defined(FORMAT_TQ1_0)
  scale = unpackHalf2x16(readU16LE(blk + 52u)).x;
  if (laneId < 20u) {
    uint n = laneId >> 2u;
    uint mBase = (laneId & 3u) << 3u;
    uint mul = TQ1_POW3[n];
    uint b0 = tq1ByteToI8(readU8(blk + mBase + 0u), mul);
    uint b1 = tq1ByteToI8(readU8(blk + mBase + 1u), mul);
    uint b2 = tq1ByteToI8(readU8(blk + mBase + 2u), mul);
    uint b3 = tq1ByteToI8(readU8(blk + mBase + 3u), mul);
    uint b4 = tq1ByteToI8(readU8(blk + mBase + 4u), mul);
    uint b5 = tq1ByteToI8(readU8(blk + mBase + 5u), mul);
    uint b6 = tq1ByteToI8(readU8(blk + mBase + 6u), mul);
    uint b7 = tq1ByteToI8(readU8(blk + mBase + 7u), mul);
    qLo = int(b0 | (b1 << 8u) | (b2 << 16u) | (b3 << 24u));
    qHi = int(b4 | (b5 << 8u) | (b6 << 16u) | (b7 << 24u));
  } else if (laneId < 30u) {
    uint rel = laneId - 20u;
    uint n = rel >> 1u;
    uint mBase = 32u + ((rel & 1u) << 3u);
    uint mul = TQ1_POW3[n];
    uint b0 = tq1ByteToI8(readU8(blk + mBase + 0u), mul);
    uint b1 = tq1ByteToI8(readU8(blk + mBase + 1u), mul);
    uint b2 = tq1ByteToI8(readU8(blk + mBase + 2u), mul);
    uint b3 = tq1ByteToI8(readU8(blk + mBase + 3u), mul);
    uint b4 = tq1ByteToI8(readU8(blk + mBase + 4u), mul);
    uint b5 = tq1ByteToI8(readU8(blk + mBase + 5u), mul);
    uint b6 = tq1ByteToI8(readU8(blk + mBase + 6u), mul);
    uint b7 = tq1ByteToI8(readU8(blk + mBase + 7u), mul);
    qLo = int(b0 | (b1 << 8u) | (b2 << 16u) | (b3 << 24u));
    qHi = int(b4 | (b5 << 8u) | (b6 << 16u) | (b7 << 24u));
  } else {
    uint qh0 = readU8(blk + 48u);
    uint qh1 = readU8(blk + 49u);
    uint qh2 = readU8(blk + 50u);
    uint qh3 = readU8(blk + 51u);
    uint n0 = (laneId == 30u) ? 0u : 2u;
    uint mul0 = TQ1_POW3[n0];
    uint mul1 = TQ1_POW3[n0 + 1u];
    uint b0 = tq1ByteToI8(qh0, mul0);
    uint b1 = tq1ByteToI8(qh1, mul0);
    uint b2 = tq1ByteToI8(qh2, mul0);
    uint b3 = tq1ByteToI8(qh3, mul0);
    uint b4 = tq1ByteToI8(qh0, mul1);
    uint b5 = tq1ByteToI8(qh1, mul1);
    uint b6 = tq1ByteToI8(qh2, mul1);
    uint b7 = tq1ByteToI8(qh3, mul1);
    qLo = int(b0 | (b1 << 8u) | (b2 << 16u) | (b3 << 24u));
    qHi = int(b4 | (b5 << 8u) | (b6 << 16u) | (b7 << 24u));
  }
#elif defined(FORMAT_TQ2_0)
  scale = unpackHalf2x16(readU16LE(blk + 64u)).x;
  uint halfIdx = laneId >> 4u;
  uint l = (laneId >> 2u) & 3u;
  uint shift = l << 1u;
  uint mBase = (halfIdx << 5u) + ((laneId & 3u) << 3u);
  uint b0 = tq2ByteToI8(readU8(blk + mBase + 0u), shift);
  uint b1 = tq2ByteToI8(readU8(blk + mBase + 1u), shift);
  uint b2 = tq2ByteToI8(readU8(blk + mBase + 2u), shift);
  uint b3 = tq2ByteToI8(readU8(blk + mBase + 3u), shift);
  uint b4 = tq2ByteToI8(readU8(blk + mBase + 4u), shift);
  uint b5 = tq2ByteToI8(readU8(blk + mBase + 5u), shift);
  uint b6 = tq2ByteToI8(readU8(blk + mBase + 6u), shift);
  uint b7 = tq2ByteToI8(readU8(blk + mBase + 7u), shift);
  qLo = int(b0 | (b1 << 8u) | (b2 << 16u) | (b3 << 24u));
  qHi = int(b4 | (b5 << 8u) | (b6 << 16u) | (b7 << 24u));
#endif
}

#ifdef UL_HAS_UP_WEIGHTS
void ulDecode8Up(uint blk, uint laneId, out int qLo, out int qHi, out float scale, out float delta) {
  delta = 0.0;
#if defined(FORMAT_Q8_K)
  scale = uintBitsToFloat(readUpU32LE(blk));
  uint elemOff = laneId << 3u;
  qLo = int(readUpU32LE(blk + 4u + elemOff));
  qHi = int(readUpU32LE(blk + 4u + elemOff + 4u));
#elif defined(FORMAT_IQ1_S)
  float d = unpackHalf2x16(readUpU16LE(blk)).x;
  uint ib = laneId >> 2u;
  uint l = laneId & 3u;
  uint qh = readUpU16LE(blk + 34u + ib * 2u);
  scale = d * float(2u * ((qh >> 12u) & 7u) + 1u);
  delta = ((qh & 0x8000u) != 0u) ? -0.125 : 0.125;
  uint gIdx = readUpU8(blk + 2u + ib * 4u + l) | (((qh >> (3u * l)) & 7u) << 8u);
  qLo = int(iqGridU32[IQ1S_GRID_OFFSET + (gIdx << 1u)]);
  qHi = int(iqGridU32[IQ1S_GRID_OFFSET + (gIdx << 1u) + 1u]);
#elif defined(FORMAT_IQ1_M)
  uint sc0 = readUpU16LE(blk + 48u);
  uint sc1 = readUpU16LE(blk + 50u);
  uint sc2 = readUpU16LE(blk + 52u);
  uint sc3 = readUpU16LE(blk + 54u);
  uint scaleBits = (sc0 >> 12u) | ((sc1 >> 8u) & 0x00F0u)
                 | ((sc2 >> 4u) & 0x0F00u) | (sc3 & 0xF000u);
  float d = unpackHalf2x16(scaleBits).x;
  uint ib = laneId >> 2u;
  uint l = laneId & 3u;
  uint scWord = readUpU16LE(blk + 48u + (ib >> 1u) * 2u);
  uint shift = 6u * (ib & 1u) + ((l >= 2u) ? 3u : 0u);
  scale = d * float(2u * ((scWord >> shift) & 7u) + 1u);
  uint qhByte = readUpU8(blk + 32u + ib * 2u + (l >> 1u));
  uint qhNib = ((l & 1u) != 0u) ? (qhByte >> 4u) : (qhByte & 0x0Fu);
  delta = ((qhNib & 8u) != 0u) ? -0.125 : 0.125;
  uint gIdx = readUpU8(blk + ib * 4u + l) | ((qhNib & 7u) << 8u);
  qLo = int(iqGridU32[IQ1S_GRID_OFFSET + (gIdx << 1u)]);
  qHi = int(iqGridU32[IQ1S_GRID_OFFSET + (gIdx << 1u) + 1u]);
#elif defined(FORMAT_TQ1_0)
  scale = unpackHalf2x16(readUpU16LE(blk + 52u)).x;
  if (laneId < 20u) {
    uint n = laneId >> 2u;
    uint mBase = (laneId & 3u) << 3u;
    uint mul = TQ1_POW3[n];
    uint b0 = tq1ByteToI8(readUpU8(blk + mBase + 0u), mul);
    uint b1 = tq1ByteToI8(readUpU8(blk + mBase + 1u), mul);
    uint b2 = tq1ByteToI8(readUpU8(blk + mBase + 2u), mul);
    uint b3 = tq1ByteToI8(readUpU8(blk + mBase + 3u), mul);
    uint b4 = tq1ByteToI8(readUpU8(blk + mBase + 4u), mul);
    uint b5 = tq1ByteToI8(readUpU8(blk + mBase + 5u), mul);
    uint b6 = tq1ByteToI8(readUpU8(blk + mBase + 6u), mul);
    uint b7 = tq1ByteToI8(readUpU8(blk + mBase + 7u), mul);
    qLo = int(b0 | (b1 << 8u) | (b2 << 16u) | (b3 << 24u));
    qHi = int(b4 | (b5 << 8u) | (b6 << 16u) | (b7 << 24u));
  } else if (laneId < 30u) {
    uint rel = laneId - 20u;
    uint n = rel >> 1u;
    uint mBase = 32u + ((rel & 1u) << 3u);
    uint mul = TQ1_POW3[n];
    uint b0 = tq1ByteToI8(readUpU8(blk + mBase + 0u), mul);
    uint b1 = tq1ByteToI8(readUpU8(blk + mBase + 1u), mul);
    uint b2 = tq1ByteToI8(readUpU8(blk + mBase + 2u), mul);
    uint b3 = tq1ByteToI8(readUpU8(blk + mBase + 3u), mul);
    uint b4 = tq1ByteToI8(readUpU8(blk + mBase + 4u), mul);
    uint b5 = tq1ByteToI8(readUpU8(blk + mBase + 5u), mul);
    uint b6 = tq1ByteToI8(readUpU8(blk + mBase + 6u), mul);
    uint b7 = tq1ByteToI8(readUpU8(blk + mBase + 7u), mul);
    qLo = int(b0 | (b1 << 8u) | (b2 << 16u) | (b3 << 24u));
    qHi = int(b4 | (b5 << 8u) | (b6 << 16u) | (b7 << 24u));
  } else {
    uint qh0 = readUpU8(blk + 48u);
    uint qh1 = readUpU8(blk + 49u);
    uint qh2 = readUpU8(blk + 50u);
    uint qh3 = readUpU8(blk + 51u);
    uint n0 = (laneId == 30u) ? 0u : 2u;
    uint mul0 = TQ1_POW3[n0];
    uint mul1 = TQ1_POW3[n0 + 1u];
    uint b0 = tq1ByteToI8(qh0, mul0);
    uint b1 = tq1ByteToI8(qh1, mul0);
    uint b2 = tq1ByteToI8(qh2, mul0);
    uint b3 = tq1ByteToI8(qh3, mul0);
    uint b4 = tq1ByteToI8(qh0, mul1);
    uint b5 = tq1ByteToI8(qh1, mul1);
    uint b6 = tq1ByteToI8(qh2, mul1);
    uint b7 = tq1ByteToI8(qh3, mul1);
    qLo = int(b0 | (b1 << 8u) | (b2 << 16u) | (b3 << 24u));
    qHi = int(b4 | (b5 << 8u) | (b6 << 16u) | (b7 << 24u));
  }
#elif defined(FORMAT_TQ2_0)
  scale = unpackHalf2x16(readUpU16LE(blk + 64u)).x;
  uint halfIdx = laneId >> 4u;
  uint l = (laneId >> 2u) & 3u;
  uint shift = l << 1u;
  uint mBase = (halfIdx << 5u) + ((laneId & 3u) << 3u);
  uint b0 = tq2ByteToI8(readUpU8(blk + mBase + 0u), shift);
  uint b1 = tq2ByteToI8(readUpU8(blk + mBase + 1u), shift);
  uint b2 = tq2ByteToI8(readUpU8(blk + mBase + 2u), shift);
  uint b3 = tq2ByteToI8(readUpU8(blk + mBase + 3u), shift);
  uint b4 = tq2ByteToI8(readUpU8(blk + mBase + 4u), shift);
  uint b5 = tq2ByteToI8(readUpU8(blk + mBase + 5u), shift);
  uint b6 = tq2ByteToI8(readUpU8(blk + mBase + 6u), shift);
  uint b7 = tq2ByteToI8(readUpU8(blk + mBase + 7u), shift);
  qLo = int(b0 | (b1 << 8u) | (b2 << 16u) | (b3 << 24u));
  qHi = int(b4 | (b5 << 8u) | (b6 << 16u) | (b7 << 24u));
#endif
}
#endif
