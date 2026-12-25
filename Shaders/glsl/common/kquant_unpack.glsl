// GGML K-Quant / Q8_0 / IQ4_NL 共通の 32-bit バッファ非整列読み出し・6-bit スケール展開ヘルパ。
// 利用元シェーダーは `wU32[]` バッファを宣言した後に include する。

uint readU8(uint byteIdx) {
  uint word = wU32[byteIdx >> 2u];
  return (word >> ((byteIdx & 3u) * 8u)) & 0xFFu;
}

float readI8(uint byteIdx) {
  uint word = wU32[byteIdx >> 2u];
  int v = bitfieldExtract(int(word), int((byteIdx & 3u) * 8u), 8);
  return float(v);
}

uint readU16LE(uint byteIdx) {
  uint wordIdx = byteIdx >> 2u;
  uint rem = byteIdx & 3u;
  uint lo = wU32[wordIdx];
  if (rem <= 2u) {
    return (lo >> (rem * 8u)) & 0xFFFFu;
  }
  uint hi = wU32[wordIdx + 1u];
  return (lo >> 24u) | ((hi & 0xFFu) << 8u);
}

uint readU32LE(uint byteIdx) {
  uint wordIdx = byteIdx >> 2u;
  uint shift = (byteIdx & 3u) * 8u;
  uint lo = wU32[wordIdx];
  if (shift == 0u) {
    return lo;
  }
  uint hi = wU32[wordIdx + 1u];
  return (lo >> shift) | (hi << (32u - shift));
}

void getScaleMinK4(uint j, uint scalesBase, out uint sc, out uint m) {
  if (j < 4u) {
    sc = readU8(scalesBase + j) & 63u;
    m = readU8(scalesBase + j + 4u) & 63u;
  } else {
    uint sjp4 = readU8(scalesBase + j + 4u);
    uint sjm4 = readU8(scalesBase + j - 4u);
    uint sj = readU8(scalesBase + j);
    sc = (sjp4 & 0x0Fu) | ((sjm4 >> 6u) << 4u);
    m = (sjp4 >> 4u) | ((sj >> 6u) << 4u);
  }
}
