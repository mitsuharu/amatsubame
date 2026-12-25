// IEEE-754 浮動小数点数の順序保存 32-bit 符号なし整数キー変換（GPU Radix Top-K 共通）。
// 負数は全ビット反転、非負数は符号ビット反転することで uint 大小比較と FP32 大小比較を一致させる。

uint floatToOrderedUint(float v) {
  float norm = (v == 0.0) ? 0.0 : v;
  uint bits = floatBitsToUint(norm);
  return ((bits & 0x80000000u) != 0u) ? ~bits : (bits | 0x80000000u);
}

uint nonNegFloatBits(float v) {
  float clamped = max(v, 0.0);
  return (clamped == 0.0) ? 0u : floatBitsToUint(clamped);
}
