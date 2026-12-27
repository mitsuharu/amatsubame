// OCP Microscaling FP4 (MXFP4 type 39 / NVFP4 type 40) 共通復号ヘルパ。
// kvalues_fp4[16] は公式 ggml-common.h の 2 倍整数 E2M1 テーブル（0,1,2,3,4,6,8,12, 0,-1,-2,-3,-4,-6,-8,-12）。

const int FP4_LUT_I8[16] = int[16](
  0, 1, 2, 3, 4, 6, 8, 12,
  0, -1, -2, -3, -4, -6, -8, -12
);

const float FP4_LUT_F32[16] = float[16](
  0.0, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0,
  0.0, -1.0, -2.0, -3.0, -4.0, -6.0, -8.0, -12.0
);

// 公式 ggml_e8m0_to_fp32_half: E8M0 スケール × 0.5 を IEEE-754 ビット演算で厳密復元する。
float e8m0ToFP32Half(uint x) {
  uint bits = (x < 2u) ? (0x00200000u << x) : ((x - 1u) << 23u);
  return uintBitsToFloat(bits);
}

// 公式 ggml_ue4m3_to_fp32: 符号なし E4M3（bias=7）× 0.5 を厳密復元する。
float ue4m3ToFP32Half(uint x) {
  if (x == 0u || x == 0x7Fu) {
    return 0.0;
  }
  uint exp = (x >> 3u) & 0x0Fu;
  uint man = x & 0x07u;
  float raw;
  if (exp == 0u) {
    raw = float(man) * (1.0 / 512.0);
  } else {
    uint bits = ((exp + 120u) << 23u) | (man << 20u);
    raw = uintBitsToFloat(bits);
  }
  return raw * 0.5;
}

// 4 バイト中の 4 ニブル（低位または高位）を符号付き int8x4（E2M1 2 倍値）へパックする。
int fp4Pack4NibblesToI8x4(uint qWord, bool isHi) {
  uint s = isHi ? 4u : 0u;
  uint b0 = uint(FP4_LUT_I8[(qWord >> (0u + s)) & 0x0Fu]) & 0xFFu;
  uint b1 = uint(FP4_LUT_I8[(qWord >> (8u + s)) & 0x0Fu]) & 0xFFu;
  uint b2 = uint(FP4_LUT_I8[(qWord >> (16u + s)) & 0x0Fu]) & 0xFFu;
  uint b3 = uint(FP4_LUT_I8[(qWord >> (24u + s)) & 0x0Fu]) & 0xFFu;
  return int(b0 | (b1 << 8u) | (b2 << 16u) | (b3 << 24u));
}
