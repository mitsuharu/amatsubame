// KV キャッシュ（FP32 / FP16 packed / 16B アライン Q8_0 block-32）の共通アンパックヘルパ。
// 利用元シェーダーは `kU32[]` / `vU32[]` バッファと `pc.kvIsF16` を宣言した後に include する。

float loadKElement(uint elemIdx) {
  if (pc.kvIsF16 == 0u) {
    return uintBitsToFloat(kU32[elemIdx]);
  }
  uint packed = kU32[elemIdx >> 1u];
  vec2 pair = unpackHalf2x16(packed);
  return ((elemIdx & 1u) == 0u) ? pair.x : pair.y;
}

float loadVElement(uint elemIdx) {
  if (pc.kvIsF16 == 0u) {
    return uintBitsToFloat(vU32[elemIdx]);
  }
  uint packed = vU32[elemIdx >> 1u];
  vec2 pair = unpackHalf2x16(packed);
  return ((elemIdx & 1u) == 0u) ? pair.x : pair.y;
}

vec2 loadKQ8Pair(uint rowBaseU32, uint d, uint qWords) {
  uint w = kU32[rowBaseU32 + (d >> 2u)];
  int sh = int((d & 2u) << 3u);
  vec2 qv = vec2(float(bitfieldExtract(int(w), sh, 8)), float(bitfieldExtract(int(w), sh + 8, 8)));
  uint blk = d >> 5u;
  vec2 sp = unpackHalf2x16(kU32[rowBaseU32 + qWords + (blk >> 1u)]);
  float sc = ((blk & 1u) == 0u) ? sp.x : sp.y;
  return qv * sc;
}

vec2 loadVQ8Pair(uint rowBaseU32, uint d, uint qWords) {
  uint w = vU32[rowBaseU32 + (d >> 2u)];
  int sh = int((d & 2u) << 3u);
  vec2 qv = vec2(float(bitfieldExtract(int(w), sh, 8)), float(bitfieldExtract(int(w), sh + 8, 8)));
  uint blk = d >> 5u;
  vec2 sp = unpackHalf2x16(vU32[rowBaseU32 + qWords + (blk >> 1u)]);
  float sc = ((blk & 1u) == 0u) ? sp.x : sp.y;
  return qv * sc;
}

float loadKQ8Elem(uint rowBaseU32, uint d, uint qWords) {
  uint w = kU32[rowBaseU32 + (d >> 2u)];
  int qi = bitfieldExtract(int(w), int((d & 3u) << 3u), 8);
  uint blk = d >> 5u;
  vec2 sp = unpackHalf2x16(kU32[rowBaseU32 + qWords + (blk >> 1u)]);
  float sc = ((blk & 1u) == 0u) ? sp.x : sp.y;
  return float(qi) * sc;
}

float loadVQ8Elem(uint rowBaseU32, uint d, uint qWords) {
  uint w = vU32[rowBaseU32 + (d >> 2u)];
  int qi = bitfieldExtract(int(w), int((d & 3u) << 3u), 8);
  uint blk = d >> 5u;
  vec2 sp = unpackHalf2x16(vU32[rowBaseU32 + qWords + (blk >> 1u)]);
  float sc = ((blk & 1u) == 0u) ? sp.x : sp.y;
  return float(qi) * sc;
}

// 1 回の 32-bit ロードで 4 要素（int8×4）と対応ブロックの FP16 スケールをまとめて展開する。
vec4 loadKQ8Vec4(uint rowBaseU32, uint qWordIdx, uint qWords) {
  uint w = kU32[rowBaseU32 + qWordIdx];
  vec4 qv = vec4(
    float(bitfieldExtract(int(w), 0, 8)),
    float(bitfieldExtract(int(w), 8, 8)),
    float(bitfieldExtract(int(w), 16, 8)),
    float(bitfieldExtract(int(w), 24, 8))
  );
  uint blk = qWordIdx >> 3u;
  vec2 sp = unpackHalf2x16(kU32[rowBaseU32 + qWords + (blk >> 1u)]);
  float sc = ((blk & 1u) == 0u) ? sp.x : sp.y;
  return qv * sc;
}

vec4 loadVQ8Vec4(uint rowBaseU32, uint qWordIdx, uint qWords) {
  uint w = vU32[rowBaseU32 + qWordIdx];
  vec4 qv = vec4(
    float(bitfieldExtract(int(w), 0, 8)),
    float(bitfieldExtract(int(w), 8, 8)),
    float(bitfieldExtract(int(w), 16, 8)),
    float(bitfieldExtract(int(w), 24, 8))
  );
  uint blk = qWordIdx >> 3u;
  vec2 sp = unpackHalf2x16(vU32[rowBaseU32 + qWords + (blk >> 1u)]);
  float sc = ((blk & 1u) == 0u) ? sp.x : sp.y;
  return qv * sc;
}
