// 通常の行並列と Decode / Prefill の Expert 並列で同じ内積・量子化処理を共有する。
// 重みストライドの単位は各カーネルの WEIGHT_OFFSET と同じ。
// pc.inputStride のビット配置（EXPERT_ID 時）:
//   bits  0..23: 1 行あたりの入力ストライド（float 要素数）
//   bits 24..30: topK（0 は seqLen == 1 互換、>= 1 は multi-token バッチ）
//   bit  31    : 1 = perSlotInput（slot ごと入力）、0 = トークン共有入力
#ifdef EXPERT_ID
layout(set = 0, binding = 3) readonly buffer Selection { uint packedIds[]; };
uint expertTopK() {
  return (pc.inputStride >> 24u) & 0x7Fu;
}
uint expertId() {
  uint k = expertTopK();
  if (k == 0u) {
    return packedIds[gl_WorkGroupID.z];
  }
  uint tok = gl_WorkGroupID.z / k;
  uint slot = gl_WorkGroupID.z - tok * k;
  return packedIds[tok * (k * 2u) + slot];
}
uint expertInputOffset() {
  uint stride = pc.inputStride & 0x00FFFFFFu;
  uint k = expertTopK();
  bool perSlot = (pc.inputStride & 0x80000000u) != 0u;
  uint rowIdx = (perSlot || k == 0u) ? gl_WorkGroupID.z : (gl_WorkGroupID.z / k);
  return pc.xOffset + rowIdx * stride;
}
#define INPUT_ROW 0u
#define INPUT_BASE expertInputOffset()
#define OUTPUT_BASE (pc.yOffset + gl_WorkGroupID.z * pc.outFeatures)
#define WEIGHT_BASE (WEIGHT_OFFSET + expertId() * pc.expertStride)
#else
#define INPUT_ROW gl_WorkGroupID.z
#define INPUT_BASE pc.xOffset
#define OUTPUT_BASE pc.yOffset
#define WEIGHT_BASE WEIGHT_OFFSET
#endif
