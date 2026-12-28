// dp4a 量子化カーネルの通常・Expert 間接（単一/マルチトークン）・Expert グループ 4 行タイリング・融合 Gate+Up+SiLU 共通定義。
// pc.inputStride のビット配置（EXPERT_ID 時）:
//   bits  0..23: 1 行あたりの入力ストライド（Q8_1 uint32 ワード数）
//   bits 24..30: topK（0 は seqLen == 1 互換、>= 1 は multi-token バッチ）
//   bit  31    : 1 = perSlotInput（slot ごと入力）、0 = トークン共有入力
#ifdef GROUPED_TILES
layout(set = 0, binding = 3) readonly buffer TileBuf { uint tiles[]; };
#define DP4A_Y_BASE pc.yOffset
#define DP4A_W_BASE (pc.wByteOffset + expertId * pc.expertStride)
#elif defined(EXPERT_ID)
layout(set = 0, binding = 3) readonly buffer Selection { uint packedIds[]; };
uint dp4aTopK() {
  return (pc.inputStride >> 24u) & 0x7Fu;
}
uint dp4aExpertId() {
  uint k = dp4aTopK();
  if (k == 0u) {
    return packedIds[gl_WorkGroupID.z];
  }
  uint tok = gl_WorkGroupID.z / k;
  uint slot = gl_WorkGroupID.z - tok * k;
  return packedIds[tok * (k * 2u) + slot];
}
uint dp4aInputOffset() {
  uint stride = pc.inputStride & 0x00FFFFFFu;
  uint k = dp4aTopK();
  bool perSlot = (pc.inputStride & 0x80000000u) != 0u;
  uint rowIdx = (perSlot || k == 0u) ? gl_WorkGroupID.z : (gl_WorkGroupID.z / k);
  return pc.xBlockOffset + rowIdx * stride;
}
#define DP4A_INPUT_ROW 0u
#define DP4A_X_BASE dp4aInputOffset()
#define DP4A_Y_BASE (pc.yOffset + gl_WorkGroupID.z * pc.outFeatures)
#define DP4A_W_BASE (pc.wByteOffset + dp4aExpertId() * pc.expertStride)
#else
#define DP4A_INPUT_ROW gl_WorkGroupID.z
#define DP4A_X_BASE pc.xBlockOffset
#define DP4A_Y_BASE pc.yOffset
#define DP4A_W_BASE pc.wByteOffset
#endif

#ifdef FUSED_GATE_UP
#if defined(GROUPED_TILES) || defined(EXPERT_ID)
layout(set = 0, binding = 4) readonly buffer UpWeightBuf { uint wUpU32[]; };
#else
layout(set = 0, binding = 3) readonly buffer UpWeightBuf { uint wUpU32[]; };
#endif
#ifdef GROUPED_TILES
#define DP4A_WUP_BASE (pc.upByteOffset + expertId * pc.upExpertStride)
#elif defined(EXPERT_ID)
#define DP4A_WUP_BASE (pc.upByteOffset + dp4aExpertId() * pc.upExpertStride)
#else
#define DP4A_WUP_BASE pc.upByteOffset
#endif
#endif
