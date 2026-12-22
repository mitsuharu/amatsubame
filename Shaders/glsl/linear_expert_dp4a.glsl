// dp4a 量子化カーネルの通常・Expert 間接・融合 Gate+Up+SiLU 共通定義。
#ifdef EXPERT_ID
layout(set = 0, binding = 3) readonly buffer Selection { uint packedIds[]; };
#define DP4A_INPUT_ROW 0u
#define DP4A_X_BASE (pc.xBlockOffset + gl_WorkGroupID.z * pc.inputStride)
#define DP4A_Y_BASE (pc.yOffset + gl_WorkGroupID.z * pc.outFeatures)
#define DP4A_W_BASE (pc.wByteOffset + packedIds[gl_WorkGroupID.z] * pc.expertStride)
#else
#define DP4A_INPUT_ROW gl_WorkGroupID.z
#define DP4A_X_BASE pc.xBlockOffset
#define DP4A_Y_BASE pc.yOffset
#define DP4A_W_BASE pc.wByteOffset
#endif

#ifdef FUSED_GATE_UP
layout(set = 0, binding = 4) readonly buffer UpWeightBuf { uint wUpU32[]; };
#ifdef EXPERT_ID
#define DP4A_WUP_BASE (pc.upByteOffset + packedIds[gl_WorkGroupID.z] * pc.upExpertStride)
#else
#define DP4A_WUP_BASE pc.upByteOffset
#endif
#endif
