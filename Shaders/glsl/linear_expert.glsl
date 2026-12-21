// 通常の行並列と Decode の Expert 並列で同じ内積・量子化処理を共有する。
// 重みストライドの単位は各カーネルの WEIGHT_OFFSET と同じ。
#ifdef EXPERT_ID
layout(set = 0, binding = 3) readonly buffer Selection { uint packedIds[]; };
#define INPUT_ROW 0u
#define INPUT_BASE (pc.xOffset + gl_WorkGroupID.z * pc.inputStride)
#define OUTPUT_BASE (pc.yOffset + gl_WorkGroupID.z * pc.outFeatures)
#define WEIGHT_BASE (WEIGHT_OFFSET + packedIds[gl_WorkGroupID.z] * pc.expertStride)
#else
#define INPUT_ROW gl_WorkGroupID.z
#define INPUT_BASE pc.xOffset
#define OUTPUT_BASE pc.yOffset
#define WEIGHT_BASE WEIGHT_OFFSET
#endif
