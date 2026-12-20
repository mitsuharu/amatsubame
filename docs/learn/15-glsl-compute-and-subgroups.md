# 15. GLSL Compute Shader・SPIR-V ビルド・基本カーネル実装

PR #16 では、`Shaders/glsl/*.comp` を `glslc` + `spirv-val` で検証ビルドする基盤と、`ComputeBackend` 全プリミティブを Vulkan Compute Shader 上で実行する `VulkanBackend`（Baseline 経路）を実装しました。

---

## 1. SPIR-V ビルドと検証パイプライン（`Shaders/compile.sh`）

Vulkan は GLSL テキストを直接受け取らず、事前コンパイルされた中間表現 **SPIR-V** を `vkCreateShaderModule` に渡します。

```text
Shaders/glsl/*.comp
  │  glslc --target-env=vulkan1.2 -O
  ▼
Sources/AmatsubameVulkan/Shaders/*.spv (Bundle.module リソースとして同梱)
  │  spirv-val --target-env vulkan1.2
  ▼
CI: ./Shaders/compile.sh --check で .comp と .spv の一致を毎 PR 保証
```

コンパイル済み `.spv`（全 11 本で計約 60 KB）をリポジトリに同梱し、Ubuntu CI で `--check` 検証を行うことで、**ビルド時に `glslc` が不要な環境でも `AmatsubameVulkan` が動作しつつ、ソースとバイナリの乖離をゼロに保てます**。

---

## 2. Baseline カーネルの 3 つの設計判断

### 2.1 Push Constant オフセットによる `minStorageBufferOffsetAlignment` 回避
MoE の 3D スタック重み（`experts.gate_up_proj [E, 2I, H]`）や量子化ブロック（`IQ4_NL` = 18 B、`Q8_0` = 34 B）では、各エキスパートの先頭バイト位置が GPU の `minStorageBufferOffsetAlignment`（16〜256 B）の倍数になりません。

そこで `VulkanComputePipeline` では **常に `offset = 0, range = VK_WHOLE_SIZE` でバッファ全体をバインド** し、論理オフセット（`wByteOffset` / `xOffset`）を **Push Constant** でシェーダーへ渡しています。これによりアライメント制約違反を根本からなくしています。

### 2.2 共有メモリ木構造リダクション（64 スレッド / Workgroup）
`rmsnorm.comp`・`softmax.comp`・各種 `linear_*.comp` では、`local_size_x = 64` の 1 Workgroup が 1 行（または 1 出力ニューロン）を担当します。各スレッドがストライド 64 で要素を積和したあと、共有メモリ `shared float sdata[64]` 上で 6 段の二分木リダクション（`stride = 32, 16, 8, 4, 2, 1`）を行います。

- 拡張命令（Subgroup 拡張や Cooperative Matrix）に一切依存しないため、**Lavapipe（CI）・iGPU・RTX 4070 の全環境で同じ SPIR-V がそのまま動作**します。
- `lm_head` のような巨大出力次元（`vocab_size = 248,320` > Vulkan の `maxComputeWorkGroupCount.x` 下限 65,535）に備え、`outCol = gl_WorkGroupID.x + gl_WorkGroupID.y * outColStride` の 2D 展開を採用しています。

### 2.3 レジスタ内オンザフライ量子化展開（BF16 / F16 / Q8_0 / IQ4_NL / Q4_K）
重みバッファは 32-bit `uint` 配列として読み込み、シェーダー内のレジスタ上でデクォンタイズしながら入力ベクトル `x` と即座に積和します。

- `BF16`: `uintBitsToFloat(bits16 << 16u)`
- `FP16`: `unpackHalf2x16(bits16).x`
- `Q8_0` / `IQ4_NL` / `Q4_K`: `uint` 配列からバイト単位アンパックを行い、GGML 仕様そのままのスケール・LUT（`IQ4NL_LUT[16]`）で FP32 累積します。

VRAM に巨大な FP32 展開バッファを一切作らずに済むため、メモリ帯域律速なデコード時の転送量を 1/4〜1/8 に圧縮できます。

---

## 3. CPU 参照実装との数値一致検証

`VulkanKernelTests` では、`CPUBackend` を Oracle（正解基準）として、全 11 カーネル（`RMSNorm` F32/BF16/F16/グループ、`Linear` F32/BF16/F16/Q8_0/IQ4_NL/Q4_K＋非 0 オフセット、`SiLU`/`Sigmoid`/`SiLUMul`/`Add`/`Mul`/`Softmax`/`EmbeddingLookup`/`PartialRoPE`）を **Lavapipe** と **RTX 4070 実機** の両方で最大絶対誤差 `< 1e-4` 以内であることを検証しました。
