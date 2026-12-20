# 18. Cooperative Matrix（Tensor Core）と FP8 E4M3 ブロック量子化

PR #19 では、`VulkanBackend` に実行時 Capability ディスパッチャ（`VulkanKernelDispatcher`）を導入し、RTX 4070 のハードウェア能力を引き出す 2 つの高速経路（**`VK_KHR_cooperative_matrix` による Tensor Core Prefill GEMM** と **OCP FP8 E4M3FN 128×128 ブロック量子化カーネル**）を実装しました。

---

## 1. なぜ Prefill と Decode で最適カーネルが違うのか

LLM 推論には算術強度（Arithmetic Intensity: FLOP / Byte）が極端に異なる 2 つのフェーズがあります。

- **Decode（$M = 1$ の GEMV）**: 重み行列を 1 回読むごとに 1 ベクトル分しか積和しないため、演算器ではなく **VRAM メモリ帯域律速** です。量子化（Q4 / FP8）による転送バイト削減が最優先になります。
- **Prefill（$M \gg 1$ の GEMM）**: 長いプロンプトを一括処理するため重み 1 ロードを複数トークンで共有でき、**演算スループット律速** に移ります。ここで NVIDIA Ada Lovelace（RTX 4070）の **Tensor Core** を `VK_KHR_cooperative_matrix` で叩くことで桁違いの行列積スループットを得られます。

---

## 2. `VK_KHR_cooperative_matrix` による 16×16×16 Tensor Core GEMM

`linear_f16_coopmat.comp`（SPIR-V 1.6 / Vulkan 1.3）では、1 Subgroup（32 スレッド = 1 Warp）が協調して 16×16 の出力タイル $C = A B + C$ を計算します。

```glsl
coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseA> matA;
coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseB> matB;
coopmat<float,     gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator> matC;
```

- **入力 $X$（FP32）**: 32 スレッドが 16×16 タイルを協調して `shared float16_t sA[256]`（わずか 512 B）へ変換し、`RowMajor` で `matA` へロードします。
- **重み $W$（FP16, `[outFeatures, inFeatures]`）**: `coopMatLoad` に **`gl_CooperativeMatrixLayoutColumnMajor`** を指定することで、転置コピーを一切挟まず $W^\top$ として直接 Tensor Core レジスタ `matB` へ読み込みます。
- **FP32 累積**: `matC = coopMatMulAdd(matA, matB, matC)` は FP16 乗算・FP32 累積をハードウェア命令（MMA）で実行し、数値精度を保ったまま出力へ書き戻します。

起動時に `vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR` で `(M=16, N=16, K=16, F16×F16+F32→F32, Subgroup)` の実サポートを実測するため、RTX 4070 実機では自動的に Tensor Core 経路が有効化され、Lavapipe（CI）では Baseline 経路へ安全にフォールバックします。

---

## 3. OCP FP8 E4M3FN 128×128 ブロック量子化（`FP8E4M3Bits` / `linear_fp8_block128.comp`）

公式 `Qwen/Qwen4-35B-A3B-FP8` 等で採用されている **OCP FP8 E4M3FN** は、1 ビット符号・4 ビット指数（バイアス 7）・3 ビット仮数（最大有限値 `448.0`, `0x7F`/`0xFF` = NaN, Inf なし）で表現されます。

- 128×128 の 2D タイルごとに別テンソル（`MatrixWeightView.scaleBuffer`）で FP32 スケールを保持し、デコード時に $w_{r, c} = \text{decodeE4M3}(q_{r, c}) \times s_{\lfloor r/128 \rfloor, \lfloor c/128 \rfloor}$ を計算します。
- `CPUBackend` と `VulkanBackend`（`linear_fp8_block128.comp`）の双方で同一仕様を実装し、ブロック境界を跨ぐ形状（`144 × 256`）でも最大絶対誤差 `< 1e-4` の一致を検証しました。

---

## 4. Capability ディスパッチャと将来の FP4 予約

`VulkanKernelDispatcher` は以下の 4 段階階層を統一管理します。

1. **Tier 0 (`baselineCompute`)**: 全 GPU / Lavapipe 向けの Vulkan 1.2 Core シェーダー群
2. **Tier 1 (`cooperativeMatrix`)**: `VK_KHR_cooperative_matrix` による Tensor Core Prefill GEMM
3. **Tier 2 (`nativeFP8`)**: FP8 E4M3 128×128 ブロック量子化カーネル（RTX 4070 で `VK_EXT_shader_float8` 検出済み）
4. **Tier 3 (`nativeFP4`, 拡張予約)**: `supportsNativeFP4Path` / `.nativeFP4Reserved` として将来の Blackwell 世代向けスロットを予約

これで Phase 3（`VulkanBackend` 全 5 PR）が完了し、**マイルストーン 2**（Tiny Qwen4 が Lavapipe CI と RTX 4070 実機の両方で CPU 参照実装・PyTorch Golden と一致して高速動作する状態）を達成しました！
