# 91. OCP Microscaling FP4（`MXFP4` / `NVFP4`）と RTX 5000 Blackwell `nativeFP4` 経路

Phase 19-4 では、OCP Microscaling Formats (MX) v1.0 / NVIDIA Blackwell（RTX 5000 世代）で標準化された 4-bit 浮動小数点量子化 **`MXFP4`**（GGML type 39）および **`NVFP4`**（GGML type 40）を一気通貫で実装し、RTX 5060 Ti 実機が公開する公式拡張 **`VK_EXT_shader_ocp_microscaling_types`** による `nativeFP4` Capability 判定を有効化しました。

---

## 1. E2M1（FP4）と 2 種類のマイクロスケール表現

4-bit 浮動小数点 **E2M1**（符号 1 bit・指数 2 bit・仮数 1 bit）は、以下の 16 個の離散値を表します。

$$
\text{E2M1}(q) \in \{0,\ 0.5,\ 1.0,\ 1.5,\ 2.0,\ 3.0,\ 4.0,\ 6.0,\ -0,\ -0.5,\ -1.0,\ -1.5,\ -2.0,\ -3.0,\ -4.0,\ -6.0\}
$$

GGML（`ggml-common.h`）では整数演算（AVX2 / `dp4a`）と完全整合させるため、**2 倍した整数テーブル `kvalues_fp4[16]`** を定義し、スケール側を $\times 0.5$ します。

$$
\text{kvalues\_fp4} = [0, 1, 2, 3, 4, 6, 8, 12,\ 0, -1, -2, -3, -4, -6, -8, -12]
$$

| 形式 | GGML ID | ブロック長 | バイト長 | bpw | スケール表現 | 特徴 |
| --- | ---: | ---: | ---: | ---: | --- | --- |
| **`MXFP4`** | 39 | 32 要素 | **17 B** | **4.25 bpw** | `uint8 e`（E8M0、32 要素共通） | $d = 2^{e - 127} \times 0.5$。指数のみの 2 の冪スケール（乗算シフト/ビット組立てのみで FP32 化） |
| **`NVFP4`** | 40 | 64 要素 | **36 B** | **4.50 bpw** | `uint8 d[4]`（UE4M3、16 要素毎） | Blackwell 世代ネイティブの 16 要素細粒度 E4M3 スケール（量子化誤差をさらに低減） |

### スケール復号の厳密式

- **E8M0（`e8m0ToFP32Half`）**:
  - $x < 2$: `bits = 0x00200000 << x`（非正規化 $2^{-128}, 2^{-127}$）
  - $x \ge 2$: `bits = (x - 1) << 23`（正規化 $2^{x - 128} = 0.5 \cdot 2^{x - 127}$）
- **UE4M3（`ue4m3ToFP32Half`）**:
  - $x \in \{0, \text{0x7F}\}$: $0.0$
  - $E = (x \gg 3) \mathbin{\&} 15,\ M = x \mathbin{\&} 7$:
    - $E = 0$: $0.5 \cdot M \cdot 2^{-9}$
    - $E > 0$: $0.5 \cdot (1 + M / 8) \cdot 2^{E - 7}$

---

## 2. Blackwell `nativeFP4` Capability 判定

RTX 5060 Ti 実機（NVIDIA Driver 621.40 / Vulkan 1.4）で `vulkaninfo` を検証した結果、Blackwell 世代は公式の **`VK_EXT_shader_ocp_microscaling_types`** 拡張（`shaderFloat4 = true`, `shaderFloat6 = true`, `shaderFloat8UnsignedE8M0 = true`, `shaderMXInt8 = true`）を公開しています。

`VulkanDevice+Initialization.swift` でこの拡張を検出して `capabilities.supportsFloat4 = true`・`maxKernelTier = .nativeFP4` を設定する一方、すべての FP4 シェーダーは標準の Vulkan 1.2 Baseline・Vulkan 1.3 `dp4a`・`VK_KHR_cooperative_matrix`（FP16→FP32 Tensor Core）上で動作するため、**RTX 4000 / AMD RDNA 4 / Intel Arc / Lavapipe でも同一の `MXFP4` / `NVFP4` モデルをそのまま高速実行できます**。

---

## 3. カーネル構成（計 18 本の SPIR-V + AVX2）

1. **CPU Swift SIMD8 & C AVX2 (`FastCPUQuantGEMM` / `amatsubame_simd.c`)**:
   - `vpshufb`（`_mm256_shuffle_epi8`）で 4-bit ニブルを `kvalues_fp4[16]` へ 1 命令変換し、`_mm256_maddubs_epi16` で `Q8_K` 入力と整数内積。
2. **Vulkan Baseline（`linear_fp4.comp` + `_id`）**:
   - 非 4B 境界（`17 B` ブロック由来の任意バイトオフセット）にも対応し、1 スレッド 1 ブロック単位でレジスタ LUT 復号＋Subgroup リダクション。
3. **Vulkan `dp4a` & Indirect MoE（`linear_fp4_dp4a.comp` 全 5 変種 × 2 形式）**:
   - `MXFP4` 1 ブロック（32 要素）＝ `Q8_1` 1 ブロック、`NVFP4` 1 ブロック（64 要素）＝ `Q8_1` 2 ブロックと 1 対 1 で整列し、32 重みあたり 8 回の `dotPacked4x8EXT` と 1〜2 回の `float` FMA で完結。
4. **Vulkan Tensor Core CoopMat Prefill GEMM（`linear_fp4_coopmat.comp` 64×64 & 64×32）**:
   - `BK = 32` タイル単位で `X` を `vec4`（128-bit）コアレス読込しつつ `MXFP4` / `NVFP4` をレジスタ E2M1 LUT から共有メモリへ FP16 展開し、Tensor Core `16×16×16` MMA で処理します（`quantize_q8_1` 不要）。
