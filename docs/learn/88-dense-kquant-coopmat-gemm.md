# 88. 非 MoE Dense `Q4_K` / `Q5_K` / `Q6_K` の Tensor Core CoopMat GEMM 化

Phase 19-1 では、これまで非間接（Dense）射影で `quantize_q8_1` + `dp4a` 経路へ落ちていた **`Q4_K` / `Q5_K` / `Q6_K` 重みの Prefill GEMM** を、Tensor Core（`VK_KHR_cooperative_matrix` 16×16×16 FP16 → FP32 累積）で実行する専用シェーダーテンプレート `Shaders/glsl/linear_kquant_coopmat.comp` を実装しました。

---

## 1. 背景：なぜ `UD-IQ2_M` や標準 K-Quant チェックポイントの Prefill が遅かったのか

従来の `VulkanKernelDispatcher` では、`Q8_0` / `BF16` / `FP16` / `FP32` の Dense 重みには Tensor Core CoopMat カーネルを用意していた一方、MoE 以外の **Dense 射影（`attn_qkv_gate`・`ssm_out`・Shared Expert `gate`/`up`/`down`・`lm_head` 等）** が `Q4_K` / `Q5_K` / `Q6_K` で量子化されている場合は `baselineQ4K` / `baselineQ5K` / `baselineQ6K`（実体は `quantize_q8_1` + `dp4a`）へフォールバックしていました。

実際、`Qwen4-35B-A3B-UD-IQ2_M`（1× RTX 5060 Ti 16 GB 単機全層常駐）の `pp256` プロファイルでは、GPU 時間 `284 ms` のうち **約 61%（`175 ms`）** がこれら Dense `Q4_K`/`Q5_K`/`Q6_K` 射影の `dp4a` に費やされていました。

`dp4a` 経路には Prefill 時の 3 つの非効率があります。

1. **入力の `quantize_q8_1` ディスパッチ＋フルバリアが毎回必要**
2. **K-Quant スーパーブロック（256 要素）のヘッダ・スケール展開が 1〜4 行ごとに反復される**（演算強度が低い）
3. **Tensor Core（FP16 MMA）ではなく INT8 `dp4a` ALU を使うためピーク FLOPS が桁違いに低い**

---

## 2. 設計：`linear_kquant_coopmat.comp`（64×64 & 64×32 二段タイル）

### 2.1 1 テンプレートから 6 本の SPIR-V を生成

`Shaders/glsl/linear_kquant_coopmat.comp` を `#define FORMAT_Q4_K / FORMAT_Q5_K / FORMAT_Q6_K` および `-DTILE_N32` でパラメータ化し、`Shaders/compile.sh` から以下 6 本の SPIR-V を生成します。

- `linear_q4_k_coopmat`（64×64）/ `linear_q4_k_coopmat_m64n32`（64×32）
- `linear_q5_k_coopmat`（64×64）/ `linear_q5_k_coopmat_m64n32`（64×32）
- `linear_q6_k_coopmat`（64×64）/ `linear_q6_k_coopmat_m64n32`（64×32）

### 2.2 スーパーブロック単位のヘッダ 1 回展開 & 128-bit `LDG.E.128` ロード

- 外側ループをスーパーブロック `sb = 0 ..< inFeatures / 256`、内側ループをサブブロック `sub = 0 ..< 8`（`BK = 32`）の 2 重ループとし、`dm`（`d`, `dmin`）や 6-bit スケール `s0..s2`、`Q5_K` の上位ビット `qhV`、`Q6_K` の `d` を **256 要素あたり 1 回だけロードして 64 行で共有** します。
- **`Q4_K`（144 B = 9×16 B）と `Q5_K`（176 B = 11×16 B）** はスーパーブロック・ヘッダ・量子化バイトのすべてが 16 B アラインされるため、`uvec4 wU32x4[]` SSBO による真の 128-bit ロード（`LDG.E.128`）でロード命令数を 1/4 に削減しています（`byteOffset % 16 == 0` ゲート付き）。
- **`Q6_K`（210 B）** は 2 B 単位のため `uint wU32[]`＋`readU32LE`/`readU16LE`/`readI8` で任意オフセット（`byteOffset % 2 == 0`）に対応しています。
- 入力 `X` も `vec4 xData4[]`（128-bit `LDG.E.128`）で 64 行 × 32 列を 4 反復コアレス読込し、`quantize_q8_1` を完全に撤廃しました。
- 出力書き戻しは 16×16 内部タイルかつ 16 B アライン時は `coopMatStore` で直接 `yData` へ書き込み、端数境界のみ `sC[warpId]` 経由で安全に書き出します。

### 2.3 2 ウェーブ占有率ゲートによる `64×64` vs `64×32` 切替

`VulkanKernelDispatcher` では `rows >= 16`・`outFeatures >= 32`・`inFeatures % 256 == 0` のときに以下で切り替えます。

- `((rows + 63) / 64) * ((outFeatures + 63) / 64) >= 64` → **`64×64` CoopMat**（各ワープが `2×2` の `16×16` サブタイルを担当、最大演算密度）
- それ以外（例: `pp64` や `[512×2048]` 等の細長形状）→ **`64×32` CoopMat**（WG 数を 2 倍にして SM/CU 占有率を稼ぎつつ、各ワープが `matB` を縦 2 個の `matA0`/`matA1` で 2× 再利用）

---

## 3. 実測効果（1× RTX 5060 Ti 16 GB・`Qwen4-35B-A3B-UD-IQ2_M`・クリーン Release）

| 指標（`f16` KV・オフロード 0） | Phase 17-2（`dp4a`） | **Phase 19-1（Dense K-Quant CoopMat）** | 改善幅 |
| --- | ---: | ---: | ---: |
| **Prefill `pp64`** | `407.1 tok/s` (`157.2 ms`) | **`560.2 tok/s`** (`114.2 ms`) | **+37.6%** |
| **Prefill `pp256`** | `611.7 tok/s` (`418.5 ms`) | **`1,401.3 tok/s`** (`182.7 ms`) | **2.29× 高速!!** |
| **Prefill `pp2048`** | `623.0 tok/s` (`3,287.5 ms`) | **`1,468.9–1,472.1 tok/s`** (`1,391.2 ms`) | **2.36× 高速（`-1.90 s`・出力完全一致!!）** |
| **Decode `tg64 @ d=64`** | `78.96 tok/s` | **`81.59 tok/s`**（`d=256`: **`82.13 tok/s`**） | +3.3%（Phase 18 効果込み） |
| **長文 Decode `tg16 @ d=2048`** | `70.34 tok/s` | **`74.72–75.76 tok/s`** | +7.7% |

また、2× RTX 5060 Ti（`UD-Q4_K_M`）では `pp256` `1,429.5 tok/s`・`pp2048` `2,299.8 tok/s` と回帰ゼロ・出力トークン完全一致を確認しました。
