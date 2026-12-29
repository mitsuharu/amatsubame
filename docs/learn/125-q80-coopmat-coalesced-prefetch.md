# 125. `Q8_0` CoopMat 8 連続レーン コアレス `subgroupShuffle` ＆ Tensor Core MMA 重複重み先発行（2× `pp2048` 4,030 tok/s 突破）

## 背景とボトルネック

Phase 27 完了後の `2× UD-Q4_K_M` `pp256` フルプロファイル（`AMATSUBAME_GPU_TIMING=1`）で、`linear_q8_0_coopmat*`（64×64 および 64×32 Split-K）は GPU 1 だけで `19.80 ms`（全体の 31.2%）、2 GPU 合計 **`37.50 ms/chunk`** を占めていました。
例えば `linear_q8_0_coopmat[8192×2048]`（`M=256, N=8192, K=2048`, `8.59 GFLOPs`）の実行時間は `0.362 ms`（実効 **`23.7 TFLOPS`**、RTX 5060 Ti FP16 Tensor Core 理論値の約 25%）に留まっていました。

旧 `Shaders/glsl/linear_q8_0_coopmat.comp` / `linear_q8_0_coopmat32.comp` の実装を確認したところ、以下の 2 つのハードウェアボトルネックが存在していました。

1. **8 行ストライド読込と重複スカラロード**:
   旧コードでは 1 ワープ（32 レーン）が `wRowInGroup = laneId >> 2`（8 行分、`rowWeightBytes = 2,176 B` 間隔）へ分散し、さらに `(blkByte & 2) == 0` 時に `uHead`, `u0`, `u1`, `u2` の最大 4 回のスカラ `LDG.E.32` を発行していたため、1 つの 34 B ブロック（実質 9 ワード）を読むのに 12 回の重複ロードと 8 本の別キャッシュライン参照が発生していました。
2. **重みロードと Tensor Core MMA の完全直列化**:
   K ループが「`X`・`W` ロード → `barrier()` → 16 発の `coopMatMulAdd` → `barrier()`」と直列になっており、17.8 MB の重みが GDDR7 から返る待ち時間と Tensor Core 演算が一切重なっていませんでした。

---

## 設計と実装

`Shaders/glsl/linear_q8_0_coopmat.comp` および `Shaders/glsl/linear_q8_0_coopmat32.comp`（`32×32`・`64×32` 共用）へ、新規 SPIR-V 追加 0・追加 VRAM 0 で以下を導入しました。

### 1. 8 連続レーン × 2 ブロック（68 B = 17 `uint`）コアレス `subgroupShuffle` 展開

`wByteOffset % 4 == 0` かつ偶数ブロック数（`inFeatures % 64 == 0`、Qwen4 実モデルの全 `Q8_0` 射影で 100% 成立）では、2 連続 `Q8_0` ブロック（`BK = 64` 要素 = `68 B`）が常に 4 バイト整列の **連続 17 `uint` ワード（`w[0..16]`）** になります。

- 8 連続レーン（`qIdx = laneId & 7`）が 1 行 × 2 ブロックを担当（4 行/ワープ × 4 パス = 64 行、`coopmat32` は 2 パス = 32 行）：
  - `u0 = wU32[wAddr + qIdx]`（32 B コアレス 1 発）
  - `w8 = wU32[wAddr + 8u]`（ブロードキャスト L1 ヒット）
  - `u1 = wU32[wAddr + 9u + qIdx]`（32 B コアレス 1 発）
- 全レーン一様の `subgroupShuffle`（`sgBase = gl_SubgroupInvocationID & ~7u`, `sgNext = min(id + 1, sgBase + 7)` で Wave32 / Wave64 / Lavapipe Wave8 のすべてで安全）でスケール `d0` と境界ワードを復元し、`(blkByte & 2)` 分岐とループ内の整数乗算を完全排除しました（次反復は `wAddr += 17u` のみ）。
- 非 4 B 整列または奇数ブロック数の入力（小規模ユニットテスト等）は従来の汎用フォールバック経路へ自動分岐します。

### 2. Tensor Core MMA 直前の次反復重み先発行（レジスタソフトウェアパイプライン）

入力 `X`（2 MiB）は 32 MiB L2 に常駐する一方、重み `W`（17.8 MiB）は GDDR7 遅延が支配的です。
そのため `sB` 展開後の最初の `barrier()` 直後・16 発の `coopMatMulAdd` 実行直前に、次反復（`blk + 2`）の重みロード（`64×64` で 12 `uint`、`64×32`/`32×32` で 6 `uint`）をレジスタへ先発行することで、**追加共有メモリ 0 B・追加バリア 0 回** で GDDR7 重み転送と Tensor Core 演算を完全オーバーラップさせました。

---

## 実機計測結果（Windows + RTX 5060 Ti 16 GB × 2 / × 1・Release・診断環境変数すべて OFF・`f16` KV・100% ビット一致）

### カーネル単体（`2× UD-Q4_K_M pp256` GPU 1、`AMATSUBAME_GPU_TIMING=1`）

| カーネル | Phase 27 以前 | **Phase 28-1** | 改善 |
| --- | ---: | ---: | ---: |
| `linear_q8_0_coopmat[8192×2048]` (15 回) | `5.43 ms` | **`3.95 ms`** | **-27.3% (`-1.48 ms`)** |
| `linear_q8_0_coopmat[4096×2048]` (15 回) | `2.89 ms` | **`2.15 ms`** | **-25.6% (`-0.74 ms`)** |
| `linear_q8_0_coopmat[9216×2048]` (6 回) | `2.32 ms` | **`1.77 ms`** | **-23.7% (`-0.55 ms`)** |
| `linear_q8_0_coopmat[2048×4096]` (21 回) | `3.98 ms` | **`3.19 ms`** | **-19.8% (`-0.79 ms`)** |
| `linear_q8_0_coopmat[8192×256]` (42 回) | `2.18 ms` | **`1.78 ms`** | **-18.3% (`-0.40 ms`)** |
| `linear_q8_0_coopmat32_m64_sk4[260×8192]` (42 回) | `3.00 ms` | **`2.53 ms`** | **-15.7% (`-0.47 ms`)** |
| **GPU 1 `seq=256` 全カーネル合計** | `63.56 ms` | **`57.20 ms`** | **-10.0% (`-6.36 ms/chunk`!!)** |

### End-to-End クリーン Release（100% ビット一致）

| モデル / 指標 | Phase 27 以前 | **Phase 28-1** | 改善 / `llama.cpp` Vulkan 比 |
| --- | ---: | ---: | ---: |
| **2× `UD-Q4_K_M` `pp64`** | `960.2 tok/s` (`66.66 ms`) | **`1,012.89 tok/s`** (`63.19 ms`) | **+5.5%・初の 1,000 tok/s 突破 (`130.0%`)!!** |
| **2× `UD-Q4_K_M` `pp256`** | `2,124.4 tok/s` (`120.51 ms`) | **`2,281.13 tok/s`** (`112.23 ms`) | **+7.4%・初の 2,200 tok/s 突破 (`120.3%`)!!** |
| **2× `UD-Q4_K_M` `pp2048`** | `3,966.9 tok/s` (`516.27 ms`) | **`4,030.29 tok/s`** (`508.15 ms`) | **-8.12 ms・初の 4,000 tok/s 突破 (`174.2%`)!!** |
| **2× `UD-Q4_K_M` `pp4096`** | `3,376.2 tok/s` (`1,213.2 ms`) | **`3,641.83 tok/s`** (`1,124.71 ms`) | **-88.5 ms / +7.9% (`175.9%`)!!** |
| **1× `UD-IQ2_M` `pp64`** | `1,304.2 tok/s` (`49.07 ms`) | **`1,322.79 tok/s`** (`48.38 ms`) | **+1.4%（単機最速更新!!）** |
| **1× `UD-IQ2_M` `pp256`** | `2,406.5 tok/s` (`106.38 ms`) | **`2,468.16 tok/s`** (`103.72 ms`) | **+2.6% (`-2.66 ms`)** |
| **1× `UD-IQ2_M` `pp2048`** | `2,581.5 tok/s` (`793.34 ms`) | **`2,635.12 tok/s`** (`777.19 ms`) | **-16.15 ms・単機初の 2,600 tok/s 突破!!** |

---

## 検証内容

- `Shaders/compile.sh --check`（全 376 SPIR-V・`glsl.sha256` 一致）
- `AMATSUBAME_RUN_VULKAN_TESTS=1 AMATSUBAME_VULKAN_VALIDATION=1 swift test --filter "Phase28Q80CoopMatPrefetchTests|Phase20Q80SplitKCoopMatTests|Phase16CoopMatAndSharedExpertFusionTests"`（高速経路・非 4 B 整列・奇数ブロック・端数境界すべて CPU と一致、Validation エラー 0）
- `2× UD-Q4_K_M` および `1× UD-IQ2_M` Release クリーン計測で生成トークン 100% ビット一致。
