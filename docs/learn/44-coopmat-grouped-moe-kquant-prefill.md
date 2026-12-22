# 44. Cooperative Matrix によるグループ化 MoE K-Quant Prefill 高速化

## 1. 背景とボトルネックの正体

PR #66 で非 MoE 層の `Q8_0` / `BF16` 線形演算へ `VK_KHR_cooperative_matrix`（Tensor Core 16×16×16 MMA）を導入し、PR #67 で Subgroup レジスタ常駐 Flash GQA と GPU FP16 KV キャッシュを実装した結果、`Qwen4-35B-A3B`（UD-Q4_K_M・2× RTX 5060 Ti 16 GB）の `seq=256` Prefill GPU 実行時間 `377.81 ms` の内訳は次の状態になっていました。

| カテゴリ（`seq=256`・PR #67 時点） | GPU 時間 | 割合 |
| --- | ---: | ---: |
| **MoE グループ化 `dp4a`（`Q4_K` / `Q5_K` / `Q6_K` / `IQ4_XS`）** | **`241.67 ms`** | **64.0%** |
| 非 MoE `Q8_0`（CoopMat + 細長 `dp4a` + `quantize_q8_1`） | `~47 ms` | 12.4% |
| `rmsnorm` / `hc_stream_inject` | `27.74 ms` | 7.3% |
| `linear_f32`（router gate 等） | `17.35 ms` | 4.6% |
| `gqa_attention` | `8.16 ms` | 2.2% |

従来の 4 行グルーピング（PR #64: `moe_group_tiles` + `dp4a`）には、長文 Prefill で次の 3 つの天井がありました。

1. **最大 4 行/タイルによる重み帯域の再読み出し**: `seq=256, topK=8` では `totalSlots = 2048` が 256 Expert へ分配され、平均 8 スロット・人気 Expert では 16〜32 スロットが集中します。4 行タイルでは同じ Expert の K-Quant 重みを 2〜8 回も再読み込み・再デコードしていました。
2. **毎層 2 回の `quantize_q8_1` ディスパッチとフルバリア**: `dp4a` 経路は入力 `X` を毎回 `Q8_1` へ事前量子化するため、Prefill 1 回あたり 80 回の追加ディスパッチとバリアが発生していました。
3. **非 Tensor Core 演算密度**: `dotPacked4x8EXT`（`dp4a`）は 1 命令あたり 4 積和ですが、Tensor Core の `16×16×16` MMA（`coopMatMulAdd`）は 1 Warp で 4096 積和を一括処理できます。

---

## 2. 設計: 16 行エキスパートグルーピング × 16×64×32 CoopMat K-Quant

### 2.1 16 行タイル記述子（`moe_group_tiles_16.comp`）

`moe_group_tiles.comp`（4 行タイル）と同じ 12 KiB 共有メモリ構成（Vulkan 最小保証 16 KiB 以内）を維持しつつ、1 タイルあたりの最大行数を **4 行 → 16 行**へ拡張しました。

- タイル数上限: 各アクティブ Expert が最大 1 回の端数タイル（$+15/16$）しか生まないため、総タイル数は数学的に
  $$T_{\max} = \min\!\left(S,\;\left\lfloor\frac{S + 15 E}{16}\right\rfloor\right)$$
  （$S = \text{seqLen} \times \text{topK}$、$E = \text{numExperts}$）を超えません。
- 記述子レイアウト: 1 タイルあたり 20 `uint32`（80 B）で `[expertId, rCount (1..16), flatSlot0..15]` を出力し、シェーダー先頭で 16 スレッドが `sYRow[16]`・`sXBase[16]` へキャッシュすることで、内側の K ループからタイル参照と整数除算（`yRow / topK`）を排除しています。

### 2.2 16×64×32 CoopMat K-Quant 統合カーネル（`linear_moe_kquant_coopmat.comp`）

1 ワークグループ（4 Warp = 128 スレッド）で **最大 16 行 × 64 出力列**を処理し、各 Warp が 16×16 の出力サブタイルを担当します（`acc` は通常時 1 個・`FUSED_GATE_UP` 時 2 個のみと低レジスタ設計）。

- **K ステップ設計（`BK = 32`）**: `Q4_K` / `Q5_K` / `Q6_K` / `IQ4_XS` はすべて 256 要素スーパーブロック = 8 個の 32 要素サブブロックで構成されます。
  - 外側ループ（`sb = 0..<inFeatures/256`）でスーパーブロック共通ヘッダ（`d, dmin, scales`、および `Q5_K` の `qh[4]`）を **1 回だけ**レジスタへ先読みします。
  - 内側ループ（`sub = 0..<8`）で 128 スレッド（2 スレッド/出力列 × 16 要素/スレッド）が重みを FP16 共有メモリ `sB[64 × 40]`（`TILE_STRIDE = 40` で 16B 整列・バンクコンフリクト回避）へオンザフライ展開し、同時に FP32 入力 `X` を直接 `sA[16 × 40]` へ FP16 変換格納します（`quantize_q8_1` 不要）。
  - `kOff = 0, 16` の 2 ステップで `coopMatMulAdd` を実行し、末尾にワープ専用 `sC[warpId][256]` 経由で `rCount` 行 × 有効列（`c < outFeatures`）へスキャッタ書き出しします（16B ストライド非整列の任意 `outFeatures` にも対応）。

### 2.3 実機プロファイルで解決した 3 つの重要ポイント

1. **`IQ4_XS` LUT のローカルメモリスピル解消**:
   - 初版で `const float IQ4_LUT[16]` を動的添字で参照したところ、NVIDIA コンパイラがローカルメモリへスピルし、`linear_iq4_xs_moe_gate_up_coopmat`（8 回）だけで `60.66 ms` を要しました。
   - 16 要素の符号付き 8 bit テーブルを 4 個の `uint32` 即値にパックし `bitfieldExtract` で復元するレジスタ専用 `iq4Lut()` へ変更した結果、`60.66 ms → 33.89 ms` へ 1.79× 短縮しました。
2. **`FUSED_GATE_UP` の二重 `sB`（`sB` + `sBUp`）によるバリア半減**:
   - 初版では単一の `sB` を Gate と Up で使い回したため 1 サブブロックあたり 4 回の `barrier()`（`inFeatures=2048` で 256 回/WG）が発生していました。
   - `sBUp[64 × 40]` を併設（総共有メモリ `15,744 B = 15.375 KiB < 16 KiB` 最小保証）し、Gate と Up の重み展開を同一フェーズで並列発行することでバリアを **4 回 → 2 回/サブブロック**へ半減し、`Q4_K` / `Q5_K` Gate+Up も大幅に短縮しました。
3. **`sC[warpId]` 再利用時のメモリモデル同期と Blackwell Transfer→Compute バリア修正**:
   - `FUSED_GATE_UP` 出力時の `sC[warpId]` 再利用（Gate 読出し → Up `coopMatStore`）に `subgroupMemoryBarrierShared()` を明示追加し、サブグループ内の共有メモリ再順序化による非決定性を完全に根絶しました。
   - 併せて、RTX 5060 Ti（Blackwell）実機で `vkCmdCopyBuffer`（Copy Engine）直後の Compute 参照で観測された転送可視性競合に対し、`VulkanDevice` に `hasPendingTransferWrite` 追跡を導入し、Transfer 介在バリアのみ `ALL_COMMANDS + MEMORY_WRITE -> MEMORY_READ|MEMORY_WRITE`、純粋 Compute 間は軽量な `COMPUTE_SHADER` 専用バリアへ分離しました。

---

## 3. 2× RTX 5060 Ti 実機ベンチマーク結果

詳細は [docs/performance.md](../performance.md) を参照してください（`Qwen4-35B-A3B` UD-Q4_K_M、クリーン条件）。

- **Prefill `seq=256`（`f32` / `f16` KV）**: `535.39 tok/s (478.2 ms)` → **`753.20 tok/s (339.9 ms, peak 757.27 tok/s)`** / `f16`: **`751.34 tok/s (340.7 ms)`**（**+40.7% 高速化**、`llama-server` CUDA `602.9 tok/s` を **+25.6% 上回る**）
- **Prefill `seq=64`（`f32` / `f16` KV）**: `438.94 tok/s (145.8 ms)` → **`481.54 tok/s (132.9 ms, peak 482.18 tok/s)`** / `f16` peak: **`487.18 tok/s (131.4 ms)`**（**+9.7% 高速化**）
- **MTP 投機的デコード（`draft=3`, `64/64`）**: **`77.63 tok/s (12.88 ms/tok, peak 77.74 tok/s)`**（受諾率 `41/65 = 63.08%`、`2.78 tok/step`、`llama.cpp` CUDA 単発の **82.3%**）
- **GPU 内訳（`seq=256`）**: MoE 合計 `241.67 ms → 186.69 ms`（特に `Q5_K` down は `81.39 ms → 37.86 ms` で **2.15× 高速化**、`Q6_K` down は `18.04 ms → 11.91 ms` で **1.51× 高速化**）、`quantize_q8_1` 呼出し回数半減（160 → 80 回）。
- **決定性**: `64/64`（`f32`/`f16`/`Spec`）・`256/8`（`f32`/`f16`）すべてで複数回実行の `generated_tokens` 100% ビット一致を確認。
