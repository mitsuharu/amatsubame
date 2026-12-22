# 39. マルチトークン GPU 完結 `mul_mat_id` とバッチ内スクラッチ再利用

## 目的と背景

PR #58〜#61 によって Decode（`seqLen == 1`）は 2× RTX 5060 Ti で `59.2 tok/s`（定常 `63.5 tok/s`）・2 同期/tok まで高速化できましたが、Prefill（`seqLen = 64`）のプロファイル計測から次のボトルネックが明らかになりました。

- **Prefill の 94.5%（`344.5 / 364.7 ms`）が MoE**: 従来の間接 MoE 経路は `seqLen == 1` 限定だったため、Prefill では 40 層すべてで `moeRouterTopK` を CPU へ同期ダウンロード（計 42 waits）し、256 エキスパートごとに個別ディスパッチ（`quantize_q8_1` 4,349 回、`gather_scatter_rows` 4,624 回、`elementwise_binary` 5,189 回、小スライス GEMV 約 7,000 回）を発行していました。
- **MTP 投機デコードの前提**: `mtp.*` による 2〜4 トークン一括検証（`seqLen = 2..4`）を同期増加なしで動かすためにも、複数トークンの GPU 完結 `mul_mat_id` が不可欠でした。

## 設計と実装

### 1. `pc.inputStride` ビットパックによるマルチトークン `EXPERT_ID` 拡張

全 7 形式のベースライン `_id` シェーダーと全 5 形式の `dp4a` `_id` / `_gate_up_id` シェーダーの PushConstant 構造体サイズを一切変えず、`pc.inputStride` の上位ビットへマルチトークン情報を埋め込みました（[linear_expert.glsl](../../Shaders/glsl/linear_expert.glsl)・[linear_expert_dp4a.glsl](../../Shaders/glsl/linear_expert_dp4a.glsl)）。

- `bits 0..23`: 1 行あたりの入力ストライド（`float` 要素数または `Q8_1` ワード数）
- `bits 24..30`: `topK`（`0` は `seqLen == 1` 互換経路、`>= 1` はマルチトークン経路）
- `bit 31`: `1` = `perSlotInput`（`down_proj` のように `flatSlot` ごとに入力行が進む）、`0` = トークン共有入力（`gate_up` のように `tok = flatSlot / topK` の行を参照）

`gl_WorkGroupID.z = flatSlot`（`0 ..< seqLen * topK`）とし、`moe_reduce_weighted_id.comp` も `groupCountY = seqLen` で全トークンを一括合算します。長大プロンプトでも中間バッファ VRAM を約 16 MiB 以内に収めるため、`Qwen4SparseMoE` では 256 トークン単位でチャンク実行します（チャンク境界でも CPU 同期ゼロ）。

### 2. バッチ内 `.storage` スクラッチ即時再利用（WDDM VRAM 追い出し防止）

Prefill の同期回数が `42 → 6 waits` へ減った副作用として、20 層分の一時バッファ（計 ~160〜200 MiB）がバッチ完了まで `slotPendingReleases` に滞留し、16 GB VRAM の GPU 0 が Windows WDDM のシステム RAM へ追い出される現象（Decode `xferMs = 66 ms`）が実機で発生しました。

そこで `VulkanDevice` に `slotTouchedBuffers: [Set<UInt>]`（2 スロット別）を導入しました。

- `batchActive == true` 中に `.storage`（GPU 専用スクラッチ）が解放された際、**他スロットが飛行中かつそのバッファを参照中でない**場合は、`freeBufferPool` へ即時返却します（プール上限超過時のみ従来通り `slotPendingReleases` で遅延破棄し、`vkDestroyBuffer` の使用中破棄を防ぎます）。
- 同一コマンドバッファ内で次の層が同じ `VkBuffer` を再利用すると、`recordBatchedCompute` の `dirtyReadBuffers` / `dirtyWriteBuffers` が自動的に WAR / WAW パイプラインバリアを挿入するため、Vulkan 仕様上も Validation Layer 上も安全です。
- 併せて待機プール上限 `maxTotalPoolBytes` を `256 MiB → 64 MiB` へ引き下げ、16 GB GPU でのアイドル VRAM 抱え込みを防止しました。

### 3. `linear_q8_0_dp4a` の `subgroupShuffle` 最適化

`linear_q8_0_dp4a.comp` の 2 ブロック（17 `u32`）ペア展開にも `GL_KHR_shader_subgroup_shuffle` を適用し、グローバル重みロード命令を 5 回 → 3 回へ削減しました（`rCount == 1`・`2..4` 双方）。

## 実機ベンチマーク結果（2× RTX 5060 Ti / `Qwen4-35B-A3B-UD-Q4_K_M` / 64 入力 + 64 生成・クリーン 3 回平均）

| 指標 | PR #61（`main`） | 本 PR | 変化 |
| --- | ---: | ---: | ---: |
| Prefill 64 tok | 220.44 tok/s (290.34 ms) | **257.77 tok/s (248.29 ms)** | **+16.9% (-42.1 ms)** |
| Prefill 同期回数（GPU 0 + 1） | 42 waits (21 + 21) | **6 waits (3 + 3)** | **-85.7%** |
| Prefill `quantize_q8_1` 回数 | 4,349 回 (`32.1 ms`) | **490 回 (`8.3 ms`)** | **-88.7% (-23.8 ms)** |
| Prefill `gather_scatter` / `binary` | 4,624 / 5,189 回 (`19.5 ms`) | **0 / 0 回 (`0 ms`)** | **全廃** |
| Decode 64 tok 平均 | 59.19 tok/s (16.90 ms/tok) | **59.55 tok/s (16.79 ms/tok)** | **+0.6%**（ピーク `59.73 tok/s`） |

## 次のステップ

本 PR では各 `(token, slot)` を独立 Z スライス（`rCount == 1`）で処理しているため、Prefill MoE（計 `126 ms`）には同一エキスパートを引いた複数トークン間で重み読み込みを共有する余地（`seq=64` で約 2.3×、`seq=256` で約 3.6×）が残っています。次 PR で GPU グルーピング＋4 行タイル共有（Grouped `mul_mat_id`）を導入し、さらにその上でマルチ GPU MTP 投機デコードを統合します。
