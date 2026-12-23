# パフォーマンスベンチマーク記録（`docs/performance.md`）

`amatsubame` の実モデル推論パフォーマンス（Prefill・Decode・投機的デコード・KV VRAM・GPU 同期回数）と `llama.cpp` との実機比較、および PR ごとの改善履歴を一元管理するドキュメントです。

> **運用ルール（[AGENTS.md](../AGENTS.md) 準拠）**:
> 推論速度・メモリ使用量・GPU 同期回数などパフォーマンスに影響する変更を行った PR では、**必ずクリーン条件で実測し、PR 概要と本ファイルの両方へ記録**します。

---

## 1. 最新サマリー & `llama.cpp` 実機比較

### 1.1 Windows + 2× RTX 5060 Ti 16 GB（最新 `main`: PR #77 時点）

- **対象モデル**: `unsloth/Qwen4-35B-A3B-GGUF`（`UD-Q4_K_M`、2 分割 GGUF、計 32.77 GB）
- **ハードウェア**: NVIDIA GeForce RTX 5060 Ti 16 GB × 2（GDDR7 448 GB/s・36 SM / GPU、Vulkan 1.4 / `VK_KHR_cooperative_matrix` + `dp4a`）
- **比較対象**: Unsloth Desktop 同梱 `llama.cpp` `b13171` (`368fbb730`)、CUDA バックエンド、layer 分割、`fit-target 1024 MiB`、FP32 KV（デスクトップ UI 通信・描画時間は除外）

| 実装 / 条件 | GPU 枚数 | Prefill `seq=64` | Prefill `seq=256` / 長文 `2048` / `4096` | Decode（通常 `64/64` / 長文 `2048` / `4096`） | Decode（MTP `draft=3`） | KV VRAM |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **amatsubame Vulkan（PR #77・GPU 完結 Sparse Attention）** *(注 1)* | 2 | *(PR #75)* 446.69 tok/s | `2048`: **1,033.7** / **`4096`: 1,048.88 tok/s** (avg **`1,042.03`**) | **`2048/16 f16`: 67.80 tok/s** (avg `63.87`, PR #76 比 **8.55×**) / **`4096/32 f16`: 50.73 tok/s** (avg `47.82`) | — | `2048 f16`: 52.88 MiB / `4096 f16`: **105.79 MiB** |
| *(同条件 A/B 対照)* amatsubame Vulkan（PR #76・チャンク 256＋動的 `22/18`） *(注 1)* | 2 | *(PR #75 同等)* 446.69 tok/s | `256`: 702.58 / `768`: **905.01** (+58.6%) / `2048`: **1,173.16 tok/s** (avg `1,168.77`) | `64/64`: *(PR #75)* 63.02 / `1920/16 f16`: 53.37 / `2048/16 f16`: 7.93 *(CPU 移行)* | — | `64/64`: 5.58 MiB / `2048 f16`: 40.31 MiB |
| *(同条件 A/B 対照)* amatsubame Vulkan（PR #75・`f32` KV・動的 `22/18`） *(注 1)* | 2 | **446.69 tok/s** peak (avg `429.51`, `143.3 ms`) *(GPU 1 1522 MHz)* | `256`: **744.43 tok/s** peak (avg `722.94`) / `2048`: OOM | **63.02 tok/s** peak (avg `62.62`, `15.87 ms/tok`；GPU 1 `7.41 ms`) | — | 5.58 MiB（GPU 0 `10.90 GiB` / GPU 1 `10.81 GiB`） |
| *(同条件 A/B 対照)* amatsubame Vulkan（PR #74・`f32` KV） *(注 1)* | 2 | 428.40 tok/s (`149.4 ms`) | 701.25 tok/s (avg `666.95`, `365.1 ms`) | 62.10 tok/s (`16.10 ms/tok`；長文 `768/16 f16` Split-K `<0.06 ms/層`) | — | 5.58 MiB (`768/16 f16`: 19.12 MiB) |
| *(同条件 A/B 対照)* amatsubame Vulkan（PR #73・`f32` KV） *(注 1)* | 2 | 424.81 tok/s (`150.7 ms`) | 520.67 tok/s (`491.7 ms`) | **66.80 tok/s** (avg `64.27`, `14.97 ms/tok`；PR #70 比 **+31.1%**) | 65.74 tok/s (`41.7 ms/verify`、`65.1%` 受諾) | 5.58 MiB |
| *(同条件 A/B 対照)* amatsubame Vulkan（PR #73・`f16` KV） *(注 1)* | 2 | 422.35 tok/s (`151.5 ms`) | — | 61.21 tok/s (`16.34 ms/tok`) | — | **3.10 MiB**（KV 本体 -50%） |
| *(同条件 A/B 対照)* amatsubame Vulkan（PR #72・`f32` KV） *(注 1)* | 2 | 382.58 tok/s (`167.3 ms`) | 599.72 tok/s (`426.9 ms`) | 60.04 tok/s (avg `59.72`, `16.66 ms/tok`) | 81.58 tok/s (`12.26 ms/tok`, `3.56 tok/step`) | 5.58 MiB |
| *(同条件 A/B 対照)* amatsubame Vulkan（PR #71・`f32` KV） *(注 1)* | 2 | 385.33 tok/s (`166.1 ms`) | 562.86 tok/s (`454.8 ms`) | 57.70 tok/s (avg `57.05`, `17.33 ms/tok`) | **87.85 tok/s** (`11.38 ms/tok`, `3.56 tok/step`) | 5.58 MiB |
| *(同条件 A/B 対照)* amatsubame Vulkan（PR #70・`f32` KV） *(注 1)* | 2 | 368.23 tok/s (`173.8 ms`) | — | 50.96 tok/s (`19.62 ms/tok`) | — | 5.58 MiB |
| **amatsubame Vulkan（PR #70・フルブースト・`f32` KV）** | 2 | **481.54 tok/s** (`132.9 ms`, peak **482.2**) | **753.20 tok/s** (`339.9 ms`, peak **757.3**) | **64.00 tok/s** (peak `64.75`, `15.45 ms/tok`) | **77.63 tok/s** (peak **77.74**, `12.86 ms/tok`) | 5.58 MiB |
| **amatsubame Vulkan（PR #70・フルブースト・`f16` KV）** | 2 | **464.28 tok/s** (peak **487.2**, `131.4 ms`) | **751.34 tok/s** (`340.7 ms`, peak **751.4**) | **64.98 tok/s** (peak **65.29**, `15.32 ms/tok`) | — | **3.10 MiB**（KV 本体 -50%） |
| *(参考)* amatsubame Vulkan（PR #67・`f32` KV） | 2 | 438.94 tok/s (`145.8 ms`) | 535.39 tok/s (`478.2 ms`) | 65.69 tok/s (`15.22 ms/tok`) | *(PR #65)* 75.02 tok/s | 5.58 MiB |
| *(参考)* amatsubame Vulkan（PR #58・1 枚オフロード） | 1 | 170.67 tok/s (`375 ms`) | — | 33.60 tok/s | — | — |
| **Unsloth `llama-server` (CUDA)** | 1 | 211.30 tok/s (`303.1 ms`) | — | 58.89 tok/s | — | — |
| **Unsloth `llama-server` (CUDA)** | 2 | **602.93 tok/s** (`106.2 ms`) | — | **94.42 tok/s** (`10.59 ms/tok`) | — | — |
| **Unsloth `llama-bench` (CUDA)** | 1 | 182.88 tok/s (`353.5 ms`) | — | 53.84 tok/s | — | — |
| **Unsloth `llama-bench` (CUDA)** | 2 | **1215.88 tok/s** (`52.9 ms`) | — | **94.39 tok/s** (`10.59 ms/tok`) | — | — |

#### `llama.cpp` CUDA（2 枚）との現在位置（PR #77 時点）

- *(注 1: PR #71〜#77 実測セッションでは実行中 `nvidia-smi` 上で GPU 0 が `2872 MHz` フルブーストする一方、WDDM GUI コンテキストを保持する GPU 1 が `1522 MHz` へクロック制限されていたため、同一マシン状態での PR #70〜#76 対照値と併記しています。PR #77 では `seq > indexerBudget (2048)` の Lightning Indexer（増分グループプーリング＋並列スコア算出＋4 パス IEEE-754 Radix Top-K＋Bitonic Sort）とスパース Split-K FlashDecoding を 100% GPU 完結化し、`2048/16 f16` Decode が `7.93 → 67.80 tok/s`（**8.55× peak / 8.05× avg、100% ビット一致**）、`4096/32 f16` も Prefill **`1,048.88 tok/s`**・Decode **`50.73 tok/s`**（KV 計 `105.79 MiB`）を達成しました。）*
- **Prefill**: PR #74〜#77 の CoopMat 32×64×32 ＋動的 `22/18` ＋256 チャンクパイプライン並列＋GPU スパース Attention により、GPU 1 `1522 MHz` 制約下でも `seq=256` **`744.4 tok/s`**・`seq=768` **`905.0 tok/s`**・`seq=2048` **`1,033.7〜1,173.2 tok/s`**・**`seq=4096` `1,048.9 tok/s`**（フルブースト時 **1,400〜1,500+ tok/s 圏**）。`llama-server` CUDA（`602.9 tok/s`）を大きく上回り、4K 長文でも速度低下せず維持します。
- **通常 Decode**: 同一クロック条件のクリーン A/B で PR #70 `50.96` → PR #71 `57.70` → PR #72 `60.04` → **PR #73 `66.80 tok/s`（`14.97 ms/tok`、2 回平均 `64.27 tok/s`、`-4.65 ms/tok` / +31.1%）**。GPU 1 が省電力クロック `1522 MHz` の状態でも、従来のフルブースト時（PR #70 `64.00 tok/s`）を上回る速度へ到達しました。
- **投機的デコード（MTP `draft=3`）**: 検証ステップ単価は PR #72 `42.90 ms/verify` → PR #73 **`41.66 ms/verify`（-2.9%）** へ短縮（受諾率が高い定常系列では `87.85+ tok/s`、`llama.cpp` CUDA 単発の 93% 圏）。
- **計測条件の注記**:
  - `amatsubame bench` はウォームアップ 1 回後の複数回平均（Validation / Profile / GPU Timing OFF）。同一設定内の複数回実行で 100% ビット一致を確認。
  - `llama-server` は同一 64 入力 ID（`1 + 17i`）・greedy・キャッシュ再利用なし・64 生成の初回除く 2 回平均。2 トークン目以降で生成列が分岐するため厳密な同一演算量比較ではない参考値です。

#### マルチターン Prompt Caching 実測（PR #78・`amatsubame serve`・2× RTX 5060 Ti・`f16` KV・2,200+ tok）

実エージェント運用（約 2,200 トークンのシステムプロンプト、スパース境界 `2,048` 跨ぎ）を想定した Release ビルド・クリーン条件での `/v1/chat/completions` TTFT 計測結果です。

| シナリオ | 総入力 tok | 再利用 tok（割合） | TTFT | コールド比 | 備考 |
| --- | ---: | ---: | ---: | ---: | --- |
| Turn 1（コールド・`thinking=off`） | 2,222 | 0 (`0.0%`) | `3,016 ms` | 1.00× | 基準（チェックポイント採取込み） |
| Turn 2b 比較用（キャッシュ消去後コールド） | 2,220 | 0 (`0.0%`) | `3,344 ms` | 1.00× | 出力一致検証ベースライン |
| **Turn 2a（直接追記・Live Exact）** | 2,267 | **2,245 (`99.0%`)** | **`312 ms`** | **9.67× 高速** | VRAM 常駐キャッシュを 0 ms で再利用 |
| **Turn 2b（新規セッション同一 system・Pinned Rollback）** | 2,220 | **2,197 (`99.0%`)** | **`313 ms`** | **10.68× 高速** | コールド出力と **100% 完全一致** |
| **Turn 3a（`reasoning_effort` 変更・512 ストライド）** | 2,217 | **1,536 (`69.3%`)** | **`1,297 ms`** | **2.33× 高速** | system 末尾変更でも途中境界から部分再利用 |
| **Turn 3b（`<think>` 省略・`preGenBoundary` Rollback）** | 2,249 | **2,216 (`98.5%`)** | **`296 ms`** | **10.2–11.3× 高速** | ホスト RAM `315.5 MiB`（5 点）・追加 VRAM **0 B** |

---

### 1.2 Ubuntu Linux + RTX 4070 12 GB 単機ハイブリッド（PR #30 時点）

12 GB VRAM に収まらない 33 GB モデルを「GPU 常駐 + AVX2 `Q8_K` CPU ハイブリッド MoE オフロード」で動かした環境での比較です（以降の主検証機が Windows 2× RTX 5060 Ti へ移行したため、PR #30 が RTX 4070 での最新計測値です）。

- **ハードウェア**: NVIDIA GeForce RTX 4070 12 GB + AMD Ryzen 7 5700X（64 GB RAM）
- **比較対象**: `llama.cpp b13368`（CUDA 12.8）

| 指標 | amatsubame 初期 (PR #25) | amatsubame (PR #30) | `llama.cpp b13368` (CUDA 12.8) | 比較 |
| --- | ---: | ---: | ---: | --- |
| モデルロード時間 | ~2.5 s | **1.30 s** | 2.39 s | **1.84× 高速** |
| Prefill (`pp16`) | 1.62 tok/s | **101.06 tok/s** | 86.89 tok/s *(25 tok)* | 上回る |
| Prefill (`pp64`) | 1.62 tok/s | **152.79 tok/s** | 150.40 tok/s | **+1.6%（上回る）** |
| Decode (`tg16`, 平均 / ピーク) | 0.37 tok/s | **37.11–38.50 tok/s** (`45.0`) | 40.80 tok/s | 91–94% |
| Decode (`tg64`, ハイブリッド) | 0.37 tok/s | **29.26 tok/s** | 41.09 tok/s | 71% |
| 日本語 128 tok CLI 総時間 | — | **5.84 s** | 8.92 s | **1.53× 高速** |

---

## 2. PR 別パフォーマンス改善履歴

### 2.1 Series B: 2× RTX 5060 Ti 16 GB マルチ GPU 最適化（PR #46〜#77）

| PR | 日付 | Prefill `seq=64` | Prefill `seq=256` | Decode `64/64` | Decode 同期回数 | 主な変更内容 | 学習ドキュメント |
| --- | --- | ---: | ---: | ---: | ---: | --- | --- |
| PR #46 | 2026-12-21 | 133.45 tok/s *(160 gen)* | — | 31.42 tok/s *(6 回平均)* | ~78 waits | MoE 19 層を副 GPU へ自動分散（CPU フォールバック 44,561→0） | [33-multi-gpu-placement.md](learn/33-multi-gpu-placement.md) |
| PR #56 | 2026-12-22 | 157.25 tok/s | — | 26.36 tok/s | 84 waits (46+38) | GPU 別同期・転送計測、高分解能時計（Step 1） | [34-gpu-profile.md](learn/34-gpu-profile.md) |
| PR #57 | 2026-12-22 | 157.25 tok/s | — | 34.18 tok/s | 47 waits (26+21) | 連続層分割（GPU 0: `0..<20` / GPU 1: `20..<40`）＋ KV/GDN 所有権（Step 2） | [35-gpu-stages.md](learn/35-gpu-stages.md) |
| PR #58 | 2026-12-22 | 164.10 tok/s (`390 ms`) | — | 44.30 tok/s (`22.57 ms`) | 7 waits (6+1) | 全 7 形式の GPU 完結 `mul_mat_id`（Step 3） | [36-indirect-moe.md](learn/36-indirect-moe.md) |
| PR #59 | 2026-12-22 | 166.3 tok/s (`385 ms`) | — | 46.15 tok/s (`21.67 ms`) | **2 waits (1+1)** | `expandStreams`・Layer 1 PLE の GPU 完結化 | — |
| PR #60 | 2026-12-22 | 179.7 tok/s (`356 ms`) | — | 46.09 tok/s (`21.70 ms`) | 2 waits (1+1) | 全 5 形式 `dp4a` + 融合 Gate/Up/SiLU + GPU タイムスタンプ計測 | [37-dp4a-and-fused-moe.md](learn/37-dp4a-and-fused-moe.md) |
| PR #61 | 2026-12-22 | 220.44 tok/s (`290.3 ms`) | — | 59.19 tok/s (定常 `63.5`) | 2 waits (1+1) | GDN128 レジスタ化・融合 4 カーネル・`VK_KHR_push_descriptor`・`kickPendingWork()` | [38-vulkan-overhead-and-kernel-fusion.md](learn/38-vulkan-overhead-and-kernel-fusion.md) |
| PR #63 | 2026-12-22 | 257.77 tok/s (`248.3 ms`) | 253.11 tok/s (`1011.4 ms`) | 59.55 tok/s (`16.79 ms`) | 2 waits (1+1) | Prefill/Multi-Token 一括間接 MoE・`Q8_0` shuffle・バッチ内 `.storage` 再利用 | [39-batched-indirect-moe-and-scratch-reuse.md](learn/39-batched-indirect-moe-and-scratch-reuse.md) |
| PR #64 | 2026-12-22 | 343.84 tok/s (`186.1 ms`) | 354.74 tok/s (`721.7 ms`) | 59.76 tok/s (`16.73 ms`) | 2 waits (1+1) | `moe_group_tiles` 4 行エキスパートグルーピングタイリング（全 5 形式・決定論化） | [40-grouped-moe-4row-tiling.md](learn/40-grouped-moe-4row-tiling.md) |
| PR #65 | 2026-12-22 | 344.78 tok/s (`185.6 ms`) | — | 59.63 / **Spec `75.02`** | 2 waits (1+1) | マルチ GPU MTP GPU 完結・`argmax_rows`・PLE GPU スナップショット・GDN ゼロコピー | [41-multi-gpu-mtp-speculative-optimization.md](learn/41-multi-gpu-mtp-speculative-optimization.md) |
| PR #66 | 2026-12-22 | 431.17 tok/s (`148.4 ms`) | 514.65 tok/s (`497.4 ms`) | 59.80 tok/s (peak `60.00`) | 2 waits (1+1) | `VK_KHR_cooperative_matrix` 64×64×32 Q8_0/BF16 Prefill GEMM + SM 占有率ゲート | [42-coopmat-q80-bf16-prefill-gemm.md](learn/42-coopmat-q80-bf16-prefill-gemm.md) |
| PR #67 | 2026-12-22 | 438.94 (`f16`: 443.78) | 535.39 (peak 538.25) | 65.69 (`f16` peak 65.99) | 2 waits (1+1) | Subgroup レジスタ常駐 Flash GQA（3.32×）・GPU FP16 KV・FIFO プール＆MoE 4 射影並列化 | [43-subgroup-gqa-fp16-kv-and-barrier-overlap.md](learn/43-subgroup-gqa-fp16-kv-and-barrier-overlap.md) |
| PR #70 | 2026-12-22 | **481.54** (`f16` peak **487.18**) | **753.20** (peak **757.27**) | 64.00 (`f16`: **65.29** / Spec `77.74`) | 2 waits (1+1) | `VK_KHR_cooperative_matrix` 16×64×32 グループ化 MoE K-Quant（`Q4_K`/`Q5_K`/`Q6_K`/`IQ4_XS`・二重 `sB` 融合・レジスタ LUT）・Blackwell Transfer→Compute バリア修正 | [44-coopmat-grouped-moe-kquant-prefill.md](learn/44-coopmat-grouped-moe-kquant-prefill.md) |
| PR #71 | 2026-12-23 | 385.33 *(GPU 1 1522 MHz)* | 562.86 *(GPU 1 1522 MHz)* | 57.70 *(同条件 PR #70 `50.96` 比 +13.2%)* / **Spec `87.85`** (`11.38 ms/tok`) | 2 waits (1+1) | 融合 HC `Up+SigmoidMulMean`（81 バッファ/バリア撤廃）・`vec4` 128-bit & 2-col/warp `Q8_0`・2 段並列 GPU `argmaxRows`＋`forwardLastTokenGreedy`（`970 KB → 4 B`）・ゼロ確保 push-descriptor 記録 | [45-vulkan-decode-hc-fusion-and-q80-optimization.md](learn/45-vulkan-decode-hc-fusion-and-q80-optimization.md) |
| PR #72 | 2026-12-23 | 382.58 *(GPU 1 1522 MHz)* | 599.72 *(GPU 1 1522 MHz)* | 60.04 (avg `59.72`、`16.66 ms/tok`；同条件 PR #71 比 +4.7% avg) | 2 waits (1+1)・GPU 1 `submits=1` | MoE 直接 `Q8_1` 出力 `gate_up_q81_dp4a`（16 ワープ × 2 列）・5 ウェーブ並列 Decode MoE（160 バリア削減）・`AsyncStageHandoffBackend`・`IQ4_XS` レジスタ LUT | [46-vulkan-decode-moe-q81-and-async-stage-handoff.md](learn/46-vulkan-decode-moe-q81-and-async-stage-handoff.md) |
| PR #73 | 2026-12-23 | 424.81 *(GPU 1 1522 MHz・+11.0%)* | 520.67 *(GPU 1 1522 MHz)* | **66.80** (avg **`64.27`**、`14.97 ms/tok`；同条件 PR #72 比 **+11.3% peak / +7.6% avg**、PR #70 比 **+31.1% / -4.65 ms/tok**) | 2 waits (1+1)・GPU 1 `submits=1` | 4 ワープ並列×2 列先発行 `hc_up_sigmoid_mul_mean_q8_0_4warp`＋`scaledSilu` 融合（-81 ディスパッチ）・79 箇所 `hc_stream_inject_rmsnorm` 融合（-79 `rmsnorm`）・2 列 `linear_q8_0_vec1_2col_vec4`（`[260×8192]` -20〜28%）・256 スレッド Subgroup `rmsnorm` | [47-vulkan-decode-non-moe-fusion.md](learn/47-vulkan-decode-non-moe-fusion.md) |
| PR #74 | 2026-12-23 | 428.40 *(GPU 1 1522 MHz)* | 701.25 (avg `666.95`、`365.1 ms`；同条件 PR #73 比 +34.7% peak / +28.1% avg) | 62.10 (`768/16 f16` Split-K 有効: `49.04`) | 2 waits (1+1)・GPU 1 `submits=1` | CoopMat 32×64×32 グループ化 MoE K-Quant（`moe_group_tiles_32` + `*_coopmat32` 全 4 形式・重みレジスタ再利用）・2 段階 Split-K FlashDecoding（`validKeyCount >= 512`・FP32/FP16 KV・Wave32 ゲート） | [48-vulkan-coopmat32-and-splitk-flashdecoding.md](learn/48-vulkan-coopmat32-and-splitk-flashdecoding.md) |
| PR #75 | 2026-12-23 | **446.69** peak (avg `429.51`、`143.3 ms`) | **744.43** peak (avg **`722.94`**、`343.9 ms`；PR #74 比 +8.4% avg) | **63.02** peak (avg `62.62`、`15.87 ms/tok`；GPU 1 `7.41 ms`) | 2 waits (1+1)・GPU 1 `submits=1` | `Qwen4MemoryProfile`＋動的マルチ GPU 層ロードバランス（`20/20 → 22/18`・GPU 0 `10.90 GiB` / GPU 1 `10.81 GiB`・末尾 `lm_head`+`MTP` 考慮・異種/3 枚/iGPU 除外対応） | [49-multi-gpu-dynamic-layer-balancing.md](learn/49-multi-gpu-dynamic-layer-balancing.md) |
| PR #76 | 2026-12-23 | *(PR #75 同等)* | `256`: 702.58 / `768`: **905.01** (+58.6%) / `2048`: **1,173.16** (avg `1,168.77`, OOM 解消) | `1920/16 f16`: 53.37 / `2048/16`: 7.93 | チャンク毎 `kickPendingWork` パイプライン並列 | 長文チャンク Prefill（`chunkSize = 256`・中間チャンク `skipOutputHead`＋マルチ GPU パイプライン重複・O(1) ピーク VRAM・MTP チャンクウォームアップ） | [50-chunked-prefill-and-multi-gpu-pipeline.md](learn/50-chunked-prefill-and-multi-gpu-pipeline.md) |
| **PR #77** | 2026-12-23 | *(PR #75 同等)* | `2048`: 1,033.7 / **`4096`: 1,048.88** (avg **`1,042.03`**) | **`2048/16 f16`: 67.80** (avg `63.87`, **8.55×**) / **`4096/32 f16`: 50.73** (avg `47.82`) | **2 waits (1+1)・長文でも同期増ゼロ** | `DeviceSparseAttentionBackend`＋GPU 完結 Lightning Indexer（増分プーリング＋並列スコア＋4 パス IEEE-754 Radix Top-K＋Bitonic Sort）＋スパース Split-K FlashDecoding（FP32/FP16 KV） | [51-gpu-long-context-sparse-attention.md](learn/51-gpu-long-context-sparse-attention.md) |

### 2.2 Series A: RTX 4070 12 GB 単機ハイブリッド最適化（PR #25〜#30）

| PR | 日付 | Prefill (`pp64`) | Decode (`tg16`) | Decode (`tg64`) | 主な変更内容 | 学習ドキュメント |
| --- | --- | ---: | ---: | ---: | --- | --- |
| PR #25 | 2026-12-20 | 1.62 tok/s *(16 tok)* | 0.37 tok/s | — | 実モデル `Qwen4-35B-A3B` GGUF 完全 E2E 初動作（`IQ4_XS`・分割 GGUF） | [24-real-gguf-qwen4-e2e.md](learn/24-real-gguf-qwen4-e2e.md) |
| PR #26 | 2026-12-20 | 15.26 tok/s | 14.00–14.64 tok/s | 13.14 tok/s | 非 MoE 常駐化・256 MiB VRAM アリーナ（スラブ 2048→3639）・バッチ記録 | [25-vulkan-inference-optimization.md](learn/25-vulkan-inference-optimization.md) |
| PR #27 | 2026-12-20 | 21.23–21.67 tok/s | 20.14 tok/s | 19.34 tok/s | 4×4 タイル Subgroup シェーダー・GPU 常駐 KV/SSM・Prefill MoE GPU 完結 | [26-vulkan-subgroup-and-gpu-kv-optimization.md](learn/26-vulkan-subgroup-and-gpu-kv-optimization.md) |
| PR #28 | 2026-12-20 | 67.55 tok/s | 27.09 tok/s | 23.80 tok/s | バッチ転送一本化・GPU Top-K・Wave MoE・実モデル MTP 結合 | [27-batched-upload-gpu-topk-and-real-mtp.md](learn/27-batched-upload-gpu-topk-and-real-mtp.md) |
| PR #29 | 2026-12-20 | 121.25 tok/s | 33.06 tok/s | 29.95 tok/s | AVX2 `Q8_K` ハイブリッド MoE・`HOST_CACHED`・ペア展開 `Q8_0`・HC 融合 | [28-avx2-hybrid-moe-and-gpu-cpu-overlap.md](learn/28-avx2-hybrid-moe-and-gpu-cpu-overlap.md) |
| PR #30 | 2026-12-20 | **152.79 tok/s** | **37.11–38.50** (`45.0` peak) | 29.26 tok/s | ハードウェア `dp4a`・結合射影ゼロコピー・レジスタ列 GDN・MoE Wave 4 融合 | [29-dp4a-fused-projections-and-gpu-occupancy.md](learn/29-dp4a-fused-projections-and-gpu-occupancy.md) |

---

## 3. 最新ボトルネック内訳（PR #75 時点・`AMATSUBAME_GPU_TIMING=1`）

### Decode 1 トークン（PR #75 動的 `22/18` 分割・GPU 0 フルブースト `2872 MHz`：`5.65–5.71 ms` [`0..<22` 層, `10.90 GiB`] / GPU 1 クリーンステップ：`7.41–7.49 ms` [`22..<40` 層 + `lm_head`, `10.81 GiB`]；GPU 合計 `13.20 → 13.08 ms`・GPU 1 負担 `-0.57 ms`・GPU 1 空き VRAM `+1.01 GiB`）

- **GPU 0（`0..<20` 層、合計 `5.20–5.22 ms`）の主要内訳**:
  1. `linear_q8_0_vec4[12288×2048]`（15 回）: **`0.93 ms`**（GDDR7 理論帯域の 96%）
  2. MoE 量子化間接 GEMV（計 40 回、`quantize_q8_1` 0 回）: **`1.52 ms`**（`linear_q5_k_dp4a_id` `0.78 ms` + `linear_q4_k_moe_gate_up_q81_dp4a` `0.43 ms` + `linear_iq4_xs_moe_gate_up_q81_dp4a` `0.31 ms`）
  3. `hc_up_sigmoid_mul_mean_q8_0_4warp[8192×256]`（40 回、`scaledSilu` 融合）: **`0.73 ms`**（PR #72 `1.04 ms` から **-29.8%**）
  4. `linear_q8_0_vec1_2col_vec4[260×8192]`（40 回）: **`0.43–0.45 ms`**（PR #72 `0.55 ms` から **-20%**）
  5. `linear_q8_0_vec1_2col_vec4[512×2048]`（50 回）: **`0.33 ms`**
  6. `hc_stream_inject_rmsnorm`（38 回、38 回 `rmsnorm`＋バリア撤廃）: **`0.31 ms`**、残り `rmsnorm`（35 回）: **`< 0.08 ms`**、`elementwise_unary`（60→20 回）: **`0.09 ms`**、`gated_deltanet_step`（15 回）: `0.14 ms`
- **GPU 1（`20..<40` 層 + `lm_head`、クリーンステップ合計 `7.98–8.01 ms`、`submits=1 waits=1`）の主要内訳**:
  - `lm_head[248320×2048]`: `1.39 ms`、`linear_q8_0_vec4[12288×2048]`（15 回）: `1.04 ms`、`hc_up_sigmoid_mul_mean_q8_0_4warp[8192×256]`（41 回）: **`0.95 ms`**（PR #72 `1.40 ms` から **-32.1%**）、MoE 4 形式合計 `2.26 ms`、`linear_q8_0_vec1_2col_vec4[260×8192]`（40 回）: **`0.54 ms`**（PR #72 `0.75 ms` から **-28.0%**）、`hc_stream_inject_rmsnorm`（40 回）: `0.34–0.41 ms`、2 段並列 `argmaxRows`（`downloadKB = 0.004 KB`）

### Prefill `seq=256`（PR #74 定常・GPU 0 フルブースト `110.13 ms` / GPU 1 `1522 MHz` `191.88 ms`、クリーン壁時計 `365.1 ms` [`701.25 tok/s`]）

1. **MoE 32×64×32 CoopMat K-Quant（`q4_k`/`q5_k`/`q6_k`/`iq4_xs`）**:
   - **GPU 0 合計 `48.27 ms`**（`q5_k` down 20 層 `16.63 ms` + `iq4_xs` gate_up 8 層 `16.23 ms` + `q4_k` gate_up 12 層 `15.41 ms`；PR #70 時点の GPU 0 MoE 推定 `~95 ms` から約 **2.0× 短縮**）
   - **GPU 1 合計 `70.12 ms`**（`1522 MHz` 制約下：`q4_k` gate_up `24.11 ms` + `q5_k` gate_up `18.33 ms` + `q5_k` down `14.53 ms` + `q6_k` down `13.15 ms`）
2. 非 MoE `Q8_0`（CoopMat + 細長 `dp4a` + `quantize_q8_1`）: GPU 0 `21.93 ms` / GPU 1 `39.36 ms`
3. `rmsnorm` / `hc_stream_inject_rmsnorm`: GPU 0 `12.97 ms` / GPU 1 `25.37 ms`
4. `linear_f32`（router gate 等）: GPU 0 `8.07 ms` / GPU 1 `15.09 ms`
5. 長コンテキスト Decode `768/16 f16` Split-K FlashDecoding: GPU 0 5 層合計 `stage1 < 0.14 ms` + `stage2 = 0.15 ms`（`< 0.06 ms/層`）

---

## 4. 標準ベンチマーク計測手順と更新ルール

### 4.1 クリーン計測の必須条件

1. 必ず **Release ビルド**（`swift build -c release`）で計測する。
2. 計測前に診断用環境変数（**特に `AMATSUBAME_VULKAN_VALIDATION`、`AMATSUBAME_PROFILE`、`AMATSUBAME_GPU_TIMING`**）を必ず解除する。Validation Layer が有効だと CPU コマンド記録が 4 倍以上遅くなるため、クリーンベンチ値へ混入させないこと。
3. 同一条件で **2〜3 回連続計測** し、平均値・ピーク値・`generated_tokens` のビット一致を確認する。

```powershell
# Windows (2x RTX 5060 Ti) 標準計測コマンド例
Remove-Item Env:AMATSUBAME_VULKAN_VALIDATION, Env:AMATSUBAME_PROFILE, Env:AMATSUBAME_GPU_TIMING -ErrorAction SilentlyContinue
$exe = ".\.build\out\Products\Release-windows-x86_64\amatsubame.exe"
$model = "<path-to-Qwen4-35B-A3B-UD-Q4_K_M-dir>"

# 通常 64/64 (f32 / f16 KV)
& $exe bench $model --backend vulkan --gpus all --prompt-tokens 64 --decode-tokens 64
& $exe bench $model --backend vulkan --gpus all --prompt-tokens 64 --decode-tokens 64 --kv-precision f16

# 長文 Prefill 256/8
& $exe bench $model --backend vulkan --gpus all --prompt-tokens 256 --decode-tokens 8

# MTP 投機的デコード (draft=3)
& $exe bench $model --backend vulkan --gpus all --prompt-tokens 64 --decode-tokens 64 --speculative --draft-tokens 3
```

### 4.2 PR 作成時の更新チェックリスト

パフォーマンスに影響する PR（シェーダー最適化・ディスパッチ経路変更・メモリ/同期改善・キャッシュ圧縮など）では、同一 PR 内で以下を更新します。

- [ ] **セクション 1（最新サマリー）**: 最新 `main` 行の数値と `llama.cpp` 比較を最新値へ更新する。
- [ ] **セクション 2（PR 別改善履歴）**: 該当シリーズ表へ 1 行追記し、PR 番号・日付・実測値・主な変更内容・`docs/learn/` リンクを残す。
- [ ] **セクション 3（最新ボトルネック内訳）**: `AMATSUBAME_GPU_TIMING=1` の主要内訳が大きく変化した場合は更新する。
- [ ] **計測環境が異なる場合**（別 GPU・別モデル・別量子化など）: 既存表の数値を上書きせず、環境ごとのセクションを追加して条件差を明記する。
