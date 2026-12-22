# 38. Vulkan ディスパッチ削減・カーネル融合・レジスタ最適化と CPU/GPU 重複実行

## 目的と背景

2× RTX 5060 Ti 構成でホスト同期をトークンあたり 2 回（GPU 0 / GPU 1 各 1 回）まで削減した後も、`AMATSUBAME_PROFILE=1` と `AMATSUBAME_GPU_TIMING=1` による実機計測から次の 4 つのボトルネックが残っていることが判明しました。

1. **GatedDeltaNet 再帰カーネルのローカルメモリスピル**: `float sCol[128]` が実行時ループ境界 `pc.headKDim` で参照されるためレジスタ割り当てされず VRAM（ローカルメモリ）へスピルし、32 Workgroup しか起動しないため RTX 5060 Ti（36 SM）を飽和できていなかった（Prefill 64 tok で約 60 ms、Decode で約 1.6 ms/GPU）。
2. **CPU コマンド記録の直列実行と `vkUpdateDescriptorSets` オーバーヘッド**: 1 トークンあたり約 1,000 回の `vkUpdateDescriptorSets` とコマンド記録（約 4.5 ms/tok）が完了するまで GPU が待機していた。
3. **極小カーネルと不要なバリア・ステージング転送**:
   - `HyperConnection` の `scaledSigmoidScale`（4 要素 × 80 回/tok）
   - `SharedExpert` の `sigmoid`（1 要素 × 40 回/tok）
   - `GatedDeltaNet` の `rmsnorm` + `siluMul` 分離実行（30 層）
   - `Partial RoPE` の毎層 `positions` バッファ確保・アップロード（20 回/tok）
4. **`Q8_0` ペア展開の冗長グローバルロード**: 8 レーンペア内で `wU32[pairWord]`・`u1` を各スレッドが重複ロードしていた（5 ロード/ペア）。

## 主な設計と実装

### 1. `gated_deltanet_step.comp` の 4-Warp × 32-Col 明示レジスタ化

1 ヘッド（$S \in \mathbb{R}^{128 \times 128}$）を `dv` 方向 32 列ずつの 4 Workgroup（計 $32 \times 4 = 128$ Workgroup）へ分割し、各 Workgroup 内を **4 ワープ（`kGroup = 0..3`、各 32 次元）× 32 コアレス `dv` レーン** として構成しました。

- `pc.headKDim == 128u` 高速経路では各スレッドの担当 32 要素を配列ではなく 8 個の明示 `vec4` 変数（`s0..s7`）へ保持することで、スピルゼロ（32 レジスタ）と 128 バイトコアレスメモリアクセスを同時に実現します。
- 4 ワープ間の部分内積（$k^\top S$ と $q^\top S$）は 512 バイトの共有メモリ `sWarp[4][32]`（バンクコンフリクトなし）で 1 バリア合算します。
- 実機では Prefill の GatedDeltaNet 所要時間が **約 60 ms → 1 ms 未満**、Decode が **約 1.6 ms/GPU → 0.15 ms/GPU** へ短縮されました。

### 2. `VK_KHR_push_descriptor` とステージ前半 `kickPendingWork()`

- `VulkanDevice` で `VK_KHR_push_descriptor` を検出・有効化し、`VulkanComputePipeline` が対応デバイス上で `vkCmdPushDescriptorSetKHR` を使用するようにしました（非対応環境では従来の 2 スロットディスクリプタリングへ自動フォールバック）。
- `Qwen4Model.forwardDetailed` の Decode 経路で、6 層以上を担当する GPU ステージの前半（層 4 付近）に非同期 `kickPendingWork()` を 1 回発行します。スロット 0 を GPU が実行している裏で残り約 75% の層の CPU コマンド記録をスロット 1 へ完了させるため、アイドルバブルなしに CPU 記録レイテンシを隠蔽できます。
- 併せて 40 層単一 GPU 構成での途中強制フラッシュを防ぐため `maxBatchCommands = 2048`・`descriptorRingPerSlot = 1024` へ引き上げました。

### 3. カーネル融合と PushConstant 連番 RoPE

- `hc_stream_inject.comp`: `preScale` / `postScale` を PushConstant に追加し、$2\sigma(\text{raw}/H_c)$ の活性化を注入パスへ融合（80 ディスパッチ・80 バリア/tok 削減）。
- `gather_scatter_rows.comp`: `op = 3`（`sigmoidScaleRows`）を追加し、Shared Expert のスカラーゲート `sigmoid` を乗算へ融合（40 ディスパッチ・40 バリア/tok 削減）。
- `gdn_rmsnorm_silu_mul.comp`: $\operatorname{RMSNorm}(\text{core}) \cdot \operatorname{SiLU}(z)$ を 1 パス融合（30 ディスパッチ・30 バリア・30 一時バッファ/tok 削減）。
- `partial_rope.comp`: 連番位置 `[posBase ..< posBase + seqLen]` を PushConstant で直接渡し、Decode / 通常 Prefill の位置バッファ確保とステージング転送をゼロ化（20 転送/tok 削減）。

### 4. `linear_q8_0` の `subgroupShuffle` ロード削減とウォームアップ修正

- `linear_q8_0.comp` / `linear_q8_0_vec1.comp` で `GL_KHR_shader_subgroup_shuffle` を使い、8 レーンペア内の `d0` と隣接ワード `u1` をレジスタ間シャッフルで共有してグローバルロード命令を 5 回 → 3 回へ削減しました。
- `ModelBenchmark.run` のウォームアップに Decode 1 ステップを追加し、Decode 専用パイプラインの初回コンパイル時間（約 35 ms）が本計測へ混入しないようにしました。

## 実機ベンチマーク結果（2× RTX 5060 Ti / `Qwen4-35B-A3B` `UD-Q4_K_M`）

`--prompt-tokens 64 --decode-tokens 64`（プロファイル・Validation 無効、クリーン 3 回平均）での段階別推移です。

| 段階 | Prefill 64 tok | Decode 64 tok 平均 | Decode 定常（1 tok） | 主な改善点 |
| --- | --- | --- | --- | --- |
| PR #58 ベースライン | 164.0 tok/s (390 ms) | 44.30 tok/s (22.57 ms) | ~20.6 ms/tok | GPU 間接 MoE（7 同期/tok） |
| + GPU `expandStreams` / PLE | 166.3 tok/s (385 ms) | 46.15 tok/s (21.67 ms) | ~19.6 ms/tok | 7→2 同期/tok（GPU 0 / 1 各 1 回） |
| + `dp4a` + 融合 MoE Gate/Up/SiLU | 179.7 tok/s (356 ms) | 46.09 tok/s (21.70 ms) | ~20.3 ms/tok | 5 形式 `dp4a`・Gate/Up/SiLU 融合・`rows >= 4` 最適化 |
| **+ 本 PR（GDN・融合・PushDesc・kick）** | **220.44 tok/s (290.34 ms)** | **59.19 tok/s (16.90 ms)** | **15.7–15.8 ms/tok (63.5 tok/s)** | **Prefill +34.4%、Decode +33.6%（定常 +43%）** |

