# 25. Vulkan 推論パイプラインの抜本高速化（Decode 約 40 倍・Prefill 約 9 倍）

## 目的

PR #25 で 33 GB の実モデル `Qwen4-35B-A3B-UD-Q4_K_M` を RTX 4070（12 GB VRAM）上で正確に End-to-End 推論できるようになりましたが、初期実装の速度は **Prefill `1.62 tok/s`・Decode `0.37 tok/s`（`2,699 ms/tok`）** に留まっていました。

本ドキュメントでは、ボトルネックを 5 つの層へ分解して対策し、**出力トークンのビット一致を保ったまま Decode 約 40 倍（`14.0〜14.6 tok/s`）・Prefill 約 9 倍（`15.26 tok/s`）** へ引き上げた設計と実測結果を解説します。

---

## 1. なぜ初期実装は 2,699 ms/tok もかかったのか

RTX 4070（メモリ帯域 504 GB/s）で 3B アクティブパラメータ（Q4 相当 約 1.65 GB）を読む理論下限は数ミリ秒ですが、初期実装では以下の 5 つのオーバーヘッドが支配的でした。

1. **一時バッファ・ステージングバッファの都度確保／解放**
   - 毎トークン約 1,500 回以上の `vkCreateBuffer` / `vkAllocateMemory` / `vkMapMemory` / `vkFreeMemory`（OS カーネル ioctl）が走っていた。
2. **1 ディスパッチごとの同期 Submit & Wait**
   - 毎トークン約 2,500 回、`vkAllocateCommandBuffers` → `vkQueueSubmit` → `vkWaitForFences` → `vkFreeCommandBuffers` を直列実行していた。
3. **量子化シェーダーのスレッド稼働率 3〜12%**
   - `linear_iq4_xs` / `linear_q4_k` / `linear_q5_k` / `linear_q6_k` がスーパーブロック（256 要素）単位で 64 スレッドへ割り当てていたため、`inFeatures = 2048`（8 ブロック）では 56/64 スレッド、`down_proj` の `inFeatures = 512`（2 ブロック）では **62/64 スレッドが遊休** していた。
4. **層内での不要な GPU↔CPU 往復と 120 MB/tok の状態コピー**
   - `HyperConnection` のスカラー乗算（`/ 4`, `* 2`）で 240 回/tok のダウンロード＆アップロード。
   - `GatedDeltaNet` 30 層の再帰状態 $S$（2 MB/層 × 30 = 60 MB）を毎トークン GPU へアップロードし直してダウンロード（計 **120 MB/tok** の PCIe 往復）＋ Conv1D を CPU で実行。
   - `Qwen4SparseMoE` で毎エキスパート出力を CPU へダウンロード加算（320 回/tok のフラッシュ）。
   - Prefill 時の `lm_head`（`[seqLen, 248320]`）を全プロンプト位置に対して計算していた。
5. **スラブ個別確保による VRAM 制限（2,048 スラブ上限）と 1.8 MB ヒープコピー**
   - スラブ 1 枚につき 1 回の `vkAllocateMemory` を行っていたため、`maxMemoryAllocationCount = 4096` の制約で 2,048 スラブ（約 3.7 GB）しか確保できなかった。

---

## 2. 実施した 5 つの最適化

### (1) Vulkan バッファプール・永続マップステージング・コマンドバッチ化 + RAW/WAW/WAR 自動バリア削減

- **電源 2 バケットの一時バッファプール**（`VulkanDevice`）: 解放された `.storage` バッファをサイズ別に再利用し、定常推論中の `vkAllocateMemory` / `vkFreeMemory` をゼロ化。未フラッシュバッチが参照中のバッファは `pendingBatchReleases` へ退避し、フェンス完了後に安全にプールへ返却（Khronos Validation Layer 完全準拠）。
- **永続マップ済みステージングリング**: 16 MiB のアップロード用リングと 8 MiB+ のダウンロード用バッファを常時 `vkMapMemory` したまま再利用。
- **コマンドバッファバッチ記録 + 512 セットの `VkDescriptorSet` リング**: `batchEpoch` でエポック管理し、ダウンロード要求または 512 コマンド到達まで `vkQueueSubmit` を遅延バッチ化。
- **RAW / WAW / WAR ハザード追跡**: `dirtyReadBuffers` / `dirtyWriteBuffers` を追跡し、互いに独立なバッファへ書き込むディスパッチ間（`in_proj_qkv/z/a/b`, `router/shared`, MoE の 8 エキスパート群）では不要な `vkCmdPipelineBarrier`（SM 全停止）を省略。

### (2) 全量子化シェーダーの 64/64 スレッド並列化 + 32-bit パックロード

- `IQ4_XS`, `Q4_K`, `Q5_K`, `Q6_K` の 256 要素スーパーブロックを **32 レーン**（`Q8_0` は 4 レーン/ブロック）へ分割し、`inFeatures = 512` の `down_proj` でも **64/64 全スレッド稼働（最大 32 倍の並列度）** を実現。
- `readU32LE` により 4 バイトアラインされた重みヘッダ（`d`, `dmin` / `scales_h`）と 4 バイト（8 要素分）の量子化ニブルを 1 回の 32-bit ロードで一括取得し、メモリ命令数を約 1/3 へ削減。

### (3) GPU 常駐化・ホスト往復ゼロ化（HC / GatedDeltaNet / MoE / `lm_head`）

- `elementwise_unary.comp` に `scale`、`elementwise_binary.comp` に `addScaled`（`a + b * alpha`）を追加し、`HyperConnection` のホスト往復（240 回/tok）をゼロ化。
- 新規シェーダー `Shaders/glsl/causal_conv1d_silu.comp` と `DeltaNetDeviceStateBox`（`Qwen4Cache` 内）を導入し、`conv1dWeight`, `aLog`, `dtBias`, `convHistory`, `recurrentState`（計 63 MB）を VRAM 常駐化 → **120 MB/tok の PCIe 往復をゼロ化**。
- `Qwen4Model.forwardLastTokenLogits` に `lastTokenOnly: true` を導入し、Prefill 時の `lm_head` を最終 1 トークン（`[1, 248320]`）のみ計算。

### (4) MoE ウェーブ並列 Decode + Prefill エキスパートグループ化

- **Decode（`seqLen == 1`）**: Router と Shared Expert を同一バッチで先行実行してフラッシュを **1 層 1 回** へ集約。Top-8 エキスパートは全スラブを一括ピン留めし、**Wave 1（全 8 gate+up 並列）→ Wave 2（全 8 SwiGLU 並列）→ Wave 3（全 8 down 並列）→ Wave 4（GPU `addScaled` 合算）** で実行し、RTX 4070 の全 46 SM を同時稼働。
- **Prefill（`seqLen > 1`）**: 同一エキスパートを選んだ複数トークンをグループ化し、1 回のスラブ取得＋バッチ GEMM でまとめて処理。

### (5) VRAM スラブアリーナ化＆ゼロコピー分割 DMA アップロード

- `OffloadManager` が複数スラブを最大 256 MiB 単位のアリーナバッファへまとめてサブ割り当て（256 バイトアライン）する設計へ刷新。
- RTX 4070 上で確保できる MoE スラブ数が **2,048 → 3,639 スラブ（+77.7%）** へ拡大し、16/16 ベンチマークでの退避（eviction）が `98 → 0` へ減少。
- `withExpertSegmented` により `gate` / `up` / `down` の 3 セグメントを mmap から中間ヒープコピーなしで直接ステージングリングへ転送。

---

## 3. RTX 4070 実機ベンチマーク比較（`Qwen4-35B-A3B-UD-Q4_K_M`, 33 GB）

| 条件・指標 | 最適化前 (PR #25) | 最適化後 (PR #26) | 高速化倍率 |
| --- | --- | --- | --- |
| **16 prompt / 16 decode (`warmup=0`)** | | | |
| モデルロード時間 | `1,768.87 ms` | **`1,328.43 ms`** | **1.33×** |
| TTFT（Prefill 16 tok） | `9,891.34 ms` (`1.62 tok/s`) | **`1,709.88〜1,863.58 ms` (`8.59〜9.36 tok/s`)** | **5.3〜5.8×** |
| Decode（16 tok） | `40,486.89 ms` (`0.37 tok/s`) | **`1,024.68〜1,071.49 ms` (`14.00〜14.64 tok/s`)** | **37.8〜39.6×** |
| MoE VRAM スラブ数 / Eviction | `2,048` / `98` | **`3,639` / `0`** | **+77.7% / 退避ゼロ** |
| **64 prompt / 64 decode (`warmup=1`)** | | | |
| TTFT（Prefill 64 tok） | — | **`4,194.01 ms` (`15.26 tok/s`)** | **基準比 9.4×** |
| Decode（64 tok） | — | **`4,793.62 ms` (`13.14 tok/s`, `76.09 ms/tok`)** | **基準比 35.5×** |

---

## 4. さらなる高速化に向けた次の打ち手（25〜40+ tok/s ターゲット）

1. **GPU 側 Top-K ルーター＋間接ディスパッチ**: 40 層分の `routerProbs` ダウンロード（40 回/tok のフラッシュ）を解消し、1 トークン全体を単一の `vkQueueSubmit` で完結させる。
2. **GPU 常駐ページ化 KV キャッシュ**: 10 層の `full_attention` における KV 履歴のホスト往復を解消する。
3. **Subgroup リダクション（`subgroupAdd`）＋複数出力列タイル化 GEMV/GEMM**: 1 ワークグループで 2〜4 出力列を同時計算して入力ベクトル `xData` をレジスタ再利用し、共有メモリバリアを削減する。
4. **専用 Transfer Queue による先読みダブルバッファ DMA**: 層 $L$ の演算と並行して層 $L+1$ のコールドエキスパートを非同期プリフェッチする。
