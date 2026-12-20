# 27. バッチ転送一本化・GPU Top-K ルーター・実モデル MTP 投機デコードと llama.cpp 比較

PR #27（第 2 弾高速化）で Decode 20 tok/s・Prefill 21 tok/s へ到達した後、さらなるプロファイル解析と最新 `llama.cpp b13368`（CUDA 12.8）との実機比較を通じて、第 3 弾の高速化および実モデル `blk.40.*` MTP 結合を実装しました。

---

## 1. 隠れた最大ボトルネックの発見：40,000 回の同期 GPU フラッシュ

PR #26 で `VulkanDevice` に永続マップ済みバッチステージングリングを導入していたにもかかわらず、`VulkanBackend.upload` が 4 MiB 以下の `DEVICE_LOCAL` 転送を `VulkanStagingRing.uploadSync` へ迂回していました。

`uploadSync` は 1 回の呼び出しごとに以下を実行します：

1. `device.flushPendingCommands()`（記録中 Compute バッチの強制フラッシュ + `vkWaitForFences`）
2. Transfer Queue へ単一 `vkCmdCopyBuffer` を投入
3. `wait(ticket)`（転送完了まで 2 回目の `vkWaitForFences`）

そのため、64 トークン Prefill では以下が合計 **40,000 回超の同期フェンス待ち** を引き起こしていました：

- ミスした MoE エキスパートの 3 セグメント（`gate` / `up` / `down`）× 5,000+ 回 = 15,000+ 回
- `gatherRows` / `scatterAddWeightedRows` の小さなインデックス・重み配列転送 = 25,000+ 回
- `applyPartialRoPE` の位置配列（4〜256 バイト）転送 = 20 回/トークン

### 対策

- `VulkanBackend.upload` を `VulkanDevice.upload` の 32 MiB 永続マップ済みバッチステージングへ一本化し、すべての小〜中転送を Compute コマンドバッファ内に無待ち記録（`vkCmdCopyBuffer` + 自動 RAW/WAW バリア）するように刷新しました。
- `VulkanStagingRing`（`enqueueAsyncUpload` / `waitTransfer`）は専用 Transfer Queue を使う明示的非同期 API として維持しました。
- **効果**:
  - Full Attention 10 層（Decode）: `4.4 ms` → **`0.4 ms`**（Prefill 64 tok: `40.6 ms` → **`0.6 ms`**）
  - Prefill（64 tok）: `21.67 tok/s` (`2,953 ms`) → **`67.55 tok/s` (`947 ms`, 3.1× 高速化)**
  - Decode（64 tok）: `19.34 tok/s` → **`23.80 tok/s` (`42.0 ms/tok`)**

---

## 2. GPU Top-K ルーター・Shared Gate GPU 常駐・Wave 並列 Prefill/Verify MoE

1. **GPU 完結 Top-K ルーター（`Shaders/glsl/moe_topk.comp`）**
   - 従来の「GPU `softmax` → 256 要素ダウンロード → Swift `Array.sorted`」を 1 パスの Compute Shader（256 スレッド並列リダクション＋決定的タイブレーク＋重み正規化）へ統合。
   - ダウンロード量を `1,024 B/tok` → **`64 B/tok`**（選択済み Top-8 インデックス + 重みのパック形式）へ 1/16 圧縮。
2. **Shared Gate の GPU 常駐化（`scaleRows` GPU テンソル版）**
   - `sGateSig` をホストへダウンロードせず直接 `gather_scatter_rows.comp`（`op=2`）へバインドし、層あたり 2 回あった GPU フラッシュを **1 回へ半減**（1 トークンあたり 40 フラッシュ削減）。
3. **Prefill / MTP Verify MoE の Hit-First 順実行＋8-Expert Wave 並列化**
   - `isResidentInVRAM` ヒットを先に処理して同一層内での自己追い出し（Self-Eviction）を防止。
   - 8 エキスパート単位でピン留めし、Wave 1（`gate`/`up`）→ Wave 2（`siluMul`）→ Wave 3（`down`）→ Wave 4（`scatterAdd`）を並列実行。
   - 単一トークン担当エキスパート（`batchCount == 1`）は `gatherRows` / `scatterAdd` を省き、`byteOffset` ゼロコピービュー＋`elementwiseAddScaled` で直接処理。

---

## 3. 実モデル Qwen4 MTP（`blk.40.*`）結合と GPU 常駐ロールバック

`unsloth/Qwen4-35B-A3B-GGUF`（`block_count = 41`, `nextn_predict_layers = 1`）に実在する 30 個の `blk.40.*` テンソルを検証し、実モデルでの MTP 投機的デコードを実現しました（なお `llama.cpp b13368` 現時点では `blk.40.*` は未対応として無視されます）。

### 実テンソル検証で判明した 3 つの重要仕様

1. **融合射影 `blk.40.nextn.eh_proj.weight` (`[2048, 4096]`, Q5_K)**:
   - Safetensors 版の分離 `fc_embedding` + `fc_hidden` ではなく、`[norm_e; norm_h_s]` を連結して 1 回の GEMM で計算する融合形式：
     $$\text{eh\_proj} \cdot \begin{bmatrix} \mathrm{RMSNorm}(e_{t+1}) \\ \mathrm{RMSNorm}(h_t^{(s)}) \end{bmatrix} = E \cdot \hat{e}_{t+1} + H \cdot \hat{h}_t^{(s)}$$
   - 専用シェーダー `Shaders/glsl/mtp_concat_eh.comp` で 4 ストリームを一括連結し、単一 `linear` で処理します。
2. **GGUF 畳み込み済み RMSNorm 重み（`normWeightOffset = 0.0`）**:
   - 実テンソル統計を確認した結果、`blk.40.nextn.enorm.weight` の平均は `0.1483`、`hnorm.weight` の平均は `0.6643` であり、`+1.0` がすでに畳み込み済みでした。
   - `weightOffset` を `1.0` にしていた初期実装では `enorm` が 7.7 倍過大になり 2 ステップ目以降の受理率が 0% でしたが、`usesGGUFFoldedWeights ? 0.0 : 1.0` へ修正したことで **自然文 K=3 の受理率が 32.9% → 80.5%（`3.20 tok/step`）** へ劇的に改善しました。
3. **GPU 常駐 GDN スナップショット＆ロールバック + ExpertKey 衝突回避**:
   - `DeltaNetDeviceStateBox` に GPU→GPU コピーによるスナップショットリングを追加し、検証バッチ中の 30 層 GDN 状態保存・棄却復元を **PCIe 転送ゼロ（約 0.12 ms）** で完結させました。
   - `Qwen4MTPLayer` の `Qwen4SparseMoE` 層番号を `config.numHiddenLayers + layerIndex`（40）へオフセットし、`ExpertLRUCache` で本体 Layer 0 と衝突しないように分離しました。

---

## 4. RTX 4070（12 GB VRAM）実測と `llama.cpp b13368`（CUDA 12.8）比較

対象モデル: `Qwen4-35B-A3B-UD-Q4_K_M`（32.76 GiB）、KV キャッシュ Q8、RTX 4070（12 GB VRAM）＋ Ryzen 7 5700X（8C/16T）＋ 60 GiB RAM。

| エンジン / 設定 | ロード時間 | Prefill (`pp16` / `pp64`) | Decode (`tg16` / `tg64`) | 初期比倍率（Decode） | 備考 |
| --- | --- | --- | --- | --- | --- |
| `amatsubame` PR #25（初期） | — | `1.62 tok/s` / — | `0.37 tok/s` / — | `1.0×` | ベースライン |
| `amatsubame` PR #26（第 1 弾） | ~1.0 s | `9.36` / `15.26 tok/s` | `14.64` / `13.14 tok/s` | `39.6×` | バッチ化・スラブアリーナ |
| `amatsubame` PR #27（第 2 弾） | ~1.0 s | `9.93` / `21.67 tok/s` | `20.14` / `19.34 tok/s` | `54.4×` | 4×4 Subgroup・GPU KV |
| **`amatsubame` PR #28（第 3 弾・通常）** | **`1.00 s`** | **`20.03` / `67.55 tok/s`** | **`27.09` / `23.80 tok/s`** | **`73.2×`** | バッチ転送一本化・GPU Top-K・Wave MoE |
| `amatsubame` PR #28（MTP K=3） | `1.01 s` | — / `63.29 tok/s` | — / `18.53 tok/s`（受理率 60〜80.5%） | `50.1×` | Greedy 完全一致・12 GB PCIe DMA 律速 |
| `llama.cpp b13368`（CUDA 12.8, `-fitt 1024`） | `2.33 s` | `134.87` / `150.40 tok/s` | `40.80` / `41.09 tok/s` | — | CUDA Graphs + CPU AVX2/FMA 並列 MoE（MTP 未使用） |

### アーキテクチャ上の示唆（なぜ 12 GB VRAM で差が出るか）

- **非 MoE 全 40 層（PLE + HC + GDN + Attn + LM Head）はすでに超高速**: `amatsubame` の非 MoE 計算は 1 トークンで約 **11 ms**、4 トークン一括（MTP 検証）でもわずか **12 ms** です。
- **残る差の正体は「12 GB VRAM に収まらない MoE ミスの処理方式」**:
  - `amatsubame` の動的 LRU DMA 方式では、Decode 時にミスしたエキスパートを PCIe 経由で VRAM へコピーするため、MTP K=3 では 4 トークン分の異なるエキスパートが約 2.5〜3 倍の PCIe DMA を発生させ、受理率 80.5%（`3.20 tok/step`）の利得を DMA が相殺します（24 GB+ VRAM GPU で全 MoE が常駐すればそのまま 2.5〜3 倍速くなります）。
  - `llama.cpp b13368` は `--fit on` で収まる層を GPU に固定し、収まらない MoE エキスパートを **8 スレッド AVX2+FMA の CPU 側で直接計算**（DDR メモリ帯域 ~45 GB/s > PCIe ステージング経由コピー ~8 GB/s）することで PCIe 転送とスラブ追い出しをゼロにしています。
- **次の一手（40〜60+ tok/s 突破の設計）**:
  - `CPUBackend` に Swift 6 並列タスク（8 スレッド）＋ `SIMD8`（AVX2/NEON）量子化 GEMV を実装し、Decode 時の MoE ミスを PCIe DMA せず CPU で直接計算（静的ホットスラブ VRAM 常駐＋CPU SIMD ミス処理）しつつ、Prefill 時は GPU バッチ実行へ切り替えるハイブリッド戦略により、12 GB VRAM 環境でも `llama.cpp` 並み〜MTP 併用でそれ以上の速度が狙えます。
