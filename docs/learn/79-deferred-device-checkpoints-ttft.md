# 79. GPU 常駐遅延チェックポイント化による実用チャット TTFT 短縮と投機 Prefill 非同期ステージ転送（Phase 16-1）

本稿では、Phase 16-1 で実装した **① GPU 常駐再利用プールへの遅延チェックポイント退避（`captureDeferredCheckpoint`）による TTFT 区間内 PCIe 転送・フェンス待機のゼロ化**、**② ストリーム完了後のリーフ状態＋全遅延チェックポイント単一 `downloadBatch` 統合回収**、および **③ 投機的デコード Prefill 中間チャンクの `AsyncStageHandoffBackend` 解放・Vision マルチターン MTP ライブ KV 引き継ぎ** の設計とパフォーマンス上の意味を解説します。

---

## 1. 背景：`bench` の `pp64` と実用チャット（`serve` / Studio）の TTFT 乖離

Phase 15 完了時点で、`amatsubame bench` における 2× RTX 5060 Ti の短文 Prefill `pp64` は **`102.7 ms`（`623.2 tok/s`）** まで短縮されていました。ところが Studio（`amatsubame serve`）で実チャットを計測すると、第 1 トークンが SSE で返るまでの体感 TTFT に以下のオーバーヘッドが残っていました。

- **初回短文ターン（36 tok、投機 ON）**: `672.0 ms`
- **マルチターン Turn 2（`live_exact` ヒット、新規差分わずか 24〜29 tok）**: 非投機 `109〜125 ms`、投機 ON `204〜390 ms`

### 1.1 TTFT 区間内に潜んでいた同期 `captureHostSnapshot()`

`Qwen4` は 10 層の Full Attention（KV キャッシュ）と **30 層の GatedDeltaNet 線形アテンション（SSM 再帰状態）＋ Layer 1 Engram/PLE** から成るハイブリッドアーキテクチャです。

- **KV キャッシュ（10 層）**: 追記専用（因果的）であるため、位置 $N + T$ から任意の過去境界 $C \le N$ への巻き戻しは $O(1)$ の長さ切り詰め（`truncate(to: C)`）、またフルスナップショット構築は $O(1)$ バイトスライス（`sliced(to: C)`）で完結します。
- **GatedDeltaNet 再帰状態 $S_t \in \mathbb{R}^{32 \times 128 \times 128}$ と Conv1D 履歴（30 層）＋ PLE Conv1D 履歴（1 層）**: トークンを進めるたびにインプレース更新される **不可逆状態** であり、1 スナップショットあたり **約 `65.9 MiB`**（30 層 × `(2 MiB + 96 KiB)` + PLE）を占めます。

従来の `forwardPrefillSuffix` および `Qwen4SpeculativeSession.beginRequest` は、Prompt Cache の境界位置（`systemBoundary` や `preGenerationBoundary`）を通過するたびに、**第 1 トークンを SSE で返す前（TTFT 区間内）** に `cache.captureHostSnapshot()` を同期呼び出ししていました。これにより、以下が TTFT に直列加算されていました。

1. オープン中の Vulkan コマンドバッファの強制フラッシュ・`vkQueueSubmit`・両 GPU の `vkWaitForFences` ブロッキング待機（Turn 1 で最大 2 境界 = 4 回のフェンス待機、Turn 2 でも 1 境界 = 2 回のフェンス待機）。
2. 境界ごとに **`65.9 MiB`（Turn 1 で計 `131.8 MiB`）の VRAM → ホストステージング → Swift `[Float]` ヒープ確保コピー**。
3. 長文生成中（`decodeCheckpointStride = 512`）にも同様の同期 `captureHostSnapshot()` が走り、512 トークンごとにストリーミングの一瞬の息継ぎが発生。

### 1.2 投機 Prefill 中間チャンクの同期ステージ転送と Vision マルチターン MTP リセット

さらに投機的デコード有効時（`Qwen4SpeculativeSession.beginRequest`）には次の 2 点が重なっていました。

1. `preGenerationBoundary` で分割された前半チャンク（`skipOutputHead == true && captureFinalHyperHidden == true && keepHiddenOnDevice == true`）が `Qwen4Model.forwardDetailedInternal` の `AsyncStageHandoffBackend` 対象から除外されており、GPU 0 → GPU 1 境界で同期 `downloadFloat32` + `uploadFloat32` が走っていた。
2. Vision 画像を含む Turn 1（`reusedTokens == 0`）で `isFullContextSynced = false` となっていたため、画像を含まない Turn 2 のテキスト追質問でも MTP ドラフターの KV キャッシュが毎回破棄されていた。

---

## 2. 解決策：VRAM 再利用プールへの遅延退避とストリーム完了後の一括統合回収

### 2.1 `DeltaNetDeviceStateBox` / `PLEDeviceStateBox` の再利用遅延スロットプール

TTFT 区間中に本当に必要なのは「境界位置 $C$ における不可逆状態が後続トークンで上書きされる前に保存すること」だけであり、**その瞬間にホスト RAM へ PCIe ダウンロードする必要は一切ありません**。

そこで `DeltaNetDeviceStateBox` と `PLEDeviceStateBox` に、層あたり最大 3 スロットの再利用 VRAM バッファプール（`deferredPool`）と退避マップ（`activeDeferred`）を導入しました。

$$
T_{\text{VRAM}\to\text{VRAM}} \approx \frac{35.1\text{ MiB}}{448\text{ GB/s}} \approx 0.078\text{ ms} \quad (\text{PCIe 転送 } 0\text{ B},\ \text{フェンス待機 } 0\text{ 回})
$$

1. **TTFT / Decode 中（`captureDeferredCheckpoint`）**:
   - 各 GPU の現在オープンしているコマンドバッファ内に `copyTensorSlice`（`vkCmdCopyBuffer`）を記録するのみで完了します。
   - **注意すべき不変条件**: `PLEState` は GPU 上の `convHistory` だけでなく、ホスト上で毎ステップ更新される N-gram リングバッファ `previousTokens: [Int]`（3-gram で 2 要素）を持ちます。そのため `PendingDeferredCheckpoint` 生成時点でホスト側の `pleStates`（`previousTokens` 値コピー）を束縛しておき、回収時には `.convHistory` のみを GPU 退避スロットから上書きすることで **100% ビット一致** を保証します。
   - 1 ターン内で 3 スロットを超える超長文（例: 2,500+ トークンのコールド Prefill で複数の 512 ストライド境界を通過する場合）では、4 スロット目確保前に既存 3 スロットを自動フラッシュしてプールへ戻すため、追加 VRAM 占有量は常に上限 3 スロット以内に抑えられます。
2. **全 SSE トークン送出完了後（`captureFullSnapshotAndDeferredCheckpoints`）**:
   - `InferenceEngine` は全トークンおよび `parser.flush()` / `toolParser.flush()` をクライアントへ送出し終えた後に `promptCache.commit(...)` を呼び出します（`decodeTPS` も純粋な Decode 区間で計測）。
   - `PromptPrefixCache.commit` 内では、**末尾リーフの現在状態（GDN / PLE）と未回収の全遅延チェックポイントスロットを GPU あたり単一の `backend.downloadBatch` へ統合** して 1 回だけ回収し、使い終わった VRAM スロットを即座に `deferredPool` へ返却します（次ターン以降は `vkAllocateMemory` ゼロで再利用）。
   - 推論途中で例外が発生して `commit()` に到達しなかった場合も、`InferenceEngine` の `defer { cache?.discardDeferredCheckpoints() }`（および `rollback` / `reset` / `restoreFromFullSnapshot`）により退避スロットが確実にプールへ返却され、VRAM リークは起きません。

### 2.2 投機 Prefill 中間チャンクの非同期ステージ転送と Vision MTP ライブ引き継ぎ

- `keepHiddenOnDevice == true` の中間チャンクでも `AsyncStageHandoffBackend` を有効化し、GPU 1 の全層コマンド記録完了時に `submitDeferredStageNonBlocking()` で非ブロッキング投入することで、GPU 0 実行中の CPU 先行記録オーバーラップと中間ヒープ確保ゼロ化を実現しました。
- Vision Turn 1（`reusedTokens == 0`）でも全 40 層通過後の視覚統合済み `finalHyperHiddenView` で MTP KV を全域ウォームアップしているため `isFullContextSynced = true` として記録し、続くテキスト追質問（Turn 2+）でライブ MTP KV キャッシュをそのまま引き継げるようにしました（最終出力分布は常に `SpeculativeVerifier` により 40 層ターゲットモデルと厳密一致）。

---

## 3. 実機クリーン計測結果（2× RTX 5060 Ti 16 GB・`Qwen4-35B-A3B-UD-Q4_K_M` + `mmproj-F16.gguf`）

Release ビルド・診断用環境変数すべて解除・ウォームアップ後の `amatsubame serve`（`--backend vulkan --gpus all --kv-precision f16`）における `/v1/chat/completions` TTFT 実測値です。

| シナリオ | モード | 総入力 tok | 再利用 tok | 旧 TTFT（Phase 15） | **Phase 16-1 TTFT** | 高速化倍率 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Text Turn 1（コールド） | 通常（非投機） | 50 | 0 | ~`203 ms` | **`187.0 ms`** *(34 tok: `172 ms`)* | **1.09×** |
| Text Turn 2（`live_exact`・差分 22 tok） | 通常（非投機） | 103 | 81 | `109.0 ms` | **`78.0 ms`** | **1.40×（-28.4%）** |
| Text 分岐（`systemBoundary` 巻き戻し） | 通常（非投機） | 48 | 32 | — | **`62.0 ms`** | — |
| Text 同一再試行（`preGenerationBoundary`） | 通常（非投機） | 48 | 47 | — | **`16.0 ms`** | — |
| `768×768` Vision Turn 1（コールド・ViT 込み） | 通常（非投機） | 627 | 0 | `781.0 ms` | **`641.0 ms`** | **1.22×（-17.9%）** |
| `768×768` Vision Turn 2（`live_exact`・差分 19 tok） | 通常（非投機） | 677 | 658 | `125.0 ms` | **`63.0 ms`** | **1.98×** |
| Text Turn 1（コールド） | MTP 投機（`draft=2`） | 48 | 0 | `672.0 ms` | **`204.0 ms`** *(32 tok: `172 ms`)* | **3.29×** |
| Text Turn 2（`live_exact`・差分 22 tok） | MTP 投機（`draft=2`） | 101 | 79 | `204.0 ms` | **`94.0 ms`** | **2.17×** |
| Text 分岐（`systemBoundary` 巻き戻し） | MTP 投機（`draft=2`） | 46 | 30 | — | **`78.0 ms`** | — |
| Text 同一再試行（`preGenerationBoundary`） | MTP 投機（`draft=2`） | 46 | 45 | — | **`31.0 ms`** | — |
| `768×768` Vision Turn 1（コールド・ViT 込み） | MTP 投機（`draft=2`） | 625 | 0 | `1,156.0 ms` | **`703.0 ms`** | **1.64×** |
| `768×768` Vision Turn 2（`live_exact`・差分 19 tok） | MTP 投機（`draft=2`） | 675 | 656 | `390.0 ms` | **`78.0 ms`** | **5.00×** |
