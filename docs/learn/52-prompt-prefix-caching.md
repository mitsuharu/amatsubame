# 52. プレフィックス KV / SSM / PLE キャッシュ再利用（Prompt Caching）

## 1. 課題: エージェント運用で毎ターン繰り返される長い Prefill

`dsh`・OpenCode・Cline・Studio チャットなどのマルチターン会話やエージェント運用では、毎回の `/v1/chat/completions` リクエストで以下の長い先頭トークン列が完全に一致します。

1. **システムプロンプト + `<tools>` 関数定義**（1,000〜4,000+ トークン）
2. **直前ターンまでの会話履歴・ツール実行結果**

毎回ゼロから Prefill し直すと、2,200 トークンの入力でも 2× RTX 5060 Ti で約 3.0〜3.3 秒の初回応答待ち（TTFT）が毎ターン発生します。

## 2. Qwen4 ハイブリッド構造ならではの難所

純粋な Transformer であれば KV キャッシュを任意位置 $L$ へ切り詰める（truncate）だけで過去位置へ戻れます。しかし `Qwen4-35B-A3B` は **3 種類の状態** を持つハイブリッドモデルです。

| 層 / 状態 | 層数 | 可逆性（巻き戻し） | サイズ（35B 実モデル） |
| --- | ---: | --- | ---: |
| **Full Attention KV + Indexer Key** | 10 層 | **可逆（$O(1)$ で任意長 $L$ へ切り詰め可能）** | `f16` で約 `53 MiB @ 2K` |
| **GatedDeltaNet SSM (`convHistory` + 再帰行列 $S_t$)** | 30 層 | **不可逆**（$S_t = \alpha_t S_{t-1} + \beta_t k_t v_t^\top$ は逆算不能） | 固定約 `63 MiB`（seq 長非依存） |
| **Layer 1 Engram / PLE (`previousTokens` + 拡張 Conv1D 履歴)** | 1 層 | **不可逆** | 固定約 `0.2 MiB` |

ここで重要な観察は、**不可逆状態の合計サイズがコンテキスト長に依らず常に約 63 MiB と固定かつ軽量** である点です。

## 3. 設計: 単一 VRAM ライブキャッシュ + ホスト RAM 境界チェックポイント

[PromptPrefixCache.swift](../../Sources/AmatsubameModel/PromptPrefixCache.swift) の `Qwen4PromptCache` は、追加 VRAM 消費ゼロで以下 3 つの再利用経路を統合します。

```
[VRAM 常駐: 単一の activeCache (KV + Indexer + GDN + PLE)]
  │
  ├── ① Live Exact ヒット（復元 0 ms）
  │     次プロンプトが activeTokens 全体をプレフィックスに含む場合
  │     → 状態コピー・切り詰め一切なしで末尾差分だけを即座に Prefill
  │
  ├── ② Checkpoint Rollback ヒット（復元数 ms・追加 VRAM 0 B）
  │     共通プレフィックス長 L < activeTokens.count の場合（<think> 省略・新規セッション等）
  │     → L 以下で最深のホストチェックポイント（~63 MiB）を選択
  │     → KV / Indexer を O(1) で L へ切り詰め（AttentionDeviceKVBox.truncateAll）
  │     → GDN / PLE を既存 VRAM バッファへインプレース転送（restoreAllFromHost）
  │
  └── ③ Cache Miss
        一致なし・KV 精度変更・前ターン例外中断時 → 新規 Qwen4Cache を確保
```

### 3.1 戦略的チェックポイント境界

[Qwen4ChatEncoder.swift](../../Sources/AmatsubameTokenizer/Qwen4ChatEncoder.swift) の `renderTokensWithBoundaries` が単一トークナイズ走査で次の境界を抽出し、`Qwen4Model.forwardPrefillSuffix` が 256 トークンチャンク Prefill の途中で正確にスナップショットを採取します。

1. **`systemBoundary`（pinned 保護）**: 先頭 `system` ターン（システム指示 + `<tools>`）の終端。上限（既定 8 点・ホスト RAM 最大約 500 MiB）による追い出し対象から除外し、**別セッションでもシステムプロンプトが即ヒット**するよう保護します。
2. **`preGenerationBoundary`**: `<|im_start|>assistant\n` の直後（`<think>` の直前）。次ターンでクライアントが `reasoning_content` を省略・トリムしても、または同一プロンプトを再生成しても **98〜99.9% のプレフィックス一致** を保証します。
3. **一定間隔ストライド（既定 `512` トークン）**: システムプロンプト末尾（例: `reasoning_effort` 切替）や会話途中が編集された場合でも直近 512 トークン境界から部分再利用します。

### 3.2 安全性・並行性・マルチ GPU 境界修正

- **例外安全（Take / Commit 所有権モデル）**: `prepare()` 時点で内部の `activeCache` を一旦 `nil` にして貸し出し、推論が例外なく終了したときのみ `commit()` で返却します。途中エラー（OOM 等）が起きても半端な状態のキャッシュが次回リクエストへ混入しません。
- **最低 1 トークンフォワード不変条件**: 次トークンロジットを得るため、再利用上限は常に `promptTokens.count - 1` へ制限します。
- **マルチ GPU 1 トークン中間チャンク修正**: チャンク分割で偶然 `seqLen == 1 && skipOutputHead == true` になった場合、末尾の `downloadFloat32`/`argmaxRows` が走らず `AsyncStageHandoffBackend` の遅延アップロードが `defer` で取り消される潜在不具合を検出・修正（`!skipOutputHead` ガード追加）しました。

## 4. OpenAI 互換 API・テレメトリ連携

- `POST /v1/chat/completions`（非ストリーム・SSE ストリーム双方）の `usage` に OpenAI 標準の `prompt_tokens_details.cached_tokens` を返却します。
- `GET /api/metrics` / `GET /api/monitor` に `prompt_cache`（`hits` / `misses` / `live_hits` / `checkpoint_hits` / `total_reused_tokens` / `checkpoint_count` / `checkpoint_bytes`）と `recent_requests[].cached_prompt_tokens` を公開します。
- あわせて `Qwen4ChatEngine` 自身も `forwardPrefillSuffix`（256 チャンク分割）と Greedy 時 `forwardLastTokenGreedy`（GPU 4B argmax）へ統一しました。

## 5. 2× RTX 5060 Ti 実機計測（`Qwen4-35B-A3B-UD-Q4_K_M`・`f16` KV・2,200+ tok）

Release ビルド・診断環境変数解除条件で `amatsubame serve`（GPU 0 `0..<22` 層 + GPU 1 `22..<40` 層）へ HTTP リクエストを送信した結果です。

| シナリオ（2,200+ tok・スパース境界 2,048 跨ぎ） | 入力 tok | 再利用 tok（割合） | TTFT | コールド比 |
| --- | ---: | ---: | ---: | ---: |
| **Turn 1（コールド Prefill）** | 2,222 | 0 (`0.0%`) | `3,016 ms` | 1.00× |
| **Turn 2b 比較用（キャッシュ消去後コールド）** | 2,220 | 0 (`0.0%`) | `3,344 ms` | 1.00× |
| **Turn 2a（直接追記・Live Exact ヒット）** | 2,267 | **2,245 (`99.0%`)** | **`312 ms`** | **9.67× 高速** |
| **Turn 2b（別セッション同一 system・Pinned Rollback）** | 2,220 | **2,197 (`99.0%`)** | **`313 ms`** | **10.68× 高速** |
| **Turn 3a（`reasoning_effort` 変更・512 ストライドヒット）** | 2,217 | **1,536 (`69.3%`)** | **`1,297 ms`** | **2.33× 高速** |
| **Turn 3b（`<think>` 省略・`preGenBoundary` Rollback）** | 2,249 | **2,216 (`98.5%`)** | **`296 ms`** | **10.2〜11.3× 高速** |

- Turn 2b のチェックポイントロールバック生成結果とキャッシュ消去後のコールド生成結果は **100% 完全一致** を確認済みです。
- 5 チェックポイント保持時のホスト RAM 占有は **315.5 MiB**（1 点あたり約 `63.1 MiB`）、追加 VRAM は **0 B** です。
