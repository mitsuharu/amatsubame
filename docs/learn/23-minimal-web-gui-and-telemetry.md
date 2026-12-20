# 23. 最小限の Web GUI とリアルタイム推論テレメトリ

## 設計方針：外部依存ゼロのシングルページ配信

ローカル LLM 推論エンジンに付属する開発・検証用 UI は、Node.js ビルドや外部 CDN に依存するとオフライン環境やクロスプラットフォーム配布で壊れやすくなります。
`amatsubame` では、`amatsubame serve` に内蔵した単一 HTML（[WebUI.swift](../../Sources/AmatsubameServer/WebUI.swift)）を `GET /` で直接配信し、**ブラウザで `http://127.0.0.1:8080/` を開くだけで即座にチャットと内部メトリクスを観察できる**設計を採用しました。

---

## エンドポイント構成

| パス | メソッド | 役割 |
| --- | --- | --- |
| `/` , `/index.html` | `GET` | 外部依存ゼロのチャット & メトリクス Web GUI（HTML5 + Vanilla JS） |
| `/api/metrics` | `GET` | リアルタイム推論テレメトリ JSON（`ServerMetricsSnapshot`） |
| `/health` | `GET` | 死活確認・使用モデル／バックエンド名 |
| `/v1/models` | `GET` | OpenAI 互換モデル一覧 |
| `/v1/chat/completions` | `POST` | OpenAI 互換チャット補完（SSE ストリーミング・`reasoning_content` 対応） |

---

## 可視化される内部メトリクス（`GET /api/metrics`）

`Qwen4ChatEngine` がリクエスト完了ごとに計測・保持するスナップショット（[ServerMetrics.swift](../../Sources/AmatsubameServer/ServerMetrics.swift)）を 3 秒間隔＋生成完了直後にポーリングして表示します：

1. **生成速度とレイテンシ**:
   - `last_decode_tokens_per_sec`（tok/s）と `last_ttft_ms`（Time to First Token）
2. **MoE Expert LRU キャッシュ（階層オフロード時）**:
   - `offload.hit_rate`（VRAM スラブヒット率）、`cache_hits` / `cache_misses`、`bytes_transferred_to_vram`（DMA 転送量）、`cpu_fallbacks`
3. **ページ化 KV & Lightning Indexer**:
   - `kv_precision`（`f32` / `f16` / `q8`）、`last_kv_cache_bytes`、`sparse.kv_read_ratio`（スパース選択による KV 読込削減比）
4. **メモリと累積統計**:
   - `host_rss_bytes`（Linux `VmRSS`）、`vram_bytes`、`total_requests`、`total_completion_tokens`

---

## クライアント側のストリーミングと安全な DOM 更新

- **SSE 逐次パース**: `fetch('/v1/chat/completions', { stream: true })` の `ReadableStream` をフレーム単位（`\n\n`）で分割し、`delta.reasoning_content` は折りたたみ式の `<details class="reasoning">` へ、`delta.content` は本文領域へリアルタイム描画する。
- **生成中断**: `Stop` ボタンが `AbortController.abort()` を呼ぶと TCP 接続が閉じられ、サーバー側の `PlatformSocket.sendAll` が `false` を返して推論ループを即座に打ち切る。
- **XSS 対策**: ユーザー入力・モデル出力の描画には `innerHTML` を使わず、すべて `textContent` のみを使用する。

---

## 起動例

```sh
swift run amatsubame serve Tests/AmatsubameModelTests/Fixtures/tiny-qwen4 \
  --backend vulkan --offload-slabs 4 --kv-precision q8 --port 8080
# ブラウザで http://127.0.0.1:8080/ を開く
```
