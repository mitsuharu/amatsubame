# 20. OpenAI API 互換 HTTP サーバーと SSE ストリーミング（`amatsubame serve`）

PR #21 では、外部 Web フレームワークに一切依存しない純 Swift 6 製の OpenAI 互換 HTTP/1.1 + Server-Sent Events（SSE）サーバー（`AmatsubameServer`）と `amatsubame serve` CLI サブコマンドを実装しました。これで **Phase 4 およびマイルストーン 3 の基盤** が整いました。

---

## 1. エンドポイント仕様と OpenAI クライアント互換性

OpenAI SDK・`curl`・各種 AI ハーネス（Claude / OpenAI 互換フロントエンド等）からそのまま接続できるよう、以下のエンドポイントと CORS ヘッダ（`Access-Control-Allow-Origin: *`）を提供します。

| メソッド & パス | 用途 | レスポンス |
| --- | --- | --- |
| `GET /health` | 死活監視・使用中バックエンド確認 | `{"status":"ok","model":"...","backend":"..."}` |
| `GET /v1/models` | モデル一覧取得 | `{"object":"list","data":[{"id":"...","object":"model",...}]}` |
| `POST /v1/chat/completions` | チャット生成（`stream: false` / `stream: true`） | JSON 一括返却、または `text/event-stream` SSE チャンク＋`data: [DONE]` |
| `OPTIONS *` | ブラウザ / Web UI の CORS プリフライト | `204 No Content` |

---

## 2. Qwen4 `<think>...</think>` のストリーミング分離（`ReasoningContentParser`）

Qwen4 は `reasoning_effort` が `off` 以外のとき、思考プロセスを `<think>...</think>` で囲んで生成します。しかし BPE トークン境界はタグ文字列の途中（例: `"<th"` + `"ink>"`、`"</thi"` + `"nk>"`）で切れることが頻繁にあります。

`ReasoningContentParser` は状態機械として **末尾が対象タグのプレフィックスと一致する部分だけを保留（hold）し、確定した文字列だけを即座に `reasoning_content` または `content` へ排出**します。

```text
入力トークン列:  "<th"  -> "ink>" -> "Step 1" -> "</thi" -> "nk>" -> "Answer"
状態遷移:       保留      思考開始   reasoning    保留       本文開始   content
SSE delta:      (なし)    (なし)    reasoning    (なし)     (なし)    content
```

これにより、タグの断片が UI へ一切漏れず、OpenAI 互換の `delta.reasoning_content` と `delta.content` へ正確に分離されます。

---

## 3. セッション直列化・クライアント切断キャンセル

- **推論キューの直列化**: `Qwen4ChatEngine` は推論実行をロックで直列化し、`/health` や `/v1/models` の並列応答を妨げずに KV / SSM キャッシュの競合を防ぎます。
- **即座のキャンセル**: SSE 送信中にクライアントが切断すると、ソケット書き込み（Linux では `MSG_NOSIGNAL`、macOS では `SO_NOSIGPIPE` により `SIGPIPE` クラッシュを防止）が `false` を返し、`streamChatCompletion` が即座に自己回帰ループを打ち切ります。

---

## 4. 起動と `curl` 検証例

```sh
# サーバー起動（RTX 4070 / Vulkan、または --backend cpu）
swift run amatsubame serve Tests/AmatsubameModelTests/Fixtures/tiny-qwen4 \
  --backend vulkan --host 127.0.0.1 --port 8080

# モデル一覧と SSE ストリーミングの確認
curl http://127.0.0.1:8080/v1/models
curl -N http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"tiny-qwen4","messages":[{"role":"user","content":"Hello"}],"max_tokens":4,"stream":true}'
```
