# 53. OpenAI Responses API（`POST /v1/responses`）と Codex CLI 連携

## なぜ Responses API が必要か

従来の OpenAI 互換ローカルサーバーの多くは `POST /v1/chat/completions` のみを実装していますが、**OpenAI Codex CLI**（`wire_api = "responses"`）や最新の OpenAI 公式 SDK では、次世代 API である **Responses API（`POST /v1/responses`）** が標準となっています。

Chat Completions API と Responses API の主な違いは次の 4 点です。

| 観点 | Chat Completions (`/v1/chat/completions`) | Responses API (`/v1/responses`) |
| --- | --- | --- |
| 入力形式 | `messages: [{role, content}]` 固定 | 文字列 `input` または型付き配列（`message` / `function_call` / `function_call_output`）＋`instructions` |
| ツール定義 | `tools: [{type:"function", function:{...}}]`（ネスト） | `tools: [{type:"function", name, description, parameters}]`（フラット） |
| 出力構造 | `choices[0].message`（`content` / `reasoning_content` / `tool_calls`） | `output: [reasoning, message, function_call, ...]` の順序付きアイテム配列 |
| SSE 形式 | `data: {chat.completion.chunk}\n\n` + `data: [DONE]` | 名前付きイベント `event: response.output_text.delta\ndata: {...}\n\n` と単調増加 `sequence_number` |
| 会話状態 | 毎ターン全履歴をクライアントが再送 | `previous_response_id` によるサーバー側履歴連鎖（`GET` / `DELETE /v1/responses/{id}` も提供） |

## 設計意図（既存 Qwen4 エンジン & Prompt Caching の再利用）

`amatsubame` では Responses API 用に推論経路を二重化せず、[`OpenAIResponsesTypes.swift`](../../Sources/AmatsubameServer/OpenAIResponsesTypes.swift) の `ResponsesRequestConverter` で内部の `ChatCompletionRequest` へ正規化しています。

1. **マルチターン履歴と Prompt Caching の相乗効果**:
   - `store: true`（既定）の応答は有界 FIFO ストア（`ResponsesStore`・既定 256 件）へ保存され、`previous_response_id` 指定時は直前までの正規化済み会話履歴へ新規 `input` を追記して推論します。
   - 会話プレフィックスのトークン列がそのまま維持されるため、PR #78 で実装した **Prompt Caching（KV / SSM / PLE 再利用）** が自動的にヒットし、レスポンス連鎖時の TTFT を大幅に短縮できます（再利用トークン数は `usage.input_tokens_details.cached_tokens` へ返却されます）。
2. **思考プロセス・テキスト・ツール呼び出しの厳密なイベント遷移**:
   - ストリーミング時（`stream: true`）は、`response.created` → `response.in_progress` → 各 `output_item`（`reasoning` / `message` / `function_call`）の `added`・`delta`・`done` → `response.completed`（または `response.incomplete`）の順に、厳密に単調増加する `sequence_number` 付きで送出します。
   - `reasoning.effort: "none" | "minimal"` は `enable_thinking: false` へ変換し、`developer` ロールは Qwen4 向けの `system` へ正規化します。

## OpenAI Codex CLI からの接続例

```sh
amatsubame harness-config codex
```

出力される設定を `~/.codex/config.toml` へ追記し、環境変数を設定して起動します。

```toml
model = "Qwen4-35B-A3B-UD-Q4_K_M"
model_provider = "amatsubame"

[model_providers.amatsubame]
name = "Amatsubame Local"
base_url = "http://127.0.0.1:8080/v1"
wire_api = "responses"
env_key = "AMATSUBAME_API_KEY"
```

```sh
export AMATSUBAME_API_KEY=local
codex
```
