# 30. DeepSeek ハーネス（`dsh`）互換と Qwen4 ツール呼び出しプロトコル

ローカル LLM 推論エンジンを単なるチャットボットではなく**自律型コーディングエージェントのバックエンド**として使うためには、DeepSeek Harness（`dsh`）をはじめとする OpenAI 互換エージェントハーネスの仕様を正確に満たす必要があります。

本ドキュメントでは、`Qwen4-35B-A3B` 公式 GGUF の `tokenizer.chat_template` を裏取りした上で実装したツール呼び出し（Function Calling）・思考履歴再生・`dsh` 連携の仕組みを解説します。

---

## 1. エージェントハーネス（`dsh`）が OpenAI 互換サーバーへ要求すること

DeepSeek Harness（`dsh`）は `~/.dsh/settings.yaml` で `api: openai-completions` を宣言することで、任意のローカル OpenAI 互換サーバーへ接続できます。

```yaml
llm-pi-ai:
  providers:
    amatsubame-local:
      displayName: "Amatsubame Local"
      api: openai-completions
      baseURL: "http://127.0.0.1:8080/v1"
      apiKeyEnv: "AMATSUBAME_API_KEY"
      models:
        - id: "Qwen4-35B-A3B-UD-Q4_K_M"
          name: "Qwen4-35B-A3B-UD-Q4_K_M"
```

しかし、単純なテキストチャット用の `/v1/chat/completions` 実装では、エージェント実行時に以下の箇所で破綻します。

| ハーネスが送受信する仕様 | 従来の簡易サーバーでの問題 | `amatsubame` での対応 |
| --- | --- | --- |
| `content: null` や `[{"type":"text","text":"..."}]` 配列 | `String` 固定デコードで HTTP 400 | `OpenAIChatMessage` で `null`・文字列・配列コンテンツをすべて透過デコード |
| `role: "developer"` / `role: "tool"` / `tool_call_id` | 未知ロール無視・ツール結果と紐付かない | `developer` を `system` にマップ、連続 `tool` 応答を直前 `tool_calls[].id` 順に整列 |
| `reasoning_content` + `tool_calls` のマルチターン再生 | 次ターンで思考過程やツール呼び出し履歴が欠落 | `<think>...</think>` と `<tool_call>...</tool_call>` を履歴ターンへ忠実に再構成 |
| `tools` / `tool_choice` / `max_completion_tokens` | ツール定義がプロンプトに渡らずモデルが呼べない | Qwen4 公式 `<tools>` マクロでシステムプロンプトへ注入（`tool_choice: "none"` で抑止） |
| SSE `delta.tool_calls` + `finish_reason: "tool_calls"` | XML タグが生本文に漏れ、ハーネスがツール実行できない | 状態機械 `ToolCallStreamParser` でストリーム抽出し構造化 `tool_calls` として返却 |

---

## 2. Qwen4 公式 GGUF テンプレートのツールプロトコル

`Qwen4-35B-A3B-UD-Q4_K_M` の GGUF メタデータ（`tokenizer.chat_template`）に格納されている公式仕様では、ツール定義と呼び出しは次の構造を持ちます。

### 2.1 ツール定義の注入（`system` ターン）

```xml
# Tools

You may call one or more functions to assist with the user query.

You are provided with function signatures within <tools></tools> XML tags:
<tools>
{"type":"function","function":{"name":"get_weather","parameters":{...}}}
</tools>

If you choose to call a function, use exactly this format:
<tool_call>
<function={function-name}>
<parameter={parameter-name}>
{parameter-value}
</parameter>
</function>
</tool_call>
```

### 2.2 ツール呼び出し出力と 2 段状態機械ストリームパーサ

推論中、モデルは以下のように「思考（`<think>`）→ 任意の前置き本文 → ツール呼び出し（`<tool_call>`）」の順でトークンを生成します。

```
トークン列
  │
  ▼
[Stage 1] ReasoningContentParser
  ├── <think>...</think> ──► SSE delta.reasoning_content
  └── 思考外テキスト
        │
        ▼
[Stage 2] ToolCallStreamParser（tools 有効時）
  ├── 通常本文           ──► SSE delta.content
  └── <tool_call>...</tool_call>
        ├── Qwen4 公式 XML (<function=...> / <parameter=...>)
        └── Hermes JSON フォールバック ({"name":..., "arguments":...})
              │
              ▼
        SSE delta.tool_calls + finish_reason = "tool_calls"
```

#### トークン境界を跨ぐタグの安全な保留

BPE トークナイザでは `<tool_call>` が `<tool`, `_call`, `>` のように複数トークンへ分割されることがあります。
`ToolCallStreamParser` は `ReasoningContentParser` と同じ **末尾部分プレフィックス保留アルゴリズム**（`trailingPartialPrefixLength`）を採用しており、`<tool_call>` の先頭部分と一致する末尾文字だけを次トークンまで保留することで、不正な断片が `delta.content` へ漏れるのを防ぎつつ最小遅延でストリーミング配信します。

#### スキーマ参照によるパラメータ型変換

Qwen4 の XML 形式ではすべてのパラメータ値がテキストとして出力されます（例: `<parameter=timeout>\n30\n</parameter>`）。
`ToolCallStreamParser` はリクエストに含まれる `tools[].function.parameters.properties[k].type` を参照し、`string` 型の `"0123"` は文字列のまま保持しつつ、`integer` / `number` / `boolean` / `object` / `array` を適切な JSON 型へ変換します。

---

## 3. CLI / HTTP API からの `dsh` 設定生成

- CLI から設定スニペットを出力する:
  ```sh
  amatsubame dsh-config --host 127.0.0.1 --port 8080 --model Qwen4-35B-A3B-UD-Q4_K_M
  ```
- 起動中のサーバー（LAN 上の他 PC 含む）から接続先 URL 込みの設定 JSON を取得する:
  ```sh
  curl -s http://127.0.0.1:8080/api/harness/dsh-config
  ```
- ローカル実行時は認証キー検証を行わず任意の `Authorization: Bearer ...` を受理するため、`export AMATSUBAME_API_KEY=local` を設定するだけで `dsh` から即座に接続できます。
