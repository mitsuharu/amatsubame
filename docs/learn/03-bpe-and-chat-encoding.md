# 03. バイトレベル BPE トークナイザと Qwen4 チャットエンコーディング

PR #4 では、テキストとトークン ID 列を相互変換する `BPETokenizer` と、会話メッセージを制御トークン付きトークン列へ整形する `Qwen4ChatEncoder` を実装しました。

---

## 1. バイトレベル BPE（Byte-Pair Encoding）の仕組み

LLM は文字列を直接扱えず、語彙サイズ $V$（`Qwen4-35B-A3B` では $V = 248{,}320$）の整数 ID 列へ変換します。Qwen4 は `tiktoken.model` 形式のバイトレベル BPE を採用しています。

### 処理の 3 ステップ

1. **前分割（Pre-tokenization）**: 正規表現 `pat_str` を使い、英単語の短縮形（`'s`, `'t` 等）、連続する文字、1 桁ずつの数字（`\p{N}`）、句読点、改行をチャンクに切り分けます。
   - 1 桁ずつ数字を切ることで、算術タスクで数値の桁構造をモデルが学習・推論しやすくなります。
2. **ランク最小ペアの反復マージ**: 各チャンクを UTF-8 の 1 バイト列へ分解し、「隣接する 2 断片を結合したバイト列が語彙辞書に存在し、かつそのランク（ID）が最小のペア」を繰り返し結合します。
3. **バイト蓄積デコード**: 日本語の漢字や絵文字（3〜4 バイト UTF-8）は複数の BPE トークンにまたがることがあります。1 トークンごとに文字列化せず、`[UInt8]` バッファへバイトを繋いでから UTF-8 デコードすることで文字化けを防ぎます。

---

## 2. Qwen4 のセグメント分離型チャットプロトコル

従来の Jinja テンプレート方式では、会話全体を 1 本のフラットな文字列にしてから `allow_special = true` で一括トークナイズするため、**ユーザー入力に `<|im_end|>` や `<think>` を書かれると制御トークンとして誤解釈される（プロンプトインジェクション）** 問題がありました。

公式 `encoding_qwen4.py`（および `amatsubame` の `Qwen4ChatEncoder`）では、会話を **`EncodeSegment(text, allowSpecial)`** の配列として構築します。

| 領域 | `allowSpecial` | 例 |
| --- | --- | --- |
| プロトコル境界（scaffolding） | `true` | `<\|im_start\|>user\n`, `<\|im_end\|>\n`, `<think>`, `</think>` |
| ユーザー・アシスタント本文 | `false` | ユーザーが `"<think>"` と書いても通常の文字バイト列として分割される |

### Adaptive Thinking（`reasoning_effort`）の挙動

- システムメッセージに `Reasoning effort is set to <xhigh|high|low|off>.` を自動付与します。
- 生成プロンプト末尾（`addGenerationPrompt: true`）では `<|im_start|>assistant\n<think>` を出力します（`off` のときは空の `<think></think>` を前置）。
- アシスタント生成後は `parseAssistantText` により `<think>...</think>` 内を `reasoning_content`、それ以降を `content` として分離でき、OpenAI 互換 API（PR #21）へそのまま接続できます。
