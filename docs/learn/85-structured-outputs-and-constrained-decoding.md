# 85. Structured Outputs と制約付きデコード（JSON Schema PDA ＋ GPU ロジットビットマスク）

Phase 17-3 では、OpenAI 互換の `response_format`（`/v1/chat/completions`）および `text.format`（`/v1/responses`）における `json_object` / `json_schema` 構造化出力（Structured Outputs）を実装しました。

---

## 1. なぜプロンプト指示だけでは不十分か

システムプロンプトで「必ず JSON のみで返答してください」と指示しても、LLM は確率分布に従ってトークンをサンプルするため、以下のような構文破壊が一定の確率で発生します。

- 先頭・末尾に Markdown コードフェンス（```` ```json ````）や前置き文を出力する
- 文字列内の二重引用符や制御文字をエスケープし忘れる
- `required` フィールドの欠落、未定義キーの混入、`integer` 欄への小数点や文字列の混入

エージェントハーネス（`dsh` / Codex / Cline 等）やアプリケーション連携では、1 文字の構文エラーでも JSON パーサが例外を出してワークフロー全体が停止します。これを数学的に **0% の構文違反** へ抑え込む手法が **制約付きデコード（Constrained Decoding）** です。

---

## 2. 数式とアルゴリズム

時刻 $t$ におけるモデルの生ロジットを $z_t \in \mathbb{R}^V$（$V = 248{,}320$）とし、現在の構文状態 $s_t$ から受理可能なトークン集合を $A(s_t) \subseteq \{0, \dots, V-1\}$ とします。制約付きデコードでは、許可ビットマスク $m_t \in \{0, 1\}^V$（$m_t[i] = \mathbb{1}[i \in A(s_t)]$）を用いてロジットを次のように変換してから `argmax` または Top-K Softmax を実行します。

$$
\tilde{z}_t[i] =
\begin{cases}
z_t[i] & \text{if } m_t[i] = 1 \\
-10^{30} & \text{if } m_t[i] = 0
\end{cases}
$$

### なぜ $-\infty$ ではなく有限番兵 `-1.0e30` を使うのか

`topk_rows_stage1.comp` のような並列 Softmax 縮約では、あるワークグループが担当する語彙スライスに許可トークンが 1 個も含まれないケース（例: 248,320 語彙中 1 トークンのみ許可）が発生します。このとき $-\infty$ を使うと局所最大値 $m_{\text{local}} = -\infty$ に対して $\exp((-\infty) - (-\infty)) = \exp(\text{NaN}) = \text{NaN}$ が発生し、縮約全体が汚染されます。

有限値 `-1.0e30` を使えば次の 3 条件を同時に満たせます。

1. 任意の有限ロジット $z_t[i]$ に対し `-1.0e30` は常に厳密に小さく、`argmax` や Top-K で選ばれることがない。
2. 任意の温度 $T \ge 10^{-4}$ に対して $(z_{\text{allowed}} - (-10^{30})) / T \gg 89$ のため、IEEE-754 FP32 で $\exp((-10^{30} - z_{\max})/T) = 0.0$（厳密な確率 0）となる。
3. スライス内がすべて不許可でも `(-1e30) - (-1e30) = 0.0` のため **NaN が一切発生しない**。

---

## 3. 設計と実装（`JSONSchemaGrammar.swift` ＋ `apply_logit_bitmask.comp`）

### 3.1 バイトレベル JSON / JSON Schema プッシュダウンオートマトン（PDA）

`Sources/AmatsubameModel/JSONSchemaGrammar.swift` では、BPE の複数バイト結合トークン（例: `"\"city\":"`, `"\"東京\""`, `"}, "`）や UTF-8 多バイト文字の途中分割を正確に扱うため、文字単位ではなく **バイト単位（`UInt8`）の非決定性プッシュダウンオートマトン（`JSONConstraintAutomaton`）** を実装しています。

- **`JSONSchemaCompiler`**: JSON Schema（`$defs`/`definitions` の `$ref` 解決、`const`、`enum`、`anyOf`/`oneOf`、ユニオン `type` 配列、`object` の `properties`/`required`/`additionalProperties`、`array` の `items`/`minItems`/`maxItems`、`string`/`number`/`integer`/`boolean`/`null`）を内部 AST（`JSONSchemaNode`）へコンパイルします。
- **厳密オブジェクト制約**: `additionalProperties: false` のとき、残存未出力キーのバイト列プレフィックスしかキー文字列として受理せず、全 `required` キーが出力されるまで `}` を禁止し、全プロパティ消費後は `,` を禁止します。
- **思考ブロック（`<think>...</think>`）との両立**: Qwen4 の思考モードが有効な場合、`JSONConstraintSession` は `</think>` が出力されるまで制約を無制約（`nil`）に保ち、`</think>` 直後の本文（先頭改行含む）から厳密な JSON 制約を開始します。

### 3.2 高速ビットマスク生成（248K 語彙でも数マイクロ秒〜サブミリ秒）

毎トークンごとに全 248,320 語彙を愚直に走査すると CPU がボトルネックになるため、`ConstrainedVocabIndex` でモデルロード後に初回だけ次の索引を構築してキャッシュします。

1. **先頭バイト 256 バケット索引（`tokensByFirstByte[256]`）**: 現在のオートマトン状態が受理可能な先頭バイト集合を 256-bit（`UInt64 × 4`）で計算し、該当バケットに属するトークンだけを試行します。
2. **文字列内部高速経路（`plainStringMask`）**: 文字列リテラル内部（エスケープ待ち・UTF-8 継続バイト待ちでない状態）では、引用符 `"`・バックスラッシュ `\`・制御文字を含まない有効な UTF-8 トークン全体の事前計算済みビットマスク（31 KiB）を丸ごとコピーし、特殊文字を含むトークンだけを検査します。
3. **状態キャッシュ（`maskCache`）**: 同一オートマトン状態への再訪時は計算済みビットマスクを O(1) で再利用します。

### 3.3 GPU 側ビットマスク適用（全語彙 CPU ダウンロードゼロ）

`Shaders/glsl/apply_logit_bitmask.comp` は 1 語彙 1 ビット（248,320 語彙でわずか **31 KiB**）のビットマスクを `logitAllowedBitmaskScratch` へアップロードし、GPU 上のロジット配列へインプレース適用します。

```
LM Head [1, 248320] (VRAM)
  └─ applyLogitPenalties (GPU)
  └─ applyLogitBitmask   (GPU, 31 KiB マスク転送のみ)
  └─ argmaxRows / topKRows (GPU, 4 B〜数百 B のみ CPU へ返却)
```

これにより、構造化出力を有効化しても **970 KB の全語彙ロジットを CPU へダウンロードする必要がなく**、Decode スループット低下を最小限に抑えます。なお、制約付きデコード中は 1 トークン単位で状態遷移を検証するため、MTP 投機的デコードは自動的に一時無効化されます。

---

## 4. 利用例

### `/v1/chat/completions`

```json
{
  "model": "Qwen4-35B-A3B",
  "messages": [{"role": "user", "content": "東京の天気例を JSON で返して"}],
  "response_format": {
    "type": "json_schema",
    "json_schema": {
      "name": "weather",
      "strict": true,
      "schema": {
        "type": "object",
        "properties": {
          "city": { "type": "string" },
          "temp_c": { "type": "integer" }
        },
        "required": ["city", "temp_c"],
        "additionalProperties": false
      }
    }
  }
}
```

### `/v1/responses`

```json
{
  "model": "Qwen4-35B-A3B",
  "input": "東京の天気例を JSON で返して",
  "text": {
    "format": {
      "type": "json_schema",
      "name": "weather",
      "strict": true,
      "schema": {
        "type": "object",
        "properties": {
          "city": { "type": "string" },
          "temp_c": { "type": "integer" }
        },
        "required": ["city", "temp_c"],
        "additionalProperties": false
      }
    }
  }
}
```
