# 72. GPU ロジット補正による反復ペナルティ（`presence_penalty` / `frequency_penalty` / `repetition_penalty`）

本ドキュメントは **PR #126（Phase 13-3）** で実装した、GPU Top-K / MTP 投機的デコードの高速経路を一切劣化させない $O(U)$ 疎ロジット補正カーネル `apply_logit_penalties.comp`、MTP 検証バッチ行ごとの厳密な累積カウント整合、および OpenAI API / Studio UI 接続の解説です。

---

## 1. 背景と課題

Qwen4-35B-A3B 公式は非思考（一般会話）モードで `presence_penalty = 1.5` を推奨しており、OpenAI API（`/v1/chat/completions`, `/v1/responses`）やエージェントクライアントからも `presence_penalty` / `frequency_penalty` / `repetition_penalty` の指定が広く使われます。

しかし、これらを単純に CPU 側で適用すると、PR #118（GPU Top-K）・PR #119（サーバー MTP 投機的デコード）で排除した **毎トークン `993 KB`（248,320 語彙）の全ロジット転送** が復活してしまい、実用チャット速度が再び `~22 tok/s` へ逆戻りしてしまいます。

---

## 2. 数式と設計

### 2.1 反復ペナルティの標準変換式

出現済みトークン $i \in [0, V)$ の生成履歴内カウントを $c_i \ge 1$ とするとき、語彙ロジット $z_i$ へ次の順序（`repetition_penalty` → `frequency_penalty` + `presence_penalty`）でインプレース補正を適用します。

$$
z_i' = \begin{cases}
z_i / r & (z_i > 0) \\
z_i \cdot r & (z_i \le 0)
\end{cases}
\quad (r = \text{repetition\_penalty} > 0)
$$

$$
z_i'' = z_i' - \alpha_{\text{freq}} \cdot c_i - \alpha_{\text{pres}} \cdot \mathbb{1}[c_i > 0]
$$

- **適用対象**: OpenAI API / vLLM / Qwen4 公式仕様に準拠し、**現ターンの生成済み出力トークン** のみをカウントします（システムプロンプトやツール定義 JSON のキー名を罰して構造を壊す副作用を防止）。
- **ゼロオーバーヘッド不変条件**: `presence == 0 && frequency == 0 && repetition == 1.0` の既定時はカーネル呼び出し・転送を一切行いません。

### 2.2 疎ペア $O(U)$ GPU カーネル `apply_logit_penalties.comp`

出現済みの一意トークン数 $U$ は通常数十〜数百個（最大でも生成トークン数）に過ぎません。そこで `lmHead` 実行直後、`argmaxRows` / `topKRows` 実行直前に、`(tokenId, baseCount)` の `uvec2` ペア配列（計 $8U$ バイト、永続スクラッチ `.logitPenaltyPairs` へ 1 回転送）だけを GPU へ渡し、$\lceil U / 256 \rceil$ Workgroup の軽量インプレースカーネルを実行します。

- ダウンロード量は変わらず **`4 B`（Greedy）または `168 B`（Top-K=20）** のまま。
- `temperature == 0`（Greedy）でも `argmaxRows` 直前に補正が入るため、決定論的生成の反復ループも確実に抑止できます。

### 2.3 MTP 投機的デコード検証バッチ（`K + 1` 行）との厳密整合

MTP 検証バッチ `verifyBatch = [t_0, d_1, \dots, d_K]` の各行 $r \in [0, K]$ は、それぞれ **直前ドラフトトークン $d_1, \dots, d_r$ が既に生成された後の分布** を表します。もし全行へ同一の `baseCount` を適用すると、単発デコードと確率分布がズレて Leviathan 棄却サンプリングの理論保証が崩れます。

そこで `TokenSampler.buildPenaltyPairs` で `baseCounts` に加えて「ドラフトのみに出現する新規トークン」を `baseCount = 0` で含め、PushConstants の `rowAdded0 / rowAdded1`（最大 8 トークン）に $[d_1, \dots, d_K]$ を格納します。カーネルは各スレッド `(idx, row)` で：

$$
c_{\text{row}}(\text{tok}) = \text{baseCount}(\text{tok}) + \sum_{j=0}^{\text{row}-1} \mathbb{1}[\text{rowAdded}[j] == \text{tok}]
$$

をその場で算出してからロジットを補正するため、**1 ディスパッチのまま全検証行が単発デコードと 100% 厳密一致**します（`Qwen4MTPDrafter.proposeDevice` 側でも各ドラフトステップで仮想カウントを加算）。

---

## 3. 実測パフォーマンス（クリーン Release・2× RTX 5060 Ti 16 GB・`amatsubame serve`）

`Qwen4-35B-A3B-UD-Q4_K_M`（`--kv-precision f16 --speculative --draft-tokens 2`、非思考モード `temperature=0.7, top_p=0.8, top_k=20`, `max_tokens=160` 実コード生成プロンプト）での実測比較：

| 条件 | 生成 tok | TTFT | Decode 速度 | ペナルティ OFF 比 |
| --- | ---: | ---: | ---: | ---: |
| `penalty = OFF` (`pres=0, freq=0, rep=1`) | 160 | `32.0 ms` | **`90.86 tok/s`** | 基準 |
| **`presence_penalty = 1.5`**（Qwen4 非思考公式推奨） | 160 | `31.0 ms` | **`95.10 tok/s`** | **劣化なし（104.7%）** |
| **3 種全有効**（`pres=1.5, freq=0.2, rep=1.1`） | 160 | `16.0 ms` | **`88.48 tok/s`** | **劣化ほぼゼロ（97.4%）** |

---

## 4. API / Studio UI 連携とテスト

- **OpenAI API**: `/v1/chat/completions`（`ChatCompletionRequest`）および `/v1/responses`（`ResponsesRequest` → 透過変換）で `presence_penalty` / `frequency_penalty` / `repetition_penalty` を受理。
- **設定永続化・後方互換**: `DefaultSamplingSettings`（`~/.amatsubame/config.json`）に 3 項目を追加し、旧設定 JSON からの後方互換デコードをサポート。
- **Studio UI**: サイドバーの「推論パラメータ」に 3 入力欄を追加し、内蔵プリセット「高速・即答（思考なし・公式推奨）」へ Qwen4 公式推奨値 `presence_penalty: 1.5` を設定。
- **テスト**:
  - `VulkanQwen4ParityTests.testApplyLogitPenaltiesAndTopKParity`（実語彙 248,320・単一行 & MTP 4 行バッチ・Vulkan Validation Layer エラー 0 件）
  - `SpeculativeDecodingTests.repetitionPenaltiesParityWithSpeculativeSession`（境界バリデーション・数式検証・`Qwen4SpeculativeSession` vs 通常 `generate` の完全一致）
  - `OpenAIServerTests.testRepetitionPenaltiesAPIAndSettingsWiring`（Chat/Responses API・旧 `config.json` 後方互換・WebUI 検証）
