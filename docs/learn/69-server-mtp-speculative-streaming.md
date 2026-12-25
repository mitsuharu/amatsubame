# 69. サーバー／Studio MTP 投機的デコード・ストリーミングと疎 Leviathan 棄却サンプリング（`PR #119`）

## 1. 背景と課題

PR #116 で MTP 検証バッチ（`seq = 2..4`）を最適化して `bench` で **`130.94 tok/s`** を達成し、PR #118 で実用チャット（`temperature = 0.6`）を **`22.44 → 78.93 tok/s`** へ引き上げました。しかし、サーバー推論経路にはまだ 2 つのギャップが残っていました。

1. **サーバー／Studio への未接続**: CLI `amatsubame serve --speculative --draft-tokens K` および Studio WebUI の「MTP 投機的デコード」設定は `AppSettings.engine` に保存されるだけで、`Qwen4ChatEngine`（`InferenceEngine.swift`）では一切参照されていませんでした。
2. **確率的サンプリング（`temperature > 0`）での MTP ボトルネック**: 従来の `Qwen4MTPDrafter.proposeDevice` と `Qwen4Model.generateSpeculative` は Greedy 時のみ GPU `argmaxRows`（`4 B/行`）を使い、`temperature > 0` ではドラフト $K$ 回＋検証 $K+1$ 回の計 $2K+1$ 回（`draft=3` で **7 回**）にわたって全語彙ロジット（`993 KB × 7 = 6.95 MB`）を毎回ダウンロードし、CPU 上で全語彙分布配列を生成していました。

---

## 2. 設計と数式

### 2.1 GPU 2 段階 Top-K による $O(K)$ 疎 Leviathan 棄却サンプリング

Leviathan et al. の投機的デコード棄却サンプリングでは、ドラフト分布 $q$ から提案されたトークン $x$ をターゲット分布 $p$ に対して次式で受理／棄却します。

$$
\text{accept}(x) = \min\!\left(1, \frac{p(x)}{q(x)}\right)
$$

棄却された場合の補正トークンは正規化残差分布からサンプリングされます。

$$
r(j) = \frac{\max(0,\, p(j) - q(j))}{\sum_{v} \max(0,\, p(v) - q(v))}
$$

ここで重要な数学的性質は、任意の語彙 $j \notin \operatorname{supp}(p)$ に対して $p(j) = 0$ より $\max(0, p(j) - q(j)) = 0$ が成り立つため、**残差分布の台は必ずターゲット上位候補の部分集合 $\operatorname{supp}(r) \subseteq \operatorname{supp}(p)$ に収まる**ことです。

- **ドラフト（`Qwen4MTPModule.forwardDevice`）**: `topKRequest` 指定時に GPU `topKRows`（`K=20` で `168 B/行`）を実行し、`TokenSampler.filteredSparseDistribution` で疎分布 $q$（最大 $K$ 件）を生成。
- **検証バッチ（`Qwen4Model.forwardDetailedInternal`）**: `K+1` 行すべてを 1 回の `topKRows`（`4 × 168 B = 672 B`）で回収。
- **疎検証（`SpeculativeVerifier.verifySparse`）**: `targetSparse` の $K$ 件のみを走査して残差 $r$ を構築し、`tokenId` 昇順で累積和を引くことで、**全語彙配列確保ゼロ（`6.95 MB → 1.18 KB`）かつ密分布版 `SpeculativeVerifier.verify` と 100% ビット一致**を実現します。

### 2.2 `Qwen4SpeculativeSession` によるマルチターン Prompt Cache・途中停止の厳密整合

サーバーのストリーミング推論では、バッチ検証で最大 $K+1$ トークンが一括確定する途中に以下が発生し得ます。

- EOS / `<|im_end|>`（`stopIds`）の検出
- ユーザー指定の `stop` 文字列一致
- `max_tokens` 到達
- SSE クライアント切断による途中キャンセル（`onEvent == false`）

`Qwen4SpeculativeSession`（`SpeculativeDecoder.swift`）では、`step(..., onEmittedToken:)` 内で 1 トークンずつストリームへ送出し、停止位置 `stopIdx`（$0 \le \text{stopIdx} \le \text{acceptedDraftCount} \le K$）が確定した直後に次の不変条件を厳密に保ちます。

1. **メインキャッシュ**: `baseProcessed + stopIdx + 1` へ O(1) GPU スナップショット巻き戻し（`stepSnapshots[stopIdx]`）。`processedTokenHistory` へは `verifyBatch[0...stopIdx]` のみを追記。
2. **MTP KV キャッシュ**: `commitAcceptedDevice(acceptedCount: stopIdx, draftedCount: k, ...)` により常に `mtpCache.processedTokens == mainCache.processedTokens - 1` を維持（`k == 0` の末尾単発ステップでも 1 ステップ補完）。
3. **1 行隠れ状態退避（`32 KB`）**: `batchHyperView` から `keepIdx` 行目のみを GPU 上でコピーして保持し、次ターンで Prompt Cache が `live_exact` ヒットした場合は前ターン末尾の `(h_{R-1}, suffixTokens[0])` を MTP へ接続して全履歴 KV を引き継ぎます。

### 2.3 モデル再ロード不要のライブ ON/OFF 切替

`Qwen4Model` は重みロード時に `mtp.*` テンソルを自動的に読み込んでいるため、`Qwen4ChatEngine` へ `speculativeSettingsProvider`（`settingsStore.current().engine` を参照）を注入しました。これにより Studio WebUI で「MTP 投機的デコード」や「ドラフトトークン数」を変更して保存するだけで、**33 GB のモデルを再ロードせず次のメッセージから即座に ON/OFF・ドラフト数を切り替え**られます。

---

## 3. 実測パフォーマンス（2× RTX 5060 Ti 16 GB・`f16` KV・クリーン Release）

`amatsubame serve`（`/v1/chat/completions`・診断用環境変数すべて解除・同一サーバー上で `/api/settings` ライブ切替）での実測結果です。

| ワークロード / 条件 | 通常 Decode (`OFF`) | MTP `draft=2` | MTP `draft=3` | 備考 |
| --- | ---: | ---: | ---: | --- |
| **Swift コード生成（Greedy, 160 tok）** | `67.37 tok/s` (`14.84 ms`) | **`100.76–102.78 tok/s`** (`9.73 ms`, **+52.6%**) | **`100.76–101.79 tok/s`** (`9.82 ms`, **+51.1%**) | 160 tok すべて **100% 文字完全一致** |
| **Swift コード生成（`temp=0.6, top_k=20`, 160 tok）** | `78.29 tok/s` (`12.77 ms`) | **`92.50 tok/s`** (`10.81 ms`, **+18.2%**) | **`96.89–98.82 tok/s`** (`10.12 ms`, **+26.2%**) | PR #118 以前 `22.44 tok/s` 比 **4.40×!!**（Greedy MTP の 97.1%） |
| **英語解説（`temp=0.6, top_k=20`, 128 tok）** | `~77 tok/s` | `77.44 tok/s` *(Greedy)* | `67.73 tok/s` | エントロピー中程度（`draft=2` が均衡圏） |
| **日本語自由解説（`temp=0.6, top_k=20`, 128 tok）** | **`77.39–78.88 tok/s`** | `63.00–78.88 tok/s` | `62.50 tok/s` | 多義な日本語散文は受諾率が下がりやすいため通常経路が高速 |
| *(参照)* `amatsubame bench` MTP `draft=3`（`pp64/tg64`） | `81.57–83.84 tok/s` | `119.58 tok/s` | **`130.69 tok/s`** (`7.65 ms/tok`, 受諾 92.0%) | 回帰なし |

### 運用上の使い分けガイド
- **コーディング・エージェント（`dsh` / Codex / OpenCode / Cline）・JSON／構造化出力**: 受諾率が高く、`--speculative --draft-tokens 2` または `3` で **`96–103 tok/s`（10 ms/tok 切り）** へ大幅加速します。
- **創造的な日本語散文チャット**: 受諾率が損益分岐（`~60%`）を下回りやすいため、既定の `speculative = false`（PR #118 で既に **`77–79 tok/s`**）のまま使うのが最適です。Studio 設定から再ロードなしでいつでも切り替えられます。
