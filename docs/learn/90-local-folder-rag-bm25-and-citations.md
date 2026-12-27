# 90. 外部依存ゼロの軽量ローカル RAG（BM25・日本語バイグラム・増分索引・引用カード）

Phase 19-3 では、ユーザーが手元のドキュメントやソースコードフォルダをそのままチャットへ参照させられる **軽量ローカルフォルダ RAG（Retrieval-Augmented Generation）** を、外部データベースや埋め込みモデルに依存しない純 Swift 実装で `AmatsubameServer` と Studio WebUI に統合しました。

---

## 1. なぜ「純 Swift Okapi BM25 + バイグラム」か

ローカル LLM 環境でベクトル DB や専用 Embedding モデルを追加すると、VRAM / RAM の消費・初期ダウンロード・ネイティブ依存の複雑さが一気に跳ね上がります。一方で技術文書・メモ・ソースコード検索では、語彙一致ベースの **Okapi BM25** が極めて軽量（数ミリ秒・メモリ数 MB）かつ高精度に機能します。

### トークナイザ設計（`LocalRAGTokenizer`）

1. **英語・コード識別子**: `camelCase`（`VulkanBackend` → `vulkanbackend`, `vulkan`, `backend`）および `snake_case`（`state_arena_pool` → `state_arena_pool`, `state`, `arena`, `pool`）の両方を索引化します。
2. **日本語・CJK**: 形態素解析辞書を持たず、ひらがな・カタカナ・漢字・ハングルの連続列から **重なり合う文字バイグラム**（例: `状態バッファ` → `状態`, `態バ`, `バッ`, `ッフ`, `ファ`）を抽出します。未知の固有名詞や新語にも強く、外部依存ゼロで日英混在文書を横断検索できます。

---

## 2. Okapi BM25（BM25+ 非負 IDF）スコアリング

文書（チャンク）総数を $N$、語 $t$ を含むチャンク数を $df(t)$、チャンク $d$ 内の出現回数を $tf(t, d)$、チャンク長を $|d|$、平均長を $\text{avgdl}$ とすると、各チャンクのスコアは次式で計算されます（$k_1 = 1.5,\ b = 0.75$）。

$$
\text{IDF}(t) = \ln\!\left(\frac{N - df(t) + 0.5}{df(t) + 0.5} + 1\right)
$$

$$
\text{Score}(q, d) = \sum_{t \in q} \text{IDF}(t) \cdot (1 + \ln tf_q(t)) \cdot \frac{tf(t, d) \cdot (k_1 + 1)}{tf(t, d) + k_1 \left(1 - b + b \cdot \frac{|d|}{\text{avgdl}}\right)}
$$

- $+1$ を加えた非負 IDF を使うことで、ローカルフォルダに 1〜3 ファイルしか入っていない小規模コーパスでも IDF が負にならず安定して順位付けできます。
- ファイル名・相対パス由来のトークンもチャンクへ軽く加点（重み 2）することで、ファイル名指定の質問（例: `roadmap.md の内容を教えて`）でも確実に上位へヒットします。

---

## 3. 増分キャッシュと安全性

- **増分 `mtime` + サイズキャッシュ**: 各ファイルの `(mtimeSec, byteSize, displayPath)` を記憶し、再インデックス時は変更・新規追加されたファイルのみを読み直します。
- **行番号付きオーバーラップ分割**: `maxChunkChars = 1000`・`chunkOverlapLines = 4` で分割し、各チャンクに 1-based の `start_line..end_line` を保持します。
- **安全性フィルタ**: `.git` / `node_modules` / `.build` / 隠しファイル・バイナリ（先頭 4 KiB の NUL バイト検知）・サイズ上限超過ファイル・**シンボリックリンク経由のルート外パストラバーサル**をすべて自動で除外します。

---

## 4. API と Studio UI 統合

| エンドポイント | 役割 |
| --- | --- |
| `GET /api/rag/status` | 現在の有効状態・登録フォルダ・ファイル数・チャンク数・警告を取得 |
| `GET / POST /api/rag/settings` | `enabled` / `folders` / `top_k` / `max_context_chars` を更新し `~/.amatsubame/config.json` へ永続化＋即時増分インデックス |
| `POST /api/rag/reindex` | 手動で増分再インデックスを実行 |
| `POST /api/rag/search` | BM25 検索テスト（`{ "query": "...", "top_k": 4 }`） |
| `POST /v1/chat/completions` | `use_rag` 未指定時は設定に従い `<local_context>` をシステムプロンプトへ自動注入（`use_rag: false` で個別無効化可）。応答 JSON および SSE 最終チャンクへ構造化 `citations` 配列を付与 |

Studio チャット画面のサイドバーには **「ローカル RAG（フォルダ検索）」** パネルを追加し、フォルダ追加・有効化トグル・Top-K/文字数調整・BM25 検索テストをその場で行え、モデル応答下部には折りたたみ式の **「ローカル参照元（N 件）」** 引用カード（ファイルパス・行番号・スコア・抜粋）を表示・セッション保存します。
