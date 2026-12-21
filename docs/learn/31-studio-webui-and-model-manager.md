# 31. Studio Web アプリ UI・動的モデル管理・Hugging Face ダウンロード基盤

ローカル LLM 推論エンジンを日常的に使いやすくするためには、CLI の操作性や LAN 上の OpenAI 互換 API サーバー機能を損なわずに、**「起動したらすぐブラウザからモデルを探してダウンロードし、パラメータを調整して読み込み・チャット・エージェント連携（DeepSeek ハーネス）まで完結できる体験」** が不可欠です。

本ドキュメントでは、外部フロントエンドビルドツールや CDN に一切依存せずに Swift 標準ライブラリと `FoundationNetworking` だけで実現した `amatsubame Studio` の設計を解説します。

---

## 1. モデル未指定での待機起動（Standby Mode）と動的差し替え

従来の `amatsubame serve` は起動時に `<model-path>` を必須引数としており、モデルを変更するにはプロセスを再起動する必要がありました。

PR #32 では `OpenAIRouter` と推論エンジンの間に `ModelSessionManager` を挟むことで、**モデル未読み込みの待機状態（`status: "idle"`）での即時起動**と、実行中の安全なモデル切り替えを実現しています。

```
クライアント（Browser Studio UI / dsh / OpenAI SDK / 他 PC）
   │
   ▼
OpenAIRouter
   ├── /v1/chat/completions  ──► ModelSessionManager (ChatInferenceBackend 準拠)
   │                               ├── status == "ready"   ──► Qwen4ChatEngine
   │                               └── status == "idle"    ──► HTTP 503（待機中案内）
   ├── /api/models/load      ──► バックグラウンドスレッドで非同期ロード
   ├── /api/models/unload    ──► activeBackend = nil（VRAM / RAM 即時解放）
   └── /api/models/download  ──► HuggingFaceTransport 経由でレジューム対応ダウンロード
```

### 12 GB VRAM GPU で重要な「解放先行ロード」

RTX 4070（12 GB VRAM）などのコンシューマ GPU では、旧モデルの VRAM アリーナや常駐重みを保持したまま新モデルを読み込むと即座に VRAM 不足（OOM）になります。
`ModelSessionManager.loadModel` では、新モデルのローダーを起動する**直前に** `activeBackend = nil` を代入して旧 `Qwen4ChatEngine` / `VulkanBackend` / `OffloadManager` の参照カウントを 0 に落とし、VRAM スラブを完全に解放してから新モデルを確保する設計にしています。

---

## 2. Hugging Face GGUF 検索・分割シャード一括ダウンロード

`Qwen4-35B-A3B-UD-Q4_K_M` のような大規模モデルは `-00001-of-00002.gguf` / `-00002-of-00002.gguf` と複数シャードに分割されて配布されます。

1. **シャード自動グルーピング（`HuggingFacePathHelper.groupFiles`）**
   - リポジトリツリー（`/api/models/<repo>/tree/main?recursive=true`）から `.gguf` ファイルを抽出し、サブディレクトリ名または `-00001-of-00002` 接尾辞を除いたベース名で自動グループ化します。
   - UI からは 1 回のクリックで必要な全シャードを同一フォルダへまとめてダウンロードできます。
2. **HTTP `Range` による途中再開とアトミック配置**
   - ダウンロード中は `<filename>.gguf.part` に逐次書き込み、中断後に再実行した場合は既存バイト数から `Range: bytes=<offset>-` で再開を試みます。
   - 完了時のみ `.gguf` へリネームするため、破損した途中ファイルがローカルモデル一覧に誤検出されません。
3. **セキュリティ検証**
   - `repoId`（`<owner>/<name>` のみ許可）、`remotePath`、`folderName` のすべてでパストラバーサル（`..` や絶対パス、NUL バイト）を拒否します。
4. **テスト容易性（`HuggingFaceTransport` プロトコル）**
   - ネットワーク通信を `HuggingFaceTransport` プロトコルで抽象化し、ユニットテストでは `MockHFTransport` へ差し替えることで、外部サービスに依存しない決定論的かつ高速な CI を維持しています。

---

## 3. 設定の永続化（`~/.amatsubame/config.json`）と LAN 共有

- 探索ディレクトリ（`models_dirs`）、ダウンロード先（`download_dir`）、エンジン設定（`backend`, `miss_strategy`, `offload_slabs`, `kv_precision`, `kv_page_size`, `speculative`, `draft_tokens`）、既定サンプリングパラメータを `~/.amatsubame/config.json` に保存します。
- `amatsubame app`（`amatsubame serve --open` のショートカット）でブラウザを自動起動でき、他 PC から OpenAI 互換 API を使いたい場合は `amatsubame serve --host 0.0.0.0` を指定すると、UI 上にも LAN IP アドレス一覧とそのまま使える `dsh` YAML 設定が表示されます。
