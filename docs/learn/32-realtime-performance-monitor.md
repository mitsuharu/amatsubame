# 32. リアルタイムパフォーマンスモニター（GPU / CPU / MoE キャッシュ / PCIe DMA 可視化）

`Qwen4-35B-A3B` のような大規模 MoE モデルをコンシューマ GPU（例: 12 GB VRAM）＋ システム RAM のハイブリッド構成で動かす場合、**「今どのリソースがボトルネックになっているか」**をリアルタイムに観察できると、オフロード設定や KV 精度チューニングの効果が一目で分かります。

本ドキュメントでは、`amatsubame Studio` の **モニター** タブと `GET /api/monitor` の設計を解説します。

---

## 1. 推論中のライブメトリクス取得（In-Flight Telemetry）

従来の `GET /api/metrics` は 1 リクエストの生成完了後にのみ統計値を更新していました。
PR #35 では `Qwen4ChatEngine` の生成ループ内で次の状態を 1 トークンごとに軽量更新（`NSLock` 保護、オーバーヘッド < 100 ns）することで、チャット・OpenCode・`dsh` などどのクライアントからの推論であっても **生成中にリアルタイム速度を可視化** できるようにしました。

| フィールド | 意味 |
| --- | --- |
| `current_phase` | `"idle"` / `"prefill"`（プロンプト処理中）/ `"decode"`（トークン生成中） |
| `live_decode_tokens_per_sec` | 現在進行中リクエストの瞬時デコード速度（tok/s） |
| `last_prefill_tokens_per_sec` | 直近プロンプト処理速度（`prompt_tokens / (ttft_ms / 1000)`） |
| `peak_decode_tokens_per_sec` | 起動以降の最高デコード速度 |
| `recent_requests` | 直近 20 件のリクエスト履歴（Prompt / Output / TTFT / Prefill / Decode / 終了理由） |

---

## 2. 推論性能を落とさないハードウェア監視（`SystemTelemetryCollector`）

GPU や CPU の監視自体が推論の足を引っ張らないよう、次の工夫を入れています。

1. **0.8 秒 TTL キャッシュ**: 複数のブラウザタブから同時ポーリングされても、`/proc/stat`・`/proc/meminfo`・`nvidia-smi` の呼び出しは最大 1 回/秒程度に抑えます。
2. **GPU の一括取得**では `nvidia-smi --query-gpu=index,name,utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw,power.limit --format=csv,noheader,nounits` の全行を読みます。同名のカードを区別するため、`/api/monitor` の `hardware.gpus` と `history[].gpus` は GPU 番号で対応付けます。従来の `hardware.gpu` は先頭のカードです。取得できない項目は欠損として扱います。

   CPU フォールバックの発生頻度は累計回数の差を単調時計の経過秒数で割ります。GPU 別ではなくモデル単位の統計です。初回、履歴クリア、モデル変更、カウンター減少時には差分を出しません。
3. **PCIe DMA 瞬時帯域の算出**: `MonitorHistoryRecorder` が `OffloadStats.bytesTransferredToVRAM` の前回サンプルとの差分を時間差 `dt` で割り、`MB/s` の転送スパイク（ウォームアップ期のホットエキスパート読み込みなど）を時系列グラフ化します。

---

## 3. モニター画面の読み方（チューニングのヒント）

- **MoE キャッシュヒット率が低く、CPU 使用率が高い**: `--offload-slabs` を増やすか、数ターン会話して `hybrid-warmup` スラブが温まるのを待つと Decode tok/s が伸びます。
- **初回ターンのみ PCIe DMA 帯域が跳ね上がり、2 ターン目以降は 0 MB/s になる**: `hybrid-warmup` がホットエキスパートを VRAM スラブに定着させ、以降は PCIe 転送なしで推論できている理想状態です。
- **長文会話で KV キャッシュ容量が急増する**: 「エンジン・API / ハーネス」タブから `KV キャッシュ精度` を `f16` や `q8` へ切り替えて再読み込みするとメモリ消費を 1/2〜1/4 に圧縮できます。
