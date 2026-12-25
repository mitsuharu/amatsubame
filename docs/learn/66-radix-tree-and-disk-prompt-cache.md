# 66. マルチセッション圧縮 Radix Tree＋ディスク永続 Prompt Caching（Phase 11-3 / PR #115）

## 1. 背景：単一ライブキャッシュの限界

PR #78 で導入した従来の `Qwen4PromptCache` は、VRAM 上に単一の `activeCache`（＋同一ブランチ内の軽量 GDN/PLE チェックポイント）のみを保持していた。そのため、実用エージェント運用で以下の 2 つの課題が残っていた：

1. **複数セッション並列・交互接続での全滅**: Agent A（例: Codex CLI・system A）と Agent B（例: Studio / 別ターミナル・system B）が交互にリクエストを送ると、相手セッションのコミットで自分の VRAM KV と履歴が上書きされ、毎回コールド Prefill（`2,000〜2,600 ms`）を払い直していた。
2. **サーバー再起動・アプリ再起動後の揮発**: `amatsubame serve` / `amatsubame app` を再起動すると RAM 上のチェックポイントがすべて失われ、長文システムプロンプトや継続会話の初回ターンが毎回コールド実行になっていた。

## 2. Qwen4 ハイブリッド構造ならではの自己完結フルスナップショット

Qwen4-35B-A3B は 40 層のうち **30 層が固定サイズの GatedDeltaNet SSM**、**Full Attention はわずか 10 層** というハイブリッド構造を持つ。このため `f16` KV 利用時、2,300〜2,800 トークン地点における **全状態の自己完結スナップショット（`Qwen4FullPrefixSnapshot`）** は極めてコンパクトである：

- 30 層 GatedDeltaNet SSM + Layer 1 PLE: 約 `63 MiB`
- 10 層 Full Attention `f16` KV + Lightning Indexer Raw Keys: 約 `60〜65 MiB`
- **合計**: 1 ノードあたり **約 `125 MiB`**（1 GiB RAM 予算で約 8 本の 2.5K 級セッションを同時常駐可能）

さらに因果的 Attention の性質上、ターン末尾 `N` トークン地点で **1 回だけ** GPU KV を生バイト（`FP16` / `FP32` 無変換）でダウンロードすれば、途中の `systemBoundary` や `preGenerationBoundary`（`C < N`）の KV は **先頭 `C` トークン分の O(1) `Data` スライス** と Prefill 中に採取済みの `Qwen4StepStateSnapshot` を結合するだけで構築でき、追加 GPU ダウンロードはゼロで済む。

## 3. 4 階層ルックアップと圧縮 Radix Tree + ゼロ依存バイナリ永続化

```mermaid
flowchart TD
    Req["リクエスト promptTokens"] --> L0{"VRAM ライブ完全一致?"}
    L0 -- Yes --> Live["Tier 0: live_exact (0 ms)"]
    L0 -- No --> Cmp["同一ブランチ軽量 CP 長 vs Radix Tree 最長一致長"]
    Cmp -- "同一ブランチ >= Radix" --> CP["Tier 1: checkpoint_rollback (~2 ms)"]
    Cmp -- "Radix が長い" --> RCheck{"RAM に fullSnapshot あり?"}
    RCheck -- Yes --> RAM["Tier 2: radix_ram_hit (~172 ms / 12-15x)"]
    RCheck -- No --> DCheck{"ディスクに .kvsnap あり?"}
    DCheck -- Yes --> Disk["Tier 3: disk_hit (~516 ms / 3-4x, RAM 昇格)"]
    DCheck -- No --> Miss["Tier 4: miss (通常 Prefill)"]
```

- **圧縮 Radix Tree（`RadixPrefixNode`）**: 複数セッション・複数ブランチの共通トークン列をエッジ圧縮木として保持。RAM 上限（既定 `1 GiB`）超過時は未ピン留め最古ノードの `fullSnapshot` のみを解放し、`diskKey` を残して Tier 3 へシームレス降格させる。
- **ディスク永続ストア（`PromptCacheDiskStore`）**:
  - 既定保存先: `~/.amatsubame/prompt-cache/`（`AMATSUBAME_PROMPT_CACHE_DIR` で変更、`AMATSUBAME_DISABLE_DISK_PROMPT_CACHE=1` で無効化、既定上限 `4 GiB`）。
  - 起動時は軽量 `index.json` からのみ Radix Tree 骨格を復元（重い `.kvsnap` はヒット時に遅延ロード）。
  - バイナリ形式 `AMPC0001`＋末尾 64-bit FNV-1a チェックサム＋`.tmp` からのアトミック置換により、強制終了や部分破損時も自動破棄・安全フォールバックを保証。
  - モデル ID・層数・次元・Expert 数・KV 精度・ページサイズを織り込んだ 128-bit `modelFingerprint` により、異モデル・異量子化・異 KV 精度間の誤ヒットを完全に隔離。
  - 書込はバックグラウンド直列 `DispatchQueue` で非同期実行するため、推論リクエスト完了レイテンシへの加算はゼロ。

## 4. 実機ベンチマーク結果（2× RTX 5060 Ti・`Qwen4-35B-A3B`・`f16` KV・スパース境界 `2,048` 跨ぎ）

完全別システムプロンプトを持つ Agent A（約 2,330 tok）と Agent B（約 2,810 tok）を交互に実行し、さらにサーバープロセスを強制終了・再起動して計測した結果（全条件クリーン Release、`exactMatch=True` でコールド出力と 100% 完全一致）：

| シナリオ | 総入力 tok | 再利用 tok（割合） | TTFT | コールド比 |
| --- | ---: | ---: | ---: | ---: |
| Agent A Turn 1（コールド） | 2,331 | 0 (`0.0%`) | `2,031 ms` | 1.00× |
| Agent B Turn 1（コールド） | 2,810 | 0 (`0.0%`) | `2,594 ms` | 1.00× |
| **Agent A Turn 2（B から切替復帰・`radix_ram_hit`）** | 2,366 | **2,346 (`99.2%`)** | **`172 ms`** | **11.8× 高速** |
| **Agent B Turn 2（A から切替復帰・`radix_ram_hit`）** | 2,846 | **2,825 (`99.3%`)** | **`172 ms`** | **15.1× 高速** |
| **Agent A Turn 3（サーバー再起動後・`disk_hit`）** | 2,403 | **2,364 (`98.4%`)** | **`516 ms`** | **3.78× 高速** *(コールド `1,953 ms` と出力 100% 一致)* |
| **Agent B Turn 3（サーバー再起動後・`disk_hit`）** | 2,883 | **2,861 (`99.2%`)** | **`859 ms`** | **3.02× 高速** |
