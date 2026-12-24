# 63. mmap ページキャッシュ先行ウォームアップ（Linux `madvise` / Windows `PrefetchVirtualMemory`）

Phase 10-3 では、単 GPU ハイブリッドオフロード構成でモデルをロードした直後に、**オフロード対象層（`R..<L` および MTP）の MoE Expert テンソルだけを OS ネイティブの先読み API で非同期にページキャッシュへ温める仕組み**を実装しました。

---

## 1. 背景と設計方針

32.76 GiB の分割 GGUF（`Qwen4-35B-A3B-UD-Q4_K_M`）を `mmap` / Win32 `MapViewOfFile` で開くと、モデルロード自体は高速（1× GPU で `2.3〜3.5 s`）になりますが、ロード時に読まれるのは **VRAM 常駐層（`0..<R`）と非 Expert 重みだけ** です。

そのため、OS 起動直後などページキャッシュが空（コールド）の状態で初回推論を行うと、オフロード対象層（`R..<40`、約 11〜15 GiB）の MoE Expert へアクセスするたびにランダムな 4 KB ハードページフォルトが発生し、初回応答や初回トークン生成が大きく低下します（Ubuntu RTX 4070 実測でも `run 1` が `27–28 tok/s`、`run 2` が `33–36 tok/s` と明確な差が観測されていました）。

ただし、ファイル全体へ無差別に先読みを発行すると次の問題が起きます。

1. **11 GiB の Engram（PLE）テーブル**（ランダム参照）や **VRAM 常駐済みの前方層（`0..<R`）** まで RAM へ引き込んでページキャッシュを圧迫してしまう。
2. **小容量 RAM 環境（16〜32 GB RAM）** でスワップを誘発してしまう。
3. **ロード処理と I/O 競合** したり、**モデルアンロード中に `munmap` / `UnmapViewOfFile` と競合（UAF）** したりする危険がある。

---

## 2. 実装アーキテクチャ

### 2.1 クロスプラットフォーム範囲指定先読み（`MappedFile.swift`）

`MappedFile` へバイト範囲指定の `advise(_:offset:length:)`、近接範囲結合 `coalesceRanges(_:maxGapBytes:)`、およびチャンク分割先読み `prefetchRanges(_:chunkBytes:maxGapBytes:isCancelled:)` を追加しました。

- **Linux / macOS**: `offset` をシステムページサイズ（`sysconf(_SC_PAGESIZE)` / `getpagesize()`）へ切り下げアラインし、`madvise(alignedPtr, alignedLen, MADV_WILLNEED)` を発行します。
- **Windows**: `WIN32_MEMORY_RANGE_ENTRY` を組み立て、Win32 API `PrefetchVirtualMemory(GetCurrentProcess(), 1, &entry, 0)` を発行します（カーネルによる大クラスタ非同期 NVMe 先読み＋Standby ページの PTE 展開）。
- **近接範囲結合（`maxGapBytes = 2 MiB`）＋ `16 MiB` チャンク分割**: 同一ファイル内で連続する後方層 `R..<40` の Expert テンソル群を少数の大領域へ結合してから `16 MiB` 単位で発行し、チャンク境界で推論中一時停止／キャンセルフラグを確認します（PR #107 で `64 MiB → 16 MiB` へ細粒化し、推論開始時の応答性を高めました）。

### 2.2 対象テンソル限定と RAM 安全上限（`MmapPrefetchWarmup.swift`）

- **対象限定（`offloadedMoETensorNames`）**: `loadedLayers` のうち `mlp.isOffloaded == true` の層（および `mtp`）の `gate_up_proj` / `gate_proj` / `up_proj` / `down_proj` のみを層順で先読み対象とします。前方常駐層 `0..<R` と 11 GiB の Engram テーブルは対象外です。
- **物理 RAM 50% 上限（`recommendedMaxPrefetchBytes`）**: `ProcessInfo.processInfo.physicalMemory / 2` を上限とし、64 GB RAM 環境では全オフロード層（11〜15 GiB）を先読みしつつ、16 GB RAM 環境では 8 GiB で安全に打ち切ります。
- **ゼロ UAF・ライフサイクル連動キャンセル & 推論中一時停止（`MmapPrefetchHandle`）**:
  - `Qwen4Model.init` の末尾（前方常駐層の VRAM ロード完了後）に低優先度 `.utility` キューで起動するため、ロード時間（`load_ms`）と I/O 競合しません。
  - バックグラウンドクロージャが `WeightStore` を強参照保持し、`Qwen4Model` が `MmapPrefetchHandle` を保持します。モデルアンロード時に `MmapPrefetchHandle.deinit` が `cancel()` を立て、進行中の `16 MiB` チャンク終了後に安全に完了してから `MappedFile.deinit` が走る構造のため Use-After-Free は起こりません。
  - **推論中一時停止＋アイドル猶予期間（PR #107）**: `Qwen4Model` の推論入口（`forwardDetailedInternal` / `forwardPrefillSuffix` / `generate` / `generateSpeculative`）で `beginInference()` / `defer { endInference() }` をネスト対応カウンタで囲み、推論中は `NSCondition` 上でバックグラウンド先読みを自動停止します。さらにロード直後および推論終了後は **`idleGraceSeconds = 250 ms`** の連続アイドルを確認してから次チャンクを発行するため、`bench` / `run` のロード直後コールド実行や連続デコードループ中のトークン間隙間でも NVMe I/O 競合を起こさず、Studio / `serve` の待機時間でのみ安全にページキャッシュを温めます。
  - A/B 比較やトラブルシュート用に `AMATSUBAME_DISABLE_MMAP_PREFETCH=1` で無効化できます。

---

## 3. 実測結果と PR #106 コールド NVMe 競合の教訓

### 3.1 Windows（1× RTX 5060 Ti 16 GB・Standby 温め済み）

既に 64 GB RAM 上の Windows Standby キャッシュが温まった状態での A/B 確認（`AMATSUBAME_DISABLE_MMAP_PREFETCH=1` vs 既定 ON）では、以下を確認しました。

| 条件 | `load_ms`（OFF → ON） | `pp64`（OFF → ON） | `tg64`（OFF → ON） |
| --- | ---: | ---: | ---: |
| 16 GB 自動・`warmup=0` | `3,571 → 3,533 ms` | `37.33 → 37.07 tok/s` | `51.98 → 51.83 tok/s` |
| 16 GB 自動・`warmup=1` | `3,536 ms` | `289.06 tok/s` | `51.78 tok/s` |
| 12 GB 相当（`11,500 MiB`）・`warmup=0` | `2,310 → 2,305 ms` | `37.98 → 37.67 tok/s` | `40.74 → 40.60 tok/s` |

- ロード時間・推論速度ともに **リグレッションゼロ**（バックグラウンド `.utility` キューで安全動作）。

### 3.2 Ubuntu 26.04 + RTX 4070 12 GB でのコールド初回 I/O 競合と対策（PR #106 → PR #107）

PR #106 の Ubuntu + RTX 4070 12 GB 実機計測では、モデルファイルが OS ページキャッシュに乗っていない完全コールド状態の `run 1` において、ロード直後に即座に始まった `madvise(MADV_WILLNEED)`（約 15 GiB の一括シーケンシャル先読み）と、直後に開始した推論のランダムページフォルトが同一 NVMe 上で正面衝突し、`load 13.8 s / tg64 5.27 tok/s` まで落ち込む現象が観測されました（キャッシュ温め後の `run 2` 以降は `load 1.22–1.29 s / tg64 36.49–39.82 tok/s` へ回復）。

この実測知見を踏まえ、PR #107 で **「推論中は `NSCondition` で即時一時停止＋`250 ms` アイドル猶予後に `16 MiB` チャンク単位で先読み開始／再開」** へ設計を強化しました。これにより：

- CLI 単発実行（`bench` / `run`）のようにロード直後にすぐ推論へ入るケースでは、先読みが発火せず推論側のディスクフォルト帯域を一切奪いません。
- 常駐サーバー（`serve` / `app` / Studio）のようにロード後に待機時間があるケースでは、`250 ms` 経過後にバックグラウンドでページキャッシュを温め、ユーザーが入力を送信した瞬間に自動で一時停止して応答終了後に残りチャンクを再開します。
