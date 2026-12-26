# 81. GPU ゼロ初期化（`vkCmdFillBuffer`）・256-Expert MoE チャンク粒度検証・細長 `Q8_0` CoopMat32 解放（Phase 16-3）

本稿では、2× RTX 5060 Ti 16 GB における中〜長文 Prefill（`pp64` / `pp256` / `pp2048` / `pp4096`）のプロファイル深掘りで判明した **3 つのボトルネックと 1 つの重要な反証実験（128 マイクロチャンク分割の MoE 帯域トレードオフ）** を解説します。

---

## 1. 反証実験：なぜ 256-Expert Sparse MoE では `128` マイクロチャンク分割が `256` 単一チャンクより遅くなるか

当初の仮説では、2× GPU 連続層パイプライン（GPU 0: `0..<22` 層、GPU 1: `22..<40` 層）において `pp256`（1 チャンク）や `pp512`（2 チャンク）を `c = 128` のマイクロチャンクへ細分化すれば、2 枚の GPU のパイプライン充填・排出バブルが半減して高速化できると考えていました。

しかし 2× RTX 5060 Ti 実機でクリーン A/B 計測を行ったところ、明確な逆転が観測されました。

| 入力長（2× RTX 5060 Ti・`f16` KV） | `c = 128` 分割 | `c = 256` 既定（変更前） | 物理的な理由 |
| --- | ---: | ---: | --- |
| `pp128`（単一 `128` チャンク参考値） | `154.10 ms` (`830.6 tok/s`) | — | `128` tok だけで `256` tok（`202.8 ms`）の **76% の時間** を消費 |
| `pp256` | `208.93 ms` (`1,225.3 tok/s`) | **`202.80 ms` (`1,262.2 tok/s`)** | `128 × 2` 分割で MoE 重み読込が倍増しパイプライン利得を上回る |
| `pp512` | `355.18 ms` (`1,441.5 tok/s`) | ~`275 ms` (~`1,860 tok/s`) | `128 × 4` 分割で GDDR7 帯域消費が大幅に増加 |

### 数理的理由（Coupon Collector 問題と MoE タイル粒度）

`Qwen4-35B-A3B` は **総数 $E = 256$ エキスパートから各トークンごとに $k = 8$ 個を選択** します。一様近似でも $c$ トークンチャンク内で少なくとも 1 回選ばれるエキスパート数の期待値は次式になります。

$$
\mathbb{E}[E_{\text{active}}(c)] \approx E \left(1 - \left(1 - \frac{k}{E}\right)^c\right)
$$

- $c = 128$ の時点ですでに $128 \times 8 = 1,024$ スロットが割り当てられ、$256 \times (1 - (248/256)^{128}) \approx \mathbf{251.7\text{ 個}}$（**全 256 エキスパートの 98% 以上**）が活性化します。
- しかも 1 エキスパートあたりの平均トークン数は $1024 / 256 = 4 \le 32$ 行であるため、`CoopMat32`（`32×64×32` タイル）では **`c = 128` でも `c = 256`（平均 8 行 $\le 32$ 行）でも、ほぼ全 256 エキスパートの重み（約 16 GiB）を 1 チャンクごとに丸ごと 1 回 GDDR7 からストリーム** します（`128 → 256` でトークン数が 2 倍になっても所要時間が `154.1 → 202.8 ms` [`+48.7 ms`] しか増えないのはこのためです）。

したがってチャンク長は `defaultPrefillChunkSize = 256` を維持するのが L2 キャッシュ（32 MiB）と GDDR7 重み再利用の双方で最適解となります。

---

## 2. 真のボトルネック①：初回 Prefill 毎に発生していた `65.9 MiB` ゼロ配列 PCIe アップロードとステージング溢れ停止

`AMATSUBAME_PROFILE=1` の詳細カウンタを精査したところ、ウォーム実行の `pp64`・`pp256` 双方で驚くべき数値が記録されていました。

- **変更前 `pp256`（`total = 204.3 ms`, うち CPU 側 `tGDN = 176.3 ms`!!）**:
  - GPU 0: `uploadKB = 38,785.0 KB`（`37.9 MiB`）, `submits = 2, waits = 2`
  - GPU 1: `uploadKB = 36,064.0 KB`（`35.2 MiB`）, `submits = 2, waits = 2`

### 原因の特定

新規 `Qwen4Cache` を作成するたび（`bench` の各計測ランや新規チャットセッションの Turn 1 Prefill）：
1. `model.makeCache()` が 30 層の `GatedDeltaNetState`（各層 `recurrentState [32, 128, 128]` = `2,048 KiB` + `convHistory [8192, 3]` = `96 KiB`）と Layer 1 `PLEState`（`192 KiB`）の **計 `65.9 MiB` の `[Float](repeating: 0, ...)` を CPU ヒープ上に毎回確保・ゼロ埋め** していました。
2. さらに初回 `forward` 中に `DeltaNetDeviceStateBox.getOrCreate` がその **オールゼロ配列 `65.9 MiB` を `uploadFloat32` でホストステージングバッファ経由で VRAM へ PCIe 転送** していました。
3. `VulkanDevice` のアップロードステージングは `32 MiB`（ダブルバッファの 1 スロットあたり **`16 MiB`**）であるため、7 層の GDN（`7 × 2.09 MiB = 14.6 MiB`）を記録するたびに **Prefill 記録の真っ最中にステージングスロット溢れが発生** し、特に GPU 1（`AsyncStageHandoffBackend` の `pendingPreSubmitHook` 設定中）の第 32 層で **`flushBatchLocked()` が発火して GPU 0 完了待ち＋GPU 1 途中フラッシュ待機（CPU `tGDN = 176.3 ms` 停止）** を引き起こしていました。

### 解決策：遅延ゼロ保持 ＋ `vkCmdFillBuffer` デバイス直接ゼロ初期化

1. **`GatedDeltaNetState` / `PLEState` の遅延ゼロ実体化**:
   - 初期状態および `reset()` 直後は内部ストレージを `nil`（`isConvHistoryZero == true`, `isRecurrentStateZero == true`）で保持し、ホスト側から読み出しまたは変更（`_modify` サブスクリプトを含む）された時のみ実配列を確保する構造へ刷新しました（ホスト RSS も約 `69 MiB` 削減）。
2. **`ComputeBackend.clearBuffer` / `VulkanDevice.clearBuffer`（`vkCmdFillBuffer`）**:
   - `DeltaNetDeviceStateBox` / `PLEDeviceStateBox` の `getOrCreate` およびゼロ状態からの `restoreAllFromHost` では、`uploadFloat32` を使わず **`vkCmdFillBuffer(..., 0)`** をバッチコマンドバッファへ直接記録します。
   - Transfer 書込ハザード（`dirtyWriteBuffers` + `hasPendingTransferWrite = true`）を既存パイプラインバリア機構へ統合したことで、**PCIe 転送 `0 B`・ステージング消費 `0 B`・途中フラッシュ `0 回`** で全 30 層の VRAM 状態がゼロ初期化されます。

結果として `pp256` の `uploadKB` は **GPU 0: `38,785 → 2,049 KB`（Layer 1 PLE 埋め込みのみ）・GPU 1: `36,064 → 8,192 KB`（ステージ間転送のみ、状態アップロード `0 KB`・`submits=1, waits=1`）** へ激減し、CPU 側 `tGDN` 記録時間も **`176.3 ms → 6.2 ms`（-96.5%）** へ解消しました。

---

## 3. 真のボトルネック②：単一チャンク先行 `kickPendingWork()` と `rows >= 128` 高 `K` 細長 `Q8_0` `CoopMat32` 解放

1. **単一チャンク Prefill の Layer 0 先行 `kickPendingWork()` 拡張**:
   - 従来の `seqLen <= 128` 限定を `!hasInFlightPreviousChunk && !skipOutputHead && idx > 0 && seqLen > 4` へ一般化し、前段チャンクが飛行中でない単一チャンク `pp256` でも Layer 0 の GPU 実行を Layer 1 のホスト PLE gather と後続 39 層の CPU コマンド記録の裏へオーバーラップさせました。
2. **`rows >= 128` 高 `K` 細長 `Q8_0` 射影の `CoopMat32` 解放と SM 占有率境界の切り分け**:
   - GatedDeltaNet 30 層の `inProjBAFused [64 × 2048]`（`Q8_0`、重みわずか `136 KiB`）は、`rows = 256` でも `tileCount32 = (256/32) * (64/32) = 16 < 32` であったため `CoopMat32` から弾かれ、**重みの 15 倍大きい入力 `[256 × 2048]`（`2.0 MiB`）に対する `quantize_q8_1` 30 回（`4.19 ms`/チャンク、`pp2048` で `~33.5 ms`）＋ `dp4a` 30 回** が毎チャンク発生していました。
   - 一方、`rows = 64`（`pp64`）の `hc_down_inject [260 × 8192]`（`18` WG）まで `CoopMat32` へ入れると、36 SM の RTX 5060 Ti で **半数の 18 SM が 256 K 反復にわたり遊休して実効メモリ帯域が半減** することも実機 A/B（`108.7 ms` vs 1,040 WG `dp4a` 維持時の **`96.97 ms`**）で確認できました。
   - そこで `tileCount32 >= 32 || (rows >= 128 && tileCount32 >= 16 && inFeatures >= 2048)` を採用し、`pp256` 以上のチャンクから `quantize_q8_1` を **完全ゼロ回** に一掃しつつ、`pp64` の 36 SM 全稼働を両立しました。

---

## 4. クリーン実測結果（Windows・2× / 1× RTX 5060 Ti 16 GB・Release・`f16` KV）

| 条件 | 変更前（PR #142） | **変更後（Phase 16-3）** | 改善幅 / `llama.cpp` Vulkan 比 |
| --- | ---: | ---: | --- |
| **2× GPU `pp64`** | `607.5–623.2 tok/s` (`102.7 ms`) | **`660.03 tok/s` peak (`96.97 ms`)** | **100 ms 切り達成（+5.9%・`llama.cpp` 比 84.8%）** |
| **2× GPU `pp256`** | `1,248.8–1,262.2 tok/s` (`202.8 ms`) | **`1,361.2–1,374.7 tok/s` (`186.2 ms`)** | **+8.9% 高速（`-16.6 ms`）** |
| **2× GPU `pp2048`** | `1,980.7 tok/s` (`1,034.0 ms`) | **`2,171.0–2,187.0 tok/s` (`936.5 ms`)** | **+10.4% 高速（`-97.5 ms`・`llama.cpp` 比 94.5%!!）** |
| **2× GPU `pp4096`** | `2,018.7 tok/s` (`2,029.0 ms`) | **`2,190.4 tok/s` peak (`1,869.9 ms`)** | **+8.5% 高速（`llama.cpp` `2,070.5` 比 105.8% 逆転!!）** |
| **1× GPU 16 GB `pp256` / `pp2048`** | `903.8` / `976.3 tok/s` | **`912.0` (`280.7 ms`) / `990.7 tok/s` (`2,067 ms`)** | **単機記録更新（`llama.cpp` 比 5.44× / 2.90×）** |
| **2× GPU ホスト RSS / 初回 Upload** | `23,013 MiB` / `74,849 KB` | **`22,934 MiB` (`-79 MiB`) / `10,241 KB` (`-86.3%`)** | **GDN/PLE ゼロ状態 PCIe 転送 0 KB・`quantize_q8_1` 0 回** |
