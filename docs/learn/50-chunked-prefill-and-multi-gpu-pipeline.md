# 50. 長文チャンク Prefill（`chunkSize = 256`）とマルチ GPU チャンクパイプライン並列（PR #76）

PR #76 では、`Qwen4Model` の長文 Prefill を **256 トークン単位のチャンク分割実行**（`Qwen4Model.defaultPrefillChunkSize = 256`）へ拡張しました。
これにより、**O(1) の定数ピーク VRAM**（`seq=2048` での OOM 解消）・**全チャンクでの CoopMat 32×64×32 維持**・**マルチ GPU 間の非同期パイプライン並列** の 3 つを同時に達成しています。

---

## 1. なぜ `chunkSize = 256` が 3 重のスイートスポットになるのか

1. **CoopMat 32×64×32 MoE グルーピング上限との完全一致**:
   - `moe_group_tiles_32.comp` は共有メモリを Vulkan 最小保証（16 KiB）内に収めるため `sSortedSlots[2048]`（`totalSlots <= 2048`）を上限としています。
   - `Qwen4-35B-A3B` は `topK = 8` なので、$256 \times 8 = 2048$ が **100% 上限ぴったり** になります。従来の非分割 Prefill では `seq=768`（`6144` スロット）で `dp4a_id` へフォールバックして `570.5 tok/s` まで落ち込んでいましたが、256 チャンク化により全チャンクで CoopMat 32×64×32 経路を維持できます。
2. **O(1) 定数スクラッチ VRAM による長文 OOM 解消**:
   - 非分割で `seq=2048` を流すと中間テンソル（`hiddenStates`、`qGate`、MoE `2048×8` スロット出力等）が一気に数 GiB 膨張し 16 GB GPU で `VK_ERROR_OUT_OF_DEVICE_MEMORY` を起こしていました。
   - 256 トークンごとに中間チャンクでは `finalMixer`・`lmHead`・`argmaxRows` をスキップ（`skipOutputHead = true`）し、直後に `outputBackend.kickPendingWork()` で非同期投入してコマンドスロットを切り替えることで、完了スロットの `.storage` バッファを即座にプール回収します。
3. **マルチ GPU パイプライン並列（`GPU 0` と `GPU 1` の同時実行）**:
   - 256 トークン分のステージ間転送 `[256, 8192]` FP32 は **`8 MiB`** であり、`VulkanDevice` のダブルバッファ済みスロット別ステージング上限（`16 MiB/slot`）に収まります。
   - そのため、中間チャンク $c$ の末尾で GPU 1 が `kickPendingWork()` を呼んでスロット $c \bmod 2$ を非同期投入した瞬間、**CPU は GPU 1 の完了を待たずに次チャンク $c + 1$ を GPU 0 で即座に実行**できます。
   - $N$ チャンクの総 Prefill 時間は、直列実行 $N(T_0 + T_1)$ からパイプライン並列 $T_0 + (N - 1)\max(T_0, T_1) + T_1$ へ近づき、チャンク数が増えるほどスループットが劇的に上昇します。

$$
\text{Speedup}(N) \approx \frac{N(T_0 + T_1)}{T_0 + (N - 1)\max(T_0, T_1) + T_1}
\xrightarrow{N \to \infty} \frac{T_0 + T_1}{\max(T_0, T_1)} \le 2\times
$$

---

## 2. ハイブリッド状態と MTP 投機的デコードの厳密整合

チャンク境界を跨いでも非分割 Prefill と数学的に同一の出力・キャッシュ状態になるよう、すべての状態遷移を検証しています。

- **Sparse Attention (`LayerKVCache` / `AttentionDeviceKVBox`)**: 各チャンクで `pastLen` を加算しつつ K/V 追記・Partial RoPE オフセット・Causal Mask を適用。
- **GatedDeltaNet (`GatedDeltaNetState` / `DeltaNetDeviceStateBox`)**: `conv1d` 履歴と SSM 再帰状態 $S$ をそのまま引き継ぎ。
- **Engram / PLE (`PLEState` / `PLEDeviceStateBox`)**: N-gram ハッシュの直前トークン履歴（`previousTokens`、EOS セグメント境界リセット含む）と `conv1d` 履歴を引き継ぎ。
- **MTP 投機的デコード (`generateSpeculative`)**: 中間チャンク $[s, e)$ では `(hidden[s..<e], prompt[(s+1)...e])`、最終チャンクでは `(hidden[s..<P-1], prompt[(s+1)..<P])` を `Qwen4MTPDrafter.warmUpChunkDevice` へ逐次供給し、巨大な全プロンプト `hiddenStates` を VRAM に溜めずに MTP KV キャッシュを完全一致でウォームアップします。
- **ステートレス安全ガード**: `cache == nil` で呼ばれた場合は状態を引き継げないためチャンク分割を自動スキップします。

---

## 3. 実測結果（Windows / 2× RTX 5060 Ti 16 GB・Release クリーン計測）

`unsloth/Qwen4-35B-A3B-GGUF`（`UD-Q4_K_M`、`GPU 0 (0..<22 層, 10.90 GiB) + GPU 1 (22..<40 層, 10.81 GiB)`、診断用環境変数すべて解除、GPU 0 `2872 MHz`・GPU 1 `1522 MHz`）：

| 条件 | PR #74〜#75（非分割） | PR #76（256 チャンク＋パイプライン並列） | 変化 |
| --- | ---: | ---: | --- |
| Prefill `768/16` (`f16` KV) | `570.51 tok/s` (`1346.2 ms`) | **`905.01 tok/s`** (`848.6 ms`) | **+58.6%（1.59×）** |
| Prefill `1920/16` (`f16` KV) | OOM（未完走） | **`1,042.27 tok/s`** (`1842.1 ms`) / Decode **`53.37 tok/s`**（Split-K GPU 常駐） | **OOM 解消・1,000 tok/s 突破** |
| Prefill `2048/16` (`f16` KV) | `VK_ERROR_OUT_OF_DEVICE_MEMORY` | **`1,173.16 tok/s`** peak（2 回平均 **`1,168.77 tok/s`**, `1745.7 ms`） | **OOM 解消・1,170 tok/s 突破**（複数回完全ビット一致） |
| Prefill `256/8` (`f32` KV) | `701.4–744.4 tok/s` | `702.58 tok/s` (`364.4 ms`) | 退行なし（生成列 100% ビット一致） |

> **副次的な重要発見（次期最優先課題）**:
> `1920/16`（合計 `1936 <= indexerBudget(2048)`）では GPU 常駐 Split-K FlashDecoding により **`53.37 tok/s`** を維持した一方、`2048/16` では Decode 1 トークン目（`2049 > 2048`）で `Qwen4SparseAttention` が GPU KV キャッシュをホスト CPU へ移行するため `7.93 tok/s`（`126 ms/tok`）へ急落することを確認しました。次期 PR で `> 2048` の長文 Attention / Lightning Indexer を GPU 完結化することで、`4K〜32K+` の超長文 Decode でも **`50〜65 tok/s`** を維持できるようになります。
