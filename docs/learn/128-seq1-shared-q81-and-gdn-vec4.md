# 128. `1× IQ2` Decode 残余 40 `quantize_q8_1` 完全撤廃（Wave 1 並列融合）＆ `GatedDeltaNet` 128-bit `vec4` 化（Phase 28-4）

Phase 28-4 では、Decode（`seq = 1`）および MTP 検証（`seq = 2..4`）に残っていた 2 つの構造オーバーヘッドを解消しました。

1. **`1× UD-IQ2_M` Decode で最後に残っていた 40 回の `quantize_q8_1`＋40 バリアを撤廃（`41 → 1` 回/tok）**: `tryFusedSharedGateUpQ81Dp4a` の起動下限を `rows * (outFeatures / 32) >= 16` へ引き下げ、`rCount == 1` 経路へ Gate/Up 重みの同時先発行（MLP 2 倍化）を実装。
2. **`GatedDeltaNet` 再帰ステップの 128-bit `vec4` 化＋`subgroupShuffle` ゼロ SMEM 化**: `gated_deltanet_step_vec4.comp`（通常 / `_snap` の 2 SPIR-V）を新設し、状態読込・書込・スナップショット書込命令数を 1/4（`LDG.E.128` / `STG.E.128`）、共有メモリ使用量を **8.5 KiB → 1.7 KiB（-80.5%）**、Decode バリア回数を **4 → 3 回** へ削減。

---

## 1. なぜ `16 WG` の `seq = 1` Shared Expert `Q8_1` 融合が Wave 1 で高速化するのか

`Qwen4-35B-A3B` の Shared Expert（`outFeatures = 512`）は `512 / 32 = 16` 個の `Q8_1` ブロックで構成されます。従来は単体起動時の SM 飽和を想定し `rows * (outFeatures / 32) >= 32` で `seq = 1` を抑止していたため、`1× UD-IQ2_M` Decode では毎層（40 層）次の 2 段階＋フル GPU バリアが発生していました。

$$
\underbrace{\texttt{linear\_q5\_k\_dp4a\_gate\_up}[512\times 2048]}_{\text{128 WG}}
\;\xrightarrow{\text{フルバリア}}\;
\underbrace{\texttt{quantize\_q8\_1}[1\times 512]}_{\text{40 回/tok}}
\;\xrightarrow{\text{フルバリア}}\;
\underbrace{\texttt{linear\_q6\_k\_dp4a}[2048\times 512]}_{\text{Shared Down}}
$$

しかし `forwardIndirectMoEDecode` の Wave 1 では、Router＋SharedGate 融合カーネル **`linear_f32_vec4_dual`（257 WG = 1,028 ワープ）** と Shared Expert Gate+Up が **バリアなしで完全並列実行** されます。

- したがって `linear_q5_k_shared_gate_up_q81_dp4a` の 16 WG（256 ワープ）は単独で 20 SM を遊休させるのではなく、`257 + 16 = 273 WG` として 36 SM 全体へ隙間なくスケジュールされます。
- さらに `rCount == 1` 経路で Gate と Up の重みロードを同時先発行したことで、Wave 1 の裏側で完結しつつ **40 回の `quantize_q8_1` ディスパッチと 40 回のフルバリア** を完全撤廃しました（モデル全体での `quantize_q8_1` は初回入力 1 回のみ：`41 → 1`）。
- 副次効果として、`seq = 1` と `seq = 2..4`（MTP）が完全に同一の `shared_gate_up_q81_dp4a` 経路を通るため、数値整合性も向上しました。

---

## 2. `gated_deltanet_step_vec4.comp`: 16 k-グループ × 8 `dv4` レーン配置

従来の `gated_deltanet_step.comp`（`headKDim == 128`）は、1 Workgroup（128 スレッド = 4 ワープ）を「4 k-グループ（各 32 k 行）× 32 スカラー `dv` レーン」に割り当てており、スレッドあたり 32 回のスカラー `LDG.E.32` と 32 回のスカラー `STG.E.32`（`CAPTURE_SNAPSHOTS` 時はさらに 96 回の `STG.E.32`）を発行し、さらに `qBatch[4][128]` / `kBatch[4][128]` 等の共有メモリ **8.5 KiB** と追加 `barrier()` 1 回を消費していました。

`gated_deltanet_step_vec4.comp` では、同じ 128 スレッド（1 WG = `32 dv` 列 = `8 vec4` 列）を次のように再配置します。

- **各ワープ（32 レーン）** = `4` 個の連続 k-サブグループ（各 8 行）× `8` 個の連続 `dv4` レーン（各 1 `vec4` = 4 連続 `dv`）。
- 1 スレッドの保持要素数は `8 vec4 = 32 float` で据え置きつつ、1 回のロード／ストアが **128-bit `vec4`（8 レーン × 16 B = 128 B キャッシュライン完全コアレス）** となるため、メモリアクセス命令数が正確に **1/4** になります。
- ワープ内 4 サブグループの k 方向リダクションは `subgroupShuffleXor(v, 16u)` → `subgroupShuffleXor(v, 8u)` の 2 命令で共有メモリゼロ完結し、ワープ間のみ `shared vec4 sWarpKv[4][8]`（512 B）を使用します。
- 各ワープが担当する `k = warpId * 32 .. warpId * 32 + 31` の正規化済み $Q, K$ は **同一ワープ内の 32 レーンのレジスタにそのまま存在** するため、`subgroupShuffle(kLane, kBaseLane + j)`（$j = 0 \dots 7$）で直接取得でき、`qBatch` / `kBatch`（4 KiB）と正規化直後の `barrier()` を完全撤廃できます。

---

## 3. 実測結果（Windows・RTX 5060 Ti 16 GB・Release ビルド・`f16` KV・診断環境変数解除）

| 指標 | 変更前（Phase 28-2 / 28-3） | 変更後（Phase 28-4） | 変化 |
| --- | ---: | ---: | ---: |
| **`1× UD-IQ2_M` `tg64 @ d=64`** | `106.33 tok/s` (`592.50 ms`) | **`107.19 tok/s`** (`587.72 ms`, **`9.33 ms/tok`**) | **単機初の 107 tok/s 突破・590 ms 切り!!** |
| **`1× UD-IQ2_M` `tg128 @ d=64`** | `104.25 tok/s` | **`104.56–105.53 tok/s`** (`9.48 ms/tok`) | **+1.28 tok/s（初の 105 超!!）** |
| **`1× UD-IQ2_M` `seq = 1` GPU 合計** | `10.07 ms`（`quantize_q8_1` 41 回） | **`9.90–9.91 ms`**（`quantize_q8_1` **1 回**） | **初の 10.0 ms 切り（-0.17 ms/tok）・-40 バリア** |
| **`1× UD-IQ2_M` `pp64` / `pp2048`** | `1,325.3` / `2,635.1 tok/s` | **`1,335.22`** (`47.93 ms`) / **`2,636.17 tok/s`** (`776.88 ms`) | **単機 Prefill 過去最速更新** |
| **`2× UD-Q4_K_M` `pp64` / `pp2048`** | `1,014.5` / `4,304.8 tok/s` | **`1,020.01`** (`62.74 ms`, 131.0%) / **`4,329.06 tok/s`** (`473.08 ms`, 187.1%) | **2× Prefill 過去最速更新** |
| **`gated_deltanet_step_vec4` SMEM / バリア** | `8.5 KiB` / `4` バリア / `32 LDG + 32 STG` | **`1.7 KiB`（-80.5%）/ `3` バリア / `8 LDG.128 + 8 STG.128`** | **メモリアクセス命令数 1/4・全スナップショット CPU 一致（`< 1e-4`）** |
