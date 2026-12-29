# 117. MoE `dp4a` 128-bit `uvec4` 先発行 & 2-Load コアレス `Q6_K` 2-Col GEMV（Phase 26-1）

## 1. 背景とプロファイル所見

Phase 25 完了時点の実機 `AMATSUBAME_GPU_TIMING=1` 計測から、Decode / MTP における主要な残余ボトルネックが 2 箇所特定されました。

1. **MoE `gate_up_q81_dp4a` / `down_reduce_dp4a` の 32-bit 直列ロード**:
   - `Q4_K`（144 B = `9 × 16 B`）・`Q5_K`（176 B = `11 × 16 B`）の MoE カーネルは依然 `uint wU32[]` でヘッダ 4 ワードを 32-bit 4 命令に分けて読み込み、さらに `for (uint c = 0u; c < 2u; ++c)` ループで `Gate[0] → Up[0] → Gate[1] → Up[1]` の DRAM 読込が直列化していました。
2. **低量子化 `1× UD-IQ2_M` の `linear_q6_k_dp4a[2048×4096]`（30 層 = `0.72 ms`）**:
   - `Q6_K`（210 B / スーパーブロック）の 1 列/ワープ版では 1 レーンあたり 7 回の非整列スカラー読込（`d`, `scA`, `scB`, `ql`, `qh`）が発生し、実効帯域が 286 GB/s（GDDR7 理論値 448 GB/s の 64%）に留まっていました。

---

## 2. 実装した最適化と設計意図

### 2.1 `linear_moe_gate_up_q81_dp4a` / `linear_moe_down_reduce_dp4a` の 128-bit `uvec4` ＆ 4 方向一括先発行

- `FORMAT_Q4_K` / `FORMAT_Q5_K` の重み SSBO を `uvec4 wU4[]` / `uvec4 wUpU4[]` へ切り替え、先頭 16 B ヘッダ `(dm, s0, s1, s2)` と `qh`/`ql` を 128-bit `LDG.E.128` ロードへ統合しました（Swift 側 `directGateUpQ81FormatName` で `byteOffset % 16 == 0 && expertStride % 16 == 0` を保証し、非 16 B 時は標準 `dp4a_id` へフォールバック）。
- `gate_up_q81_dp4a` では `c = 0, 1` ループを展開し、`Gate[0]`, `Up[0]`, `Gate[1]`, `Up[1]` の全重みロードを `dp4a` 計算の前に同時発行して DRAM レイテンシを重ね合わせました（`IQ4_XS` にも 4 方向先発行を適用）。
- **実機 A/B からの教訓（`down_reduce` の `numBlocks == 2` 展開）**:
  - `down_reduce_dp4a`（`local_size = 32×8 = 256`）で `b = 0` と `b = 1` の 4 スーパーブロックを同時先発行するとライブレジスタが急増して占有率が落ち、`Q5_K` が `0.41 → 0.45 ms` へ微増しました。そのため `down_reduce` は 1 ブロックずつ `col0` / `col1` のみ並列先発行するクリーンな `uvec4` ループを採用しています。

### 2.2 `linear_q6_k_dp4a_2col` の 2-Load コアレス `subgroupShuffle`

- `Q6_K` の 1 スーパーブロック（210 B）は最大 54 個の `uint32` ワードに収まるため、Wave32 の 32 レーンが **`w0 = wU32[ws + laneId]`（32 ワード = 128 B）と `w1 = wU32[ws + 32 + laneId]`（21〜22 ワード = 84〜88 B）のわずか 2 回の完全コアレス読込** で全体を一括取得します。
- さらに `ql` の局所バイトオフセット `halfIdx * 64 + sub * 32 + lWord * 4` は恒等的に `laneId * 4` と一致するため、**`ql` は自レーンの `w0` にそのまま存在** します。`bOff > 0` 時の境界跨ぎ合成は `subgroupShuffle` を全 32 レーンが一様に実行してから `laneId < 31` で選択することで、NVIDIA Blackwell のアクティブレーンマスクによるレーン 31 欠落を防止しています。
- 末尾バッファ越境を防ぐため、`w1Lim = ((213 + bOff) >> 2) - 32` で有効ワード数のみを読み込みます。

---

## 3. クリーン Release 実測結果（RTX 5060 Ti 16 GB・`f16` KV・出力 100% 一致）

| 構成 / 指標 | Phase 25-4 時点 | Phase 26-1 適用後 | 変化 / 備考 |
| --- | ---: | ---: | --- |
| **`2× UD-Q4_K_M` `tg64 @ d=64`** | `91.65–93.95 tok/s` | **`94.26 tok/s`** (`10.61 ms/tok`) | **自己最高更新（`llama.cpp` CUDA `94.39` の 99.86%・Vulkan 比 111.4%）** |
| **`2× UD-Q4_K_M` `d=2048 tg64`** | `88.82 tok/s` | **`90.66 tok/s`** (`11.03 ms/tok`) | **+2.1%（初の 2K 長文 90 tok/s 突破・Vulkan 比 138.9%）** |
| **`2× UD-Q4_K_M` `MTP d=3`** | `20.03 ms/verify` | **`19.86 ms/verify`** (`695.19 ms / 35`) | **初の 20 ms/verify 切り** |
| **`1× UD-IQ2_M` `d=2048 tg64`** | `92.52 tok/s` | **`92.71 tok/s`** (`10.79 ms/tok`) | **自己最高更新** |
| `linear_q6_k_dp4a_2col[2048×4096]` | `0.72 ms` (30) | **`0.66 ms` (30)** | **-8.3%（`1× IQ2` GPU sum `11.40 → 11.21 ms`）** |
| `linear_q4_k_moe_gate_up_q81_dp4a` | `0.41 / 0.55 ms` | **`0.37 / 0.50 ms`** | **-9.1〜-9.8%** |

> **副次的なプロファイル知見（Prefill MoE タイル分析）**: Phase 26-1 調査時に全 40 層の MoE タイル数を実測したところ、`IQ4_XS`（0..7 層）の 1 層あたり時間が `Q4_K`（8..18 層）より大きい主因はカーネルではなく「前半層のユニーク Expert 数が 1.28× 多いこと」、および全 40 層で `count <= 4` の小タイルが 45〜75% を占めることにあると判明しました。この知見は次の Phase 26-2（`rCount` 適応ハイブリッド分割＋`Q6_K` `TILE_M64`）へ直接接続します。
