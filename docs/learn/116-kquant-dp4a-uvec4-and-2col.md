# 116. `Q4_K` / `Q5_K` `dp4a` 128-bit `uvec4` ＆ 2 列/ワープ最適化（Phase 25-4）

## 概要

Phase 25-3 完了後の実測プロファイルでは、`1× UD-IQ2_M` Decode および `2× UD-Q4_K_M` MTP 投機検証の双方で、大行列向け非間接 K-Quant `dp4a` カーネルが最大ボトルネックになっていました。

- **`1× UD-IQ2_M` Decode**: `linear_q4_k_dp4a[12288×2048]`（30 回・`1.26 ms`）＋`linear_q5_k_dp4a[248320×2048]`（`lm_head`・`0.82 ms`）= **`2.08 ms/tok`**
- **`2× UD-Q4_K_M` MTP `draft=3`**: GPU 1 のオンザフライ量子化ドラフト `lm_head` `linear_q4_k_dp4a[248320×2048]`（3 回・**`2.10 ms`**）

従来の `linear_q4_k_dp4a` / `linear_q5_k_dp4a` は 1 列/ワープ（4 列/WG）かつ 32-bit スカラーロード（`wU32[]`）だったため、各スーパーブロックの 16 バイトヘッダを 4 回のスカラー `LDG.E.32` で読み、入力 `xQ8` も列ごとに毎回読み直していました。

Phase 25-4 では `Q4_K`（`144 B = 9 × 16 B`）と `Q5_K`（`176 B = 11 × 16 B`）がともに **16 バイトの厳密倍数** である特性を活かした Wave32 2 列/ワープ・128-bit `uvec4` カーネル `linear_kquant_dp4a_2col.comp`（`linear_q4_k_dp4a_2col.spv` / `linear_q5_k_dp4a_2col.spv`、全 334 SPIR-V）を導入しました。

---

## 1. 設計：`uvec4` 128-bit ロード＋2 列/ワープ `xQ8` 共有

1. **8 出力列/WG（4 ワープ × 2 列/ワープ）**:
   - `xQ8` 入力を 2 列（`col0`, `col1`）間で再利用し、入力ロード回数と WG 起動数を半減（`[12288×2048]` は `3,072 → 1,536 WG`、`[248320×2048]` は `62,080 → 31,040 WG`）。
   - 分岐レスの `wRowVec4_1 = wRowVec4_0 + (hasCol1 ? rowWeightVec4 : 0u)` により、末尾奇数行でも安全に 2 列分のロードを一括先発行します。
2. **真の 128-bit `LDG.E.128` ヘッダ／量子化ロード**:
   - `Q4_K`: 16 バイトヘッダを **1 回のユニフォーム `uvec4 h = wU4[bv]`**（旧 4 回の `LDG.E.32` から 1/4 化）で読み込み、`qs`（128 B = `8 uvec4`）を 4 レーン組（`laneQuad = laneId >> 2`）で 8 回のコアレス `LDG.E.128` として取得。
   - `Q5_K`: ヘッダ 1 `uvec4`＋`qh` 2 `uvec4`＋`ql` 8 `uvec4` を 2 列分一括先発行。
3. **適用ゲート**:
   - `VulkanBackend.swift`（`linear`）および `VulkanIndirectMoE.swift`（`tryLinearPreQuantizedQ81`）で `(1...4).contains(rows) && outFeatures >= 1024 && byteOffset.isMultiple(of: 16) && device.supportsWave32` のときに自動選択し、非 16B オフセットや非 Wave32 環境では既存の 1 列 `linear_q4_k_dp4a` / `linear_q5_k_dp4a` へ安全にフォールバックします。

---

## 2. 実機 A/B 検証：`uvec4` 128-bit vs 16 レーン `subgroupShuffle` ヘッダ共有

Phase 25-4 の実装過程で、次の 2 設計を RTX 5060 Ti 実機で直接 A/B 比較しました。

| 指標 | 旧 1 列 `dp4a` | **採用: 2 列 `uvec4` 128-bit（Step A）** | 不採用: 2 列 `wU32` + 16 レーン `subgroupShuffle`（Step B） |
| --- | ---: | ---: | ---: |
| `1× IQ2` `[12288×2048]`（30 回） | `1.26 ms` | **`1.20 ms` (-4.8%)** | `1.22 ms` |
| `2× Q4` MTP ドラフト `lm_head`（3 回） | `2.10 ms` | **`2.03 ms` (`0.68 ms/回`, 94.0% GDDR7 BW)** | `2.03 ms` |
| `1× IQ2` `d=2048 tg64` | `92.13 tok/s` | **`92.52 tok/s`**（`680.9 ms`） | `90.82 tok/s` |
| `1× IQ2` `MTP d=3` | `21.08 ms/verify` | **`20.83 ms/verify` (`116.31 tok/s`)** | `21.48 ms/verify` |
| `2× Q4` `MTP d=3` | `20.14 ms/verify` | **`20.03 ms/verify`** | `20.04 ms/verify` |

**知見**: 16 レーン一括ヘッダ読込＋2 ブロックアンロール（Step B）は 2 ブロックあたり 16 回の `subgroupShuffle` 命令が Blackwell のワープパイプラインを直列化するため、L1 ユニフォームブロードキャストでゼロ `SHFL` に収まる `uvec4` 128-bit 版（Step A）がすべての項目で優位でした。

---

## 実機ベンチマーク結果（クリーン Release・`f16` KV）

| 構成・指標（`f16` KV） | Phase 25-3（変更前） | **Phase 25-4（本 PR）** | 到達水準 |
| --- | ---: | ---: | ---: |
| **1× `UD-IQ2_M` `tg128 @ d=64`（定常）** | `99.18 tok/s` *(tg64)* | **`99.29 tok/s`** (`10.07 ms/tok`) | **単機 16 GB で 100 tok/s 肉薄・過去最高!!** |
| **1× `UD-IQ2_M` `pp2048` / `d=2048 tg64`** | `801.4 ms` / `92.13 tok/s` | **`799.15 ms` (`2,562.7 tok/s`)** / **`92.52 tok/s`** | **800 ms 切り＆長文 Decode 過去最高!!** |
| **1× `UD-IQ2_M` `MTP d=3`** | `21.08 ms/verify` | **`20.83 ms/verify`**（**`116.31 tok/s`**） | **単機 16 GB で 116 tok/s・過去最高!!** |
| **2× `UD-Q4_K_M` `MTP d=3` ドラフト `lm_head`** | `2.10 ms` (3 回) | **`2.03 ms` (`0.68 ms/回`, 421 GB/s = 94.0% BW)** | **`20.03 ms/verify` 達成!!** |

---

## テストと検証

- [Phase25KQuantDp4aVec4Tests.swift](../../Tests/AmatsubameVulkanTests/Phase25KQuantDp4aVec4Tests.swift):
  - `Q4_K` / `Q5_K` の `rows = 1, 3, 4`、奇数末尾列 `outFeatures = 1025`、`inFeatures = 512 / 768`、16B 整列（`0, 16`）および非 16B フォールバック（`4`）の CPU 参照一致
- RTX 5060 Ti 実機で `AMATSUBAME_VULKAN_VALIDATION=1` を有効にしてエラー 0 を確認済み。
