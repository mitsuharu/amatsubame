# 147. グループ化 MoE Prefill `Q4_K` / `Q5_K` `dp4a_2col` の 1 レジスタ完全コアレス `wU32` 読込と 1-LDG ヘッダシャッフル（Phase 33-3）

> **関連 PR**: PR #220（Phase 33-3）
> **対象ファイル**: `Shaders/glsl/linear_kquant_grouped_gate_up_dp4a_2col.comp`

---

## 1. 背景とプロファイル根拠

Phase 33-2（PR #219）完了後、Decode 側の `Q4_K` / `Q5_K` / `Q6_K` `dp4a_2col` は `-DBATCH4`（`_r4`）分離によって `1× UD-IQ2_M MTP d=3` が `115.96 tok/s` に到達し、主要 Decode GEMV は物理 GDDR7 帯域天井へさらに接近しました。

ここで、Phase 33-3 の当初候補であった **Hyper-Connections `H_down`（`[260×8192]`）の `Q8_1` 量子化＋`dp4a` 融合**（および `Q8_0` GEMV `1col_vec4_r4`）を実機 A/B 検証したところ、以下が判明しました。

1. **品質優先による `H_down` `Q8_1` 化の中止**:
   - `hc_stream_inject_rmsnorm` から `Q8_1` を同時出力して `H_down` を `dp4a` 化すると、`seq=4` で `0.94 → 0.85 ms` と速度面はわずかに改善したものの、`inFeatures = 2048` での `Q8_1` 8-bit 量子化誤差（`maxYErr = 0.11–0.13`）が Hyper-Connections の 4 ストリーム混合重みに蓄積し、`1× UD-IQ2_M`（6 トークン目で分岐）・`2× UD-Q4_K_M` MTP 双方で反復ループが発生しました。
   - **鉄則**: `HyperConnection` のストリーム混合射影 `H_down` は必ず **FP32 活性（`linear_q8_0_vec1_1col_vec4`）を維持**する。
2. **`linear_q8_0_2col_vec4` / `1col_vec4` の FP32 `r4` 化**:
   - `unpackI8x4 * d0` の事前スケーリングは `[2048×4096]` で `0.64 → 0.73 ms`（`+0.09 ms`）悪化し、FP32 `1col_vec4_r4` も `0.94 → 0.94 ms`（`0.00 ms`）だったため不採用としました。

そこで `2× UD-Q4_K_M` の Prefill（`pp64` / `pp256`）プロファイルを再点検すると、小タイル MoE グループ化カーネル `linear_kquant_grouped_gate_up_dp4a_2col.comp` が **`pp64` の 22.9%（GPU 0 + GPU 1 計 `14.38 ms`）・`pp256` 計 `16.91 ms`** を占める上位ホットスポットとして残っていました。

---

## 2. 問題構造: `uvec4` 読込によるライブ重みレジスタ圧迫

`linear_kquant_grouped_gate_up_dp4a_2col.comp` は 1 ワープ（32 レーン）で 2 出力列 × Gate/Up（計 4 射影）を同時に計算しつつ、`1 <= rCount <= 6` 行のトークンで重みを再利用します。

旧実装では `Q4_K`（36 `u32` = 9 `uvec4`）および `Q5_K`（44 `u32` = 11 `uvec4`）に対して、各レーンが 128-bit `uvec4` を 2〜3 本ずつ読み込んでから `pickComp()` で自分の 32-bit ワード 1 本を抽出していました。

| 項目（`rCount = 2..6`・4 射影同時保持） | 旧実装 (`uvec4`) | 新実装 (`wU32` + 1-LDG `shuf`) |
| --- | ---: | ---: |
| `Q4_K` ヘッダ + `qs` のライブ重みレジスタ数 | **32 本** (`4 × 2 × uvec4`) | **8 本** (`4 × 2 × uint`) |
| `Q5_K` ヘッダ + `qh` + `ql` のライブ重みレジスタ数 | **48 本** (`4 × 3 × uvec4`) | **12 本** (`4 × 3 × uint`) |
| `Q4_K`/`Q5_K` の `qs`/`ql` 読込アドレス | 4 レーン重複 `wU4[base + 1 + (lane>>2)]` | 32 レーン完全連続 `wU32[base + 4 + laneId]`（128 B 1 セクタ） |
| ヘッダ 16 B (`d/dmin/scales`) の読込 | 全 32 レーンが `uvec4` (128-bit) 読込 | `hLane = laneId & 3u` の 1 本 `wU32` 読込 + `subgroupShuffle(hL, 0..3)` |

`rCount = 2..6` 経路はアキュムレータだけで **24 本（`6 行 × 4 射影`）**＋`xBase0..5`＋`yRow0..5` を消費するため、`uvec4` による 32〜48 本の重みレジスタ保持が Blackwell（RTX 5060 Ti）のレジスタファイル占有率を圧迫していました。

---

## 3. 設計とフォーマット別の実機 A/B 実証

1. **`Q4_K` / `Q5_K`: 1 レジスタ完全コアレス `wU32` + 1-LDG `subgroupShuffle` ヘッダ + `col0`/`col1` 分離展開**
   - ヘッダ 4 ワード（16 B）は各レーンが `wU32[base + (laneId & 3u)]` の 1 ワードだけを読み込み、`subgroupShuffle(hL, 0u..3u)` でワープ全体へ配布します。
   - 量子化本体 `qs`（`Q4_K`: 32 ワード）/ `ql`（`Q5_K`: 32 ワード）は 32 レーンが `base + 4/12 + laneId` を完全に連続アクセスするため、1 回の 128 B キャッシュライン転送で無駄なく 1 レジスタ/レーンへ収まります。
   - `rCount >= 2` では `col0`（Gate+Up）と `col1`（Gate+Up）を分離展開し、スケール／量子化展開済みレジスタの同時生存数を半分に抑えます。
2. **`IQ4_XS`: 64-bit `uvec2` (`LDG.E.64`) を維持（A/B 実証）**
   - `IQ4_XS`（17 `uvec2` = 34 `u32`）にも同じ `wU32` + `subgroupShuffle` を適用したところ、`pp64` で `4.34 → 4.40 ms`（`+0.06 ms`）・`pp256` で `5.16 → 5.30 ms`（`+0.14 ms`）とわずかに悪化しました。`IQ4_XS` は元来ヘッダが `uvec2` 1 本（8 B）・データも 2 レーン共有 `uvec2` 1 本でレジスタ圧が小さく、`LDG.E.64` の命令発行効率が優位だったため、既存 `uvec2` を維持します。
3. **不採用とした代替案（A/B 実証）**
   - **`Q4_K` で `col0`/`col1` 間の `xQ8` 読込を共有する案**: `d1g0..mn2u1`（16 float）+ `qlg0..qhu1`（8 int）が同時生存してレジスタ崖を超え、`pp64` GPU 1 が `3.13 → 3.25 ms`・`pp256` GPU 1 が `3.56 → 3.78 ms` へ退行したため却下しました。
   - **`yRow0..5` をループ後に `tiles[]` から再読込する案**: 末尾の `tiles[]` アドレス再参照により `tileOff` 生存とロード依存が増え、`pp256` GPU 1 で `Q4_K` `3.56 → 3.86 ms`・`Q5_K` `2.39 → 2.54 ms` へ悪化したため却下しました。

---

## 4. 実測結果（2× RTX 5060 Ti 16 GB・`UD-Q4_K_M`・`f16` KV）

### カーネル単体（`AMATSUBAME_GPU_TIMING=1`）

| 指標 | Phase 33-2 (`main`) | Phase 33-3 (本 PR) | 変化 |
| --- | ---: | ---: | ---: |
| `pp64` GPU 0 `q4_k_dp4a_gate_up_grouped_2col_id` (11 回) | `4.76 ms` | **`4.70–4.72 ms`** | **`-0.05 ms` (-1.1%)** |
| `pp64` GPU 1 `q4_k_dp4a_gate_up_grouped_2col_id` (13 回) | `3.16 ms` | **`3.13 ms`** | **`-0.03 ms` (-1.0%)** |
| `pp64` GPU 1 `q5_k_dp4a_gate_up_grouped_2col_id` (8 回) | `2.12 ms` | **`2.09 ms`** | **`-0.03 ms` (-1.4%)** |
| `pp256` GPU 0 `q4_k_dp4a_gate_up_grouped_2col_id` (11 回) | `5.70 ms` | **`5.57–5.59 ms`** | **`-0.12 ms` (-2.1%)** |
| `pp256` GPU 1 `q4_k_dp4a_gate_up_grouped_2col_id` (13 回) | `3.64 ms` | **`3.56–3.57 ms`** | **`-0.08 ms` (-2.2%)** |
| `pp256` GPU 1 `q5_k_dp4a_gate_up_grouped_2col_id` (8 回) | `2.41 ms` | **`2.39 ms`** | **`-0.02 ms` (-0.8%)** |
| `pp256` GPU 0 `iq4_xs_dp4a_gate_up_grouped_2col_id` (8 回) | `5.16 ms` | `5.15–5.17 ms` | `±0.00 ms` (`uvec2` 維持) |

### クリーン Release 総合ベンチマーク（診断用環境変数すべて解除）

| 条件（`2× UD-Q4_K_M`・`f16` KV） | 従来最速 | Phase 33-3 (本 PR) | 備考 |
| --- | ---: | ---: | --- |
| **Prefill `pp64`** | `58.59 ms` (`1,092.43 tok/s`) | **`58.44 ms` (`1,095.21 tok/s`)** | **`llama.cpp` 比 140.7%・過去最速更新!!** |
| **Prefill `pp2048`** | `446.94 ms` (`4,582.25 tok/s`) | **`446.43 ms` (`4,587.48 tok/s`)** | **`llama.cpp` 比 198.3%・過去最速更新!!** |
| **新規 SPIR-V / 追加 VRAM / Swift 変更** | — | **`0` / `0 B` / `0 行`** | 既存パイプラインを差し替えのみで高速化・`generated_tokens` 完全一致 |
