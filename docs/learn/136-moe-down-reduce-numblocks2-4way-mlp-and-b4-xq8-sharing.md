# 136. MoE Down+Reduce の `numBlocks == 2` 一括 4-way MLP ＆ `b4` `(col0, col1)` `xQ8` ペア共有（Phase 30-4）

## 背景と課題

Phase 30-3（PR #208）で MoE Gate+Up DP4A カーネルを最適化した後、`AMATSUBAME_GPU_TIMING=1` により Decode（`seq=1`）および MTP 検証（`seq=4`）の MoE 残余ボトルネックが **MoE 融合 Down+Reduce カーネル**（`linear_moe_down_reduce_dp4a.comp` / `linear_moe_down_reduce_dp4a_b4.comp`）へ集中していることを確認した。

- `2× RTX 5060 Ti (UD-Q4_K_M)` `MTP d=3`（`seq=4`）:
  - GPU 0（`sum=7.48 ms`）: `linear_q5_k_moe_down_reduce_dp4a_b4` が **`1.23–1.27 ms`（19 層）で GPU 0 第 1 位のホットスポット**
  - GPU 1（`sum=14.47 ms`）: `linear_q5_k_moe_down_reduce_dp4a_b4` **`0.92–1.03 ms`（13 層）**＋`linear_q6_k_moe_down_reduce_dp4a_b4` **`0.52–0.54 ms`（8 層）**
- `1× RTX 5060 Ti (UD-IQ2_M)` `MTP d=3`（`seq=4`, `sum=21.17–21.35 ms`）:
  - `linear_iq3_s_moe_down_reduce_dp4a_b4` **`2.14–2.16 ms`（32 層）**＋`linear_iq3_xxs_moe_down_reduce_dp4a_b4` **`0.56 ms`（8 層）**（計 **`2.71 ms`**）
- `seq=1` Decode:
  - `2× Q4` GPU 1 `linear_q5_k_moe_down_reduce_dp4a` `0.34 ms`（GPU 0 `0.70 ms`）、`1× IQ2` `linear_iq3_s_moe_down_reduce_dp4a` `0.65 ms`

### ボトルネックの構造的原因

1. **`b4`（`USE_IQ_GRID` / `Q6_K` / `IQ4_XS`）における `xQ8` の二重読込**:
   `linear_moe_down_reduce_dp4a_b4.comp` の `Q4_K` / `Q5_K` 経路は既に `col0` と `col1` の重みをデコードしてから `xSlot0..xSlot3` を 1 回だけ読んで両列へ供給していた一方、`USE_IQ_GRID`・`Q6_K`・`IQ4_XS` では「`col0` をデコード → `xSlot0..3` を読込 → `col1` をデコード → `xSlot0..3` を再読込」と L1 ロード命令が 2 倍になっていた。
2. **2 ブロック（`inFeatures == 512` → `numBlocks == 2`）ループの直列ストール**:
   Qwen4-35B-A3B の `moeIntermediateSize = 512` では 256 要素スーパーブロックがちょうど 2 個（`b = 0, 1`）である。通常の `for (uint b = 0u; b < numBlocks; ++b)` ループでは `b = 0` の計算完了まで `b = 1` の DRAM ロードが発行されず、特に `rCount == 1` が過半数を占める MTP 検証や `seq = 1` Decode では短い計算の直後に 300 サイクル超のメモリ待ちが発生していた。

---

## 設計と A/B 実測で判明した重要な知見

本 PR では、以下の 3 つのアプローチを RTX 5060 Ti 実機で段階的に A/B 計測した。

### 実験 A（不採用）: 汎用 `for (b)` ループ内での動的 1-step (`b+1`) プリフェッチ ＆ `col0 ↔ col1` ピンポン

1. **動的 `b+1` プリフェッチ**（`if (b + 1 < numBlocks)` + `w = nw` スワップ）:
   - `seq=1` `Q5_K`: `0.34 → 0.45–0.47 ms`（**+32% 退行**）、`IQ3_S`: `0.65 → 0.70–0.71 ms`（**+8% 退行**）
   - `b4` `Q5_K`: `0.98 → 1.03–1.13 ms`（**+10% 退行**）
   - **原因**: `numBlocks == 2` のわずか 2 反復ループに対し、ループバックエッジを跨ぐライブレジスタ（`nw` / `nh`）と `if (b + 1 < numBlocks)` 分岐・レジスタ転送（`w = nw`）が追加され、コンパイラによる同時ロード発行が阻害されたうえに `Q5_K` では 64 regs/thread 付近の占有率崖を超えた。
2. **動的 `col0 ↔ col1` ピンポン（追加レジスタ 0）**:
   - `seq=1` `Q5_K`: `0.34 → 0.47 ms`（**+38% 退行**）、`IQ3_S`: `0.65 → 0.70 ms`（**+8% 退行**）
   - **原因**: 8 ブロック以上回す `gate_up`（`inFeatures = 2048`）とは異なり、`numBlocks == 2` の `down_reduce` ではループ先頭とループ内で `col0(0)` と `col1(0)` の発行がループヘッダを跨いで分断され、元コードの「`col0(b)` と `col1(b)` の同一サイクル 2-way MLP 発行」より遅延隠蔽が悪化した。

### 実験 B（採用・中間確認）: `b4` の `(col0, col1)` `xQ8` ペア共有単体

`b+1` プリフェッチを外し、`USE_IQ_GRID`・`Q6_K`・`IQ4_XS` で `col0` と `col1` を同時デコードして `xSlot0..xSlot3` を 1 回だけ読む構造へ変更しただけで、**レジスタ圧を増やさず即座に短縮**した。

- `1× IQ2` `linear_iq3_s_moe_down_reduce_dp4a_b4`: `2.15 → 1.94–1.96 ms`（**-9.3%**）
- `2× Q4` `linear_q6_k_moe_down_reduce_dp4a_b4`: `0.53 → 0.47–0.48 ms`（**-10%**）、`seq=2`: `0.43 → 0.39 ms`

### 実験 C（採用・最終形）: `if (numBlocks == 2u)` 直線一括 4-way MLP 先発行 ＋ `b4` `xQ8` ペア共有

動的ループを 1 回も回さず、`numBlocks == 2u` 専用パスで **2 列 × 2 ブロック（`col0/col1 × b=0/b=1`）の全重みロードを冒頭で一括先発行**し、その後に `b=0` → `b=1` を直線処理する（汎用 `numBlocks != 2u` は既存ループをそのままフォールバック維持）。

- ループバックエッジも `if (b + 1 < numBlocks)` もレジスタコピー（`w = nw`）も **完全にゼロ**。
- `linear_moe_down_reduce_dp4a[_b4]` は `local_size_y = 8`（256 スレッド/WG）でレジスタ余裕が `gate_up`（512 スレッド/WG）の 2 倍あるため、`Q4_K`/`Q5_K`/`Q6_K`/`IQ4_XS`/`USE_IQ_GRID` の全形式でスピルなく 4-way MLP が成立し、**GDDR7 帯域の実効スループットが一気に引き上がった**。
- `IQ4_XS` では `wBase1 = wBase0 + (valid1 ? rowWords : 0u)` の分岐レス化も併せて適用。

---

## RTX 5060 Ti 実測結果（`AMATSUBAME_GPU_TIMING=1` A/B ＆ クリーン Release）

| カーネル / 指標 | 変更前（Baseline） | 実験 B（`xQ8` 共有のみ） | **最終版（`numBlocks==2` 4-way MLP + `xQ8` 共有）** | 改善率 |
| --- | ---: | ---: | ---: | ---: |
| `2× Q4` GPU 0 `q5_k_down_reduce_b4` (`seq=4`, 19 層) | `1.23–1.27 ms` | `1.23–1.27 ms` | **`1.06–1.09 ms`** | **-13.8%** (`-0.17 ms`) |
| `2× Q4` GPU 0 `q5_k_down_reduce_b4` (`seq=2`, 19 層) | `0.90–0.94 ms` | `0.94 ms` | **`0.76 ms`** | **-17.4%** (`-0.16 ms`) |
| `2× Q4` GPU 1 `q5_k_down_reduce_b4` (`seq=4`, 13 層) | `0.92–1.03 ms` | `0.92–1.03 ms` | **`0.81–0.88 ms`** | **-13.3%** (`-0.13 ms`) |
| `2× Q4` GPU 1 `q5_k_down_reduce_b4` (`seq=2`, 13 層) | `0.75 ms` | `0.75 ms` | **`0.61 ms`** | **-18.7%** (`-0.14 ms`) |
| `2× Q4` GPU 1 `q6_k_down_reduce_b4` (`seq=4`, 8 層) | `0.52–0.54 ms` | `0.47–0.48 ms` | **`0.43–0.44 ms`** | **-18.9%** (`-0.10 ms`) |
| `2× Q4` GPU 1 `q5_k_down_reduce` (`seq=1`, 13 層) | `0.34 ms` | — | **`0.29–0.30 ms`** | **-12〜-15%** |
| `2× Q4` GPU 0 `q5_k_down_reduce` (`seq=1`, 19 層) | `0.70 ms` | — | **`0.67–0.68 ms`** | **-4%** |
| `1× IQ2` `iq3_s_down_reduce_b4` (`seq=4`, 32 層) | `2.14–2.16 ms` | `1.94–1.96 ms` | **`1.88–1.92 ms`** | **-11.6%** (`-0.25 ms`) |
| `1× IQ2` `iq3_s_down_reduce` (`seq=1`, 32 層) | `0.64–0.65 ms` | — | **`0.61 ms`** | **-6.2%** |

- **GPU 合計時間**:
  - `2× Q4` `seq=4`: GPU 0 `7.48 → 7.32 ms` / GPU 1 `14.47 → 13.85–14.18 ms`（計 **`-0.40+ ms/verify`**）、GPU 1 `seq=1` **`7.04 ms`**（過去最速タイ）
  - `1× IQ2` `seq=4`: `21.17–21.35 → 20.46–20.58 ms`（**`-0.60+ ms/verify`**）
- **クリーン Release 実測**:
  - `2× Q4` `pp64`: **`1,073.12 tok/s`（`59.64 ms`）**、`MTP d=3 tg128`: **`162.50 tok/s`（`6.15 ms/tok`, `128/128` 完全一致）**
  - `1× IQ2` `tg128`: **`98.01 tok/s`（`10.20 ms/tok`）**、`MTP d=3 tg128`: **`112.28 tok/s`（`8.91 ms/tok`）**
- **新規 SPIR-V 0 件・追加 SMEM 0 B・Swift コード変更 0 行**、Vulkan Validation Layer 有効（18/18 Vulkan テスト＋2/2 Server テスト全 PASS、エラー 0）。

## まとめ（教材ポイント）

- **「小反復数（$B = 2$）ループ」に対する最適戦術はソフトウェアプリフェッチではなく「直線展開＋全ブロック一括先発行（4-way MLP）」**: 8 反復以上ある `gate_up`（$K=2048$）では `col0 ↔ col1` ピンポンが勝つ一方、2 反復しかない `down_reduce`（$K=512$）ではループ制御オーバーヘッドとレジスタ転送が利益を上回るため、専用直線パスによる 4-way MLP が全量子化形式で `-11%〜-19%` の圧勝を生む。
- **複数列出力カーネルの入力共有**: `b4` のように複数トークンを内積するカーネルでは、`col0` と `col1` の重み展開結果をレジスタに並べ、`xQ8` を 1 回だけ読んで 2 列同時に積和する設計が L1 命令帯域を半減させる。
