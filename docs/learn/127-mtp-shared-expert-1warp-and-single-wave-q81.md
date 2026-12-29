# 127. MTP 検証バッチ向け Shared Expert ゼロバリア 1 ワープ化 ＆ 単一ウェーブ 2 行共有 `Q8_1` 融合（Phase 28-3）

Phase 28-3 では、MTP 投機的デコード検証バッチ（`seq = 2..4`）において毎層（40 層）実行される Shared Expert 射影 `Gate + Up + SiLU` の 2 経路を最適化しました。

1. **`Q8_0` Shared Expert（`2× UD-Q4_K_M` 等）**: `linear_q8_0_gate_up_silu_1warp.comp` を `rows = 1..4` へ拡張し、`forwardIndirectMoEBatch4` および `forwardOffloadedMoEDecode` へ接続（ゼロ共有メモリ・ゼロ `barrier()`・1 ステップ重み先読み）。
2. **`Q4_K` / `Q5_K` 直接 `Q8_1` 出力 Shared Expert（`1× UD-IQ2_M` 等）**: `linear_shared_gate_up_q81_dp4a.comp` を **2 行共有/WG（`groupCountY = ceil(rows / 2)`）** へ刷新し、36 SM 上へ単一ウェーブ（32 WG）配置＋並列 `Q8_1` 書き出しを実現。

新規 SPIR-V 追加 0 本（376 本維持）・追加 VRAM 0 B で完結しています。

---

## 1. 課題と数式モデル

### 1.1 `Q8_0` Shared Expert（`[512×2048]`）のバリア・SMEM オーバーヘッド

Shared Expert の活性化計算は次の SwiGLU 変換です。

$$
y_{t, c} = \operatorname{SiLU}\!\left(\mathbf{w}_{\text{gate}, c} \cdot \mathbf{x}_t\right) \cdot \left(\mathbf{w}_{\text{up}, c} \cdot \mathbf{x}_t\right), \quad t \in \{0, \dots, r-1\},\; c \in \{0, \dots, N-1\}
$$

従来の `forwardIndirectMoEBatch4`（`seq = 2..4`）では `linear_q8_0_gate_up_silu_vec4`（2 列/WG・共有メモリ `sReduce`＋`barrier()`）を使っていたため、`[512×2048]` の 40 層全体で GPU 0 `0.31 ms`＋GPU 1 `0.32 ms` = `0.63 ms/verify` を消費していました。

`linear_q8_0_gate_up_silu_1warp.comp` は `local_size = (32, 4, 1)`（1 ワープ = 1 出力列・4 出力列/WG）で `subgroupAdd` のみでリダクションを完結するため、共有メモリ 0・`barrier()` 0 となります。`rows = 2..4` 拡張では次の方針を採りました。

- **入力 `xData4` の Gate/Up 完全共有**: 行 $t$ ごとに `vec4 x0, x1` を 1 回だけロードし、事前スケーリング済み重み `sg0/sg1`（Gate）と `su0/su1`（Up）の双方と内積を取る（LSU/MIO ロード命令数を半減）。
- **1 ステップ重み先読みソフトウェアパイプライン**: 現ペア $p$ の 4 行 `dot` 演算前に次ペア $p+4$ の Gate/Up 6 ワードを先発行し、GDDR7 読込レイテンシを隠蔽する。

### 1.2 `Q5_K` Shared Expert 直接 `Q8_1` 出力（`[512×2048]`）のウェーブ量子化

`1× UD-IQ2_M` では Shared Expert の Gate/Up が `Q5_K`（512 出力列 = 16 個の `Q8_1` ブロック）のため、1 Workgroup（16 ワープ = 512 スレッド）が連続 32 出力列をまとめて `Q8_1` ブロックへ量子化します。

RTX 5060 Ti（36 SM）上での `rows = 4` 配置を比較すると、Workgroup 数 $W = 16 \times \lceil 4 / R \rceil$ とウェーブ数 $\lceil W / 36 \rceil$ の関係が性能を直接支配します。

| 1 WG あたり担当行数 $R$ | WG 数 $W$ | 36 SM 上のウェーブ構成 | 重み読込倍率 | 実測（40 層合計） |
| --- | ---: | --- | ---: | ---: |
| $R = 1$（従来） | 64 WG | **2 ウェーブ**（36 + 28 SM） | 4×（L2 経由） | `0.74–0.75 ms` |
| $R = 4$（実験） | 16 WG | 1 ウェーブだが **20/36 SM 遊休** | 1× | `0.77 ms` |
| **$R = 2$（採用）** | **32 WG** | **単一ウェーブ（32/36 SM 稼働）** | **2×（半減）** | **`0.69 ms`（-8.0%）** |

$R = 2$ では 1 ワープあたり 2 出力列 × 2 入力行 × (Gate+Up) = 8 累算器に収まるため、2 行分の `xQ8` を 4 行列（`Gate col0/1`・`Up col0/1`）で再利用しつつ、16 ワープ/WG でもレジスタスピルが発生しません。末尾の単一 `barrier()` 後は `warpId < rCount`（2 ワープ並列）で 2 トークン分の `Q8_1`（各 40 B）を同時に書き出します。

---

## 2. A/B 実験と不採用の知見（Blackwell LSU/MIO・レジスタ占有率）

本 PR の過程で、以下 5 種類の仮説を実機 GPU タイムスタンプ（`AMATSUBAME_GPU_TIMING=1`）で検証し、**悪化または 1 ULP 差異で非ビット一致となった案はすべて不採用**としました。

1. **`linear_kquant_dp4a_2col` `col0`/`col1` 分離展開（`xQ8` 2 回ロード）**: `Q4_K [12288×2048]` `1.70 → 2.13 ms`（+25%）、`Q5_K [248320×2048]` `1.16 → 1.33 ms`（+15%）。L1 キャッシュヒット時でも `xQ8` の `LDG` 命令数が倍増すると Blackwell の LSU/MIO パイプが詰まることを確認。
2. **`Q4_K` / `Q5_K` `rows = 2..4` への 1 列/ワープ（`linear_q4_k_dp4a`）および 4 列/ワープ（`4col_r4`）切替**: 1 列/ワープは `2.21 ms` / `1.39 ms`（`xQ8` LSU 負荷 2 倍）、4 列/ワープは `1.75 ms` / `1.29 ms`（16 累算器＋20 `xQ8` レジスタで占有率低下）。2 列/ワープが依然最速。
3. **`linear_kquant_dp4a_2col` レーン分散 `meta`（`lWord = 1, 3` での `-dM` 加算）**: `Q4_K` は `1.70 → 1.65 ms` と微減したが `Q5_K` が `1.16 → 1.19 ms` で差し引き微差にとどまり、かつ `seq = 1`（`lWord == 0` 加算）との `subgroupAdd` 1 ULP 差が生じるため不採用。
4. **`linear_q8_0_vec1_1col_vec4` の `rows = 2..4` 拡張（`[260×8192]`）**: 既存 `linear_q8_0_vec1_2col_vec4_r4`（`0.43 + 0.47 = 0.90 ms`）に対し `1col` 単ペア版は `0.44 + 0.47 = 0.91 ms`、1 ステップ先読み版はレジスタ圧増で `0.51 + 0.55 = 1.06 ms` となり、`rows = 2..4` は `xData4` を 2 列共有できる `2col_vec4_r4` が優位であることを確認し `1col` は `rows == 1` 専用を維持。
5. **`linear_shared_gate_up_q81_dp4a` の `c = 0/1` `uvec4` 同時先発行**: 16 ワープ/WG 下で 4 個の `uvec4` ヘッダ＋8 個の量子ワードが同時生存してレジスタスピルが発生し `0.69 → 0.99 ms` へ悪化。1 行列ずつ展開する `wU32` 2 行共有版（`0.69 ms`）が最速。

---

## 3. 実測結果（Windows・RTX 5060 Ti 16 GB・Release ビルド・`f16` KV）

### カーネル単体（`AMATSUBAME_GPU_TIMING=1`）

| カーネル（`seq = 4`） | 変更前 | 変更後 | 改善 |
| --- | ---: | ---: | ---: |
| `linear_q8_0_gate_up_silu_1warp[512×2048]`（`2× Q4` GPU 0・19 層） | `0.31 ms` | **`0.25 ms`** | **-19.4%** |
| `linear_q8_0_gate_up_silu_1warp[512×2048]`（`2× Q4` GPU 1・21 層） | `0.32 ms` | **`<0.29 ms`** | **Top-12 圏外（計 ~-18%）** |
| `2× Q4` GPU 0 `seq = 4` 合計 | `7.20 ms` | **`6.98 ms`** | **初の 7.0 ms 切り** |
| `linear_q5_k_shared_gate_up_q81_dp4a[512×2048]`（`1× IQ2`・40 層） | `0.75 ms` | **`0.69 ms`** | **-8.0%** |
| `1× IQ2` GPU 0 `seq = 4` 合計 | `20.09 ms` | **`19.38 ms`** | **-0.71 ms（過去最速）** |

### エンドツーエンド（クリーン Release・診断環境変数解除・出力 100% ビット一致）

- **`2× UD-Q4_K_M` `MTP draft=3` `pp4096 tg64`**: **`171.37 tok/s`**（`367.62 ms`, `5.84 ms/tok`, 受諾 `47/47 = 100.0%`、4K 長文 MTP 過去最速更新）
- **`2× UD-Q4_K_M` `MTP draft=3` `pp64 tg128`**: `188.83 tok/s`（`672.56 ms`, 受諾 `94/98 = 95.92%`, 128/128 完全一致）
