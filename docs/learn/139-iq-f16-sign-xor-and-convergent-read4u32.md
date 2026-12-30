# 139. IQ2/IQ3 MoE CoopMat の FP16 符号ビット XOR 化・`IQ3_S` `signs` 4 連読・`read4U32LE` 収束ロード（Phase 31-3）

## 1. 背景と目的

Phase 31-2（[138-kquant-moe-coopmat-uvec2-sts64.md](138-kquant-moe-coopmat-uvec2-sts64.md)）完了時点の `1× UD-IQ2_M pp256` プロファイル（GPU sum `66.84 ms`）では、上位 2 カーネルおよび `Q6_K` 群が全体の約半数を占めていました：

- `linear_iq3_xxs_moe_coopmat32`: `13.33 ms` (46 回、実効帯域 ~221 GB/s = GDDR7 理論値 448 GB/s の 49%)
- `linear_iq3_s_moe_coopmat32`: `8.82 ms` (19 回、実効帯域 ~155 GB/s = 34%、1 層あたり `IQ3_XXS` の 1.6 倍も遅い)
- `linear_iq2_s_moe_coopmat32`: `4.77 ms` (16 回)
- `linear_q6_k_coopmat`: `3.39 ms` (`[2048×4096]`) + `2.54 ms` (`[8192×256]`)
- `2× UD-Q4_K_M` GPU 1 `linear_q6_k_moe_coopmat64`: `4.74 ms` (8 回)

詳細解析の結果、これら 4 フォーマットに共通する 3 つの構造的ボトルネックが判明しました。本 PR（Phase 31-3）では、新規 SPIR-V 0 本・追加 SMEM 0 B・レジスタ占有率維持のまま 3 つを同時解消します。

---

## 2. 3 つの最適化と数式・設計意図

### 2.1 `store8IQUnsignedSign`: `iqApplySign4x8`（32 整数命令/sub）＋ `bitfieldExtract` の完全撤廃

従来の `linear_moe_kquant_coopmat.comp`（全 5 IQ2/IQ3 形式）では、グリッド LUT（全値 unsigned $g \in [1, 62]$）に対して 4 要素ごとに `iqApplySign4x8(gWord, s4)`（乗算 `0x00204081u` を含む 8 整数命令 × 4 = 32 命令/sub）で 2 の補数 `int8x4` へ変換したのち、`bitfieldExtract` 4 回で符号拡張して `float` 化していました。

しかし IEEE-754 binary16 の最近接偶数丸めは厳密に符号対称（$\operatorname{rn}(-x) = -\operatorname{rn}(x)$）であり、負号反転は最上位符号ビット（bit 15 / bit 31）の XOR（`^ 0x8000u`）と **100% ビット単位で一致**します。そこで unsigned バイト列を直接 `sc * float(...)` → `packHalf2x16` した直後に、8-bit 符号マスク `signs8` を 2 要素ずつ FP16 符号ビットへ XOR します：

$$\begin{aligned}
m_{01} &= ((\text{signs}_8 \ll 15) \mathbin{\&} \texttt{0x00008000}) \mid ((\text{signs}_8 \ll 30) \mathbin{\&} \texttt{0x80000000}) \\
m_{23} &= ((\text{signs}_8 \ll 13) \mathbin{\&} \texttt{0x00008000}) \mid ((\text{signs}_8 \ll 28) \mathbin{\&} \texttt{0x80000000}) \\
\text{sB}[\text{dst}_4] &= \text{uvec2}\!\left(\text{packHalf2x16}(v_{01}) \oplus m_{01},\; \text{packHalf2x16}(v_{23}) \oplus m_{23}\right)
\end{aligned}$$

（後半 4 要素 `gHi` も `signs8 >> 4` なしでシフト量 `11 / 26 / 9 / 24` により直接生成。）`d < 0` の場合でも `packHalf2x16` 出力の符号ビットが 1 となり XOR により正しく反転されるため、全値域で 100% ビット厳密一致します。

### 2.2 `IQ3_S` の `signs` 4 連読化（毎 `sub` `readU16LE` の撤廃）

`IQ3_S` が `IQ3_XXS` より 1 層あたり 60% 遅かった最大要因は、内ループ（`sub = 0..7`）で毎回 `readU16LE(sbByte + 74u + (sub << 2u) + (wHalf << 1u))` を発行していた点です。`IQ3_XXS` の `iq3Aux0..3` と同様に `qLane == 0u`（`sub = 0, 4`）で `read4U32LE(sbByte + 74u + (sub << 2u), iq3S0, iq3S1, iq3S2, iq3S3)` として 4 サブブロック分を一括連読することで、非整列グローバルロード回数を 1/4 に圧縮しました。

### 2.3 `read4U32LE` のワープ収束ロード化（`blockBytes % 4 == 2` の分岐直列化解消）

`Q6_K`（210 B）・`IQ3_XXS`（98 B）・`IQ3_S`（110 B）・`IQ2_S`（82 B）はいずれも **ブロック長が 4 の倍数ではなく `2 (mod 4)`** です。このため、同一ワープ内で隣接出力行を担当するレーン（偶数 `wN` は `rem == 0`、奇数 `wN` は `rem == 2`）が従来の `if (rem == 0u) { 4 loads } else if (rem == 2u) { 5 loads }` で **100% ワープ分岐を起こし、計 9 回のグローバルロードへ直列化**していました。

共通の先頭 4 ワード `u0..u3` を分岐前に無条件で収束ロードし、`rem != 0u` レーンのみ 5 ワード目 `u4` とシフト合成を行う形へ刷新したことで、ワープ分岐直列化を一掃しました（`linear_kquant_coopmat.comp` および `linear_moe_kquant_coopmat.comp` の双方へ適用）。

---

## 3. 実機 A/B 比較と不採用とした実験の記録（RTX 5060 Ti 16 GB）

### 3.1 不採用とした A/B 実験（Blackwell SM120 固有知見）

1. **`gqa_attention_gqa8_coopmat` の `sKV` `shared uvec4` / `shared uvec2` / `shared uint` 時分割エイリアシング**:
   - `shared uvec4`（`STS.128`）は `f16` KV で `69.92 → 103.63 ms`（**+48.2% 退行**）、`q8` KV で `79.88 → 83.91 ms`（+5.0% 退行）。`laneId * 16 B` が 32 バンクを 4 周する 4-way 128-bit バンク競合に加え、`coopMatLoad` の `LDSM` 高速経路から外れるため不採用。
   - `shared uint sShared`（`sKV` + `sS` エイリアシングで SMEM `26.2 → 18.0 KiB`）も `q8` KV では `79.88 → 79.15 ms`（-0.73 ms）と微改善したものの、`f16` KV でコンパイラが `kv.xyzw` の 4 書込を `STS.128` へ結合して `69.92 → 94.10 ms`（+34.6% 退行）したため撤去。
2. **`IQ3_XXS` / `IQ3_S` の `sub == 3` MMA 裏先読み**:
   - `sub == 3` の `barrier()` 後・MMA 直前に `sub = 4..7` を先発行すると `iq3Aux0..3` / `iq3S0..3` / `iq3Q0..3` が MMA と `barrier()` を跨いで生存し占有率が 1 WG/SM 低下するため、`IQ3_XXS` `12.70 → 13.65 ms`（+0.95 ms）・`IQ3_S` `7.48 → 8.08 ms`（+0.60 ms）と退行。即座に撤去し、`auxLane == 0u` / `qLane == 0u` 内完結を維持。

### 3.2 採用結果：`AMATSUBAME_GPU_TIMING=1` マイクロベンチ（ウォーム `pp256`、Phase 31-2 `602f557` 比）

| モデル・カーネル | Phase 31-2 (`602f557`) | **Phase 31-3** | 差分 |
| --- | ---: | ---: | ---: |
| **`1× IQ2` GPU sum (`pp256`)** | `66.84 ms` | **`64.07 ms`** | **`-2.77 ms` (-4.1%!!)** |
| `linear_iq3_s_moe_coopmat32` (19 回) | `8.82 ms` | **`7.34 ms`** | **`-1.48 ms` (-16.8%!!)** |
| `linear_iq3_xxs_moe_coopmat32` (46 回) | `13.33 ms` | **`12.44 ms`** | **`-0.89 ms` (-6.7%!!)** |
| `linear_q6_k_coopmat[8192×256]` (54 回) | `2.54 ms` | **`2.28 ms`** | **`-0.26 ms` (-10.2%!!)** |
| `linear_iq2_s_moe_coopmat32` (16 回) | `4.77 ms` | **`4.65 ms`** | **`-0.12 ms` (-2.5%)** |
| `linear_q6_k_coopmat[2048×4096]` (21 回) | `3.39 ms` | **`3.29 ms`** | **`-0.10 ms` (-3.0%)** |
| **`2× Q4` GPU 1 sum (`pp256`)** | `54.37 ms` | **`54.07 ms`** | **`-0.30 ms`（過去最速）** |
| `linear_q6_k_moe_coopmat64` (GPU 1, 8 回) | `4.74 ms` | **`4.38 ms`** | **`-0.36 ms` (-7.6%!!)** |

### 3.3 クリーン Release ベンチマーク（診断用環境変数すべて解除、`f16` KV）

| 条件 | Phase 31-2 (`602f557`) | **Phase 31-3** | 差分 / 備考（トークン完全一致） |
| --- | ---: | ---: | --- |
| **1× `UD-IQ2_M` `pp64`** | `1,347.18 tok/s` (`47.51 ms`; 旧最速 `45.71 ms`) | **`1,434.30 tok/s` (`44.62 ms`)** | **単機初の 45 ms 切り!!** `[82, 11, 321, 279]` |
| **1× `UD-IQ2_M` `pp256`** | `2,541.62 tok/s` (`100.72 ms`) | **`2,652.64 tok/s` (`96.51 ms`)** | **`-4.21 ms` (+4.4%)・単機初の 100 ms 切り & 2,650 超!!** `[220, 16, 15, 15]` |
| **1× `UD-IQ2_M` `pp2048`** | `2,768.60 tok/s` (`739.72 ms`) | **`2,875.64 tok/s` (`712.19 ms`)** | **`-27.53 ms` (+3.87%)・単機 2,875 tok/s!!** `[11, 220, 17, 15]` |
| **2× `UD-Q4_K_M` `pp64`** | `1,085.68 tok/s` (`58.95 ms`) | **`1,088.86 tok/s` (`58.78 ms`)** | **過去最速（`llama.cpp` Vulkan 比 139.8%!!）** `[82, 13, 198, 760]` |
| **2× `UD-Q4_K_M` `pp2048`** | `4,542.08 tok/s` (`450.90 ms`) | **`4,544.01 tok/s` (`450.70 ms`)** | `llama.cpp` Vulkan 比 196.4% `[11, 987, 1, 271]` |
