# 151. IQ Grouped MoE 1-Step 先読み・Q6_K/Q3_K マジック FP32・FP4 CoopMat `uvec2` ＆ `sC` 撤廃（Phase 34-3）

Phase 34-3（PR #224）では、Phase 34-2 完了後の `AMATSUBAME_GPU_TIMING=1` プロファイルで特定した `1× UD-IQ2_M` および `2× UD-Q4_K_M` の Prefill 上位ホットスポットに対し、以下の 3 最適化を A/B 実測で厳選適用しました（新規 SPIR-V 0・追加 SMEM 0 B・100% 出力一致）。

---

## 1. `linear_iq_grouped_gate_up_dp4a_2col.comp` 1-Step 4 方向ソフトウェア先読み ＆ 死分岐撤廃

小バッチグループ化 MoE Prefill（`1 <= rCount <= 4`）で実行される `linear_iq_grouped_gate_up_dp4a_2col.comp` は、`1× UD-IQ2_M pp2048` において `iq3_xxs_grouped = 17.75 ms`・`iq2_s_grouped = 15.42 ms`（計 **`33.17 ms`**）を占めていました。

### 課題と最適化
1. **グローバルロードの直列待ち**: `for (uint b = 0u; b < numBlocks; ++b)` 内で `gw0/uw0/gw1/uw1`（Gate/Up × col0/col1 の 4 方向 1-Load コアレス 32-bit 読込）を発行した直後に `iqDecode8Shfl(gw0, ...)` がブロックするため、`b = 0..7`（`inFeatures = 2048`）の毎ステップで GDDR7 読込レイテンシが露出していた。
   - **対策**: ループ前で `b = 0` の 4 ワード（`gw0, uw0, gw1, uw1`）を事前ロードし、ループ先頭で `b + 1`（`ngw0, nuw0, ngw1, nuw1`）を先発行してから `b` の `iqDecode8Shfl`・`iqGridU32` LUT 参照・`xQ8` 読込・`dp4a` を実行する 1-Step ソフトウェアパイプライニングを導入（追加ライブレジスタ 4 `uint` のみ）。
2. **`rCount == 1` 経路の無駄な整数除算 3 回と死分岐**:
   - `yRow1..3` の読込と `yRow1..3 / topK` 除算が `if (rCount == 1u)` 早期リターンより前に置かれていたため、`rCount == 1` タイルでも毎スレッド 3 回の 32-bit 除算が走っていた。これらを `rCount == 1` 以降へ移動し、後半の到達不能な `if (rCount > 1u)` ガードをすべて削除した。

### 実測効果（`1× UD-IQ2_M pp2048`）
- `linear_iq3_xxs_dp4a_gate_up_grouped_2col_id`: **`17.75 ms → 16.02 ms`（`-1.73 ms` / `-9.7%`）**
- `linear_iq2_s_dp4a_gate_up_grouped_2col_id`: **`15.42 ms → 14.38 ms`（`-1.04 ms` / `-6.7%`）**

---

## 2. `Q6_K` / `Q3_K` CoopMat の `0x4B000000u` マジック FP32 変換（0 ULP 厳密）

Phase 33-4 / 34-2 で確立した Blackwell における `0x4B000000u`（$2^{23} = 8{,}388{,}608.0$）マジック FP32 変換の成否境界に基づき、$d_{\min} = 0$ かつ定数オフセット減算を含む `Q6_K`（`int(q) - 32`）と `Q3_K`（`int(q3) - 4`）へ横展開しました。

$$
\text{float}(\text{int}(q) - 32) = \text{u2f}(\texttt{0x4B000000u} \mid q) - 8{,}388{,}640.0 \quad (q \in [0, 63])
$$

$$
\text{float}(\text{int}(q_3) - 4) = \text{u2f}(\texttt{0x4B000000u} \mid q_3) - 8{,}388{,}612.0 \quad (q_3 \in [0, 7])
$$

- `8388640.0`（$2^{23}+32$）および `8388612.0`（$2^{23}+4$）は IEEE-754 FP32 で厳密表現可能であり、整数減算 `ISUB`（`Q3_K` ではさらに符号拡張＋`bitfieldExtract`）と低スループットな XU/SFU 命令 `I2F.S32.F32` を **0 ULP 誤差の完全厳密なまま** 1 発の `LOP3 + FADD` へ置換できます。
- 適用箇所: `linear_kquant_coopmat.comp`（`FORMAT_Q6_K`）、`linear_moe_kquant_coopmat.comp`（`FORMAT_Q6_K` / `FORMAT_Q3_K`、通常および `FUSED_GATE_UP`）。

---

## 3. `linear_fp4_coopmat.comp` の `shared uvec2`（`STS.64`）化 ＆ 4 KiB `sC` 撤廃（および `F32`/`BF16`/`F16` 検証の知見）

- `linear_fp4_coopmat.comp`（`MXFP4` / `NVFP4`）は入力が `vec4 xData4[]`・重み展開が 4 要素単位（`store4FP4ToSB`）のため、`sA`/`sB` を `shared uvec2`（`TILE_STRIDE_U2 = 10u`）へ移行して 4 発の `STS.16` を 1 発の `STS.64`＋`packHalf2x16` へ圧縮しつつ、ループ終了後に `sA`（`5.0 KiB >= 4.0 KiB`）を時分割再利用して専用 `sC[4][256]`（4.0 KiB）を撤廃しました（`14.0 → 10.0 KiB` / `11.5 → 7.5 KiB`）。
- **重要な A/B 排除実証（`linear_f32_coopmat` / `linear_bf16_coopmat` / `linear_f16_coopmat`）**:
  - 入力がスカラー `float[]` の `F32` / `BF16` / `F16` CoopMat に対して (a) ストライド 2 `float` ロード＋`shared uint` 化（`+8〜9 ms` 退行）、および (b) `32-lane` コアレス＋`subgroupShuffleXor` 2 段パックによる `shared uvec2` 化（`linear_f32_coopmat_sk4[256×2048]` が `~2 ms → 19.93 ms` へ `+15 ms` 退行）を実機検証し、**1 スレッドが自然に 4 要素を保持しないスカラー `float[]` 入力カーネルでは `shared float16_t` 直接書込が最速**であることを実証したため不採用としました。

---

## 4. クリーン Release 実測まとめ（RTX 5060 Ti 16 GB・`f16` KV）

| モデル / 計測条件 | Phase 34-2 (PR #223) | **Phase 34-3 (PR #224)** | 改善 |
| --- | ---: | ---: | ---: |
| **1× `UD-IQ2_M` `pp64`** | `42.15 ms` (`1,518.4 tok/s`) | **`41.40 ms` (`1,545.86 tok/s`)** | **`-0.75 ms`（過去最速更新!!）** |
| **1× `UD-IQ2_M` `pp256`** | `93.58 ms` (`2,735.7 tok/s`) | **`93.48 ms` (`2,738.45 tok/s`)** | **`-0.10 ms`（過去最速更新!!）** |
| **1× `UD-IQ2_M` `pp2048`** | `697.00 ms` (`2,938.3 tok/s`) | **`692.79 ms` (`2,956.18 tok/s`)** | **`-4.21 ms`（過去最速更新!!）** |
| **2× `UD-Q4_K_M` `pp2048`** | `446.43 ms` (`4,587.5 tok/s`) | **`443.70 ms` (`4,615.73 tok/s`)** | **`-2.73 ms`（初の 4,600 超・199.5%!!）** |
| **2× `UD-Q4_K_M` `pp4096`** | `924.59 ms` (`4,430.1 tok/s`) | `926.27 ms` (`4,422.02 tok/s`) | 同等・回帰なし |
