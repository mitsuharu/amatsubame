# 110. Chunkwise Parallel GatedDeltaNet の `f16vec4`/`vec4` ベクトル化・下三角ゼロ省略 ＆ MoE CoopMat タイル A/B 実証（Phase 24-2）

## 1. 背景と狙い

Phase 23-4 で導入した Chunkwise Parallel GatedDeltaNet（$C=32$ WY 表現）は逐次依存を 32× 削減した一方、プロファイルとシェーダー解析から次の 2 領域に改善余地が残っていた。

1. **Chunkwise GDN Stage 1 / Stage 2 のスカラー読込・書出と上三角ゼロ領域の冗長計算**:
   - `convData`・`uIn`・`outData` が 32-bit スカラー（`LDG/STG.E.32`）、`packedHalf` が 16-bit スカラー（`LDG/STG.E.U16`）で読み書きされており、チャンクあたり 104 回以上のスカラーグローバル命令が発生していた。
   - 因果ゲート行列 $A, M$ および単位下三角逆行列 $T = (I + A)^{-1}$ の上三角領域（$i < j$）は恒等的に 0 であるにもかかわらず、16×16 CoopMat ブロック単位でそのまま乗算されていた。
2. **MoE Prefill CoopMat のタイルサイズ（`TILE_N=32` / 非融合 `BK=64` / `TILE_M=16 @ pp256`）の実機検証**:
   - 非融合 Gate/Up（`[512×2048]`）の帯域効率を引き上げられるか 3 通りのタイル構成を同一条件で A/B 実測した。

## 2. 採用した最適化（Chunkwise GDN 完全ベクトル化 ＋ 3 箇所の下三角ゼロ省略）

### 2.1 `vec4`（128-bit）＆ `f16vec4`（64-bit）完全ベクトル化

`convOut.byteOffset.isMultiple(of: 16)` および `output.byteOffset.isMultiple(of: 16)` をディスパッチ条件へ加え（非整列スライスは安全に逐次経路へフォールバック）、すべての入出力バッファをワイドアクセス化した。

- **Stage 1 (`gated_deltanet_chunk_prep_coopmat.comp`)**:
  - `convData4`（`vec4` `LDG.E.128`）により Q/K/V 読込命令数を 1/4 化（1 レーンが連続 4 要素を担当し `subgroupAdd(dot(qv, qv))` で L2 正規化）。
  - `packedHalf4`（`f16vec4` `STG.E.64`）により $Q_{\text{scaled}}, K_{\text{scaled}}, M_c, W_c$ のグローバル書出命令数を 1/4 化。
- **Stage 2 (`gated_deltanet_chunk_state_coopmat.comp`)**:
  - `packedHalf4`（`f16vec4` `LDG.E.64`）で $W_c, Q_{\text{scaled}}, K_{\text{scaled}}$ を 32→8 命令、$M_c$ を 8→2 命令へ削減。
  - `uIn4` / `outData4`（`vec4` `LDG/STG.E.128`）で $U_c$ 読込と $O_c$ 書出を 8→2 命令へ削減。

### 2.2 因果下三角行列の厳密ゼロ省略（数学的 100% 同一）

1. **Stage 1 Step 3（$K K^\top, Q K^\top$）**: Step 4 で参照されるのは下三角（$i \ge j$）のみ。右上 16×16 象限（`qRow = 0, qCol = 16` = Warp 1）は全 256 要素で $i < j$ のため、`if (qRow >= qCol)` で $K=128$ の 8 反復 CoopMat MMA を完全省略（Step 3 計算量 -25%）。
2. **Stage 1 Step 7（$W_c = T K_{\text{scaled}}, U_c = T V_\beta$）**: $T$ は単位下三角行列であり右上ブロック $T_{01} = T[0..15, 16..31] \equiv 0$。ループ順を `subC` 外側へ反転して `matK0`/`matV0` を `rowBlock = 0, 16` 間でレジスタ再利用しつつ、`rowBlock = 0` の `matT01 × matK1` / `matT01 × matV1` を完全省略（Step 7 MMA -25%、SMEM ロード -37.5%）。
3. **Stage 2 Step C（$O_c = Q_{\text{scaled}} S + M_c u_c$）**: $M_c$ は下三角のため `qRow == 0` では `kOff = 16` ブロック $M_{01} \equiv 0$。`if (qRow != 0u)` により `M_c × u_c` の MMA と SMEM ロードを -25% 削減。

## 3. MoE Prefill CoopMat タイル A/B 実証（すべて不採用・現行維持が最適）

| 実験構成 | `2× Q4 pp256` | `2× Q4 pp2048` | `1× IQ2 pp2048` | 判定・要因 |
| --- | ---: | ---: | ---: | --- |
| **現行（`TILE_N=64`, `BK=32`, `TILE_M=32 @ seq>=128`）＋ GDN 最適化** | **`133.00–133.16 ms` (`1,924.9 tok/s`)** | **`563.50 ms` (`3,634.5 tok/s`)** | **`869.79 ms` (`2,354.6 tok/s`)** | **最速・採用** |
| `TILE_N=32`（2 Warp = 64 スレッド、`groupsX` 8→16） | `134.20–135.29 ms` (-1.2 ms) | `566.99 ms` (-3.5 ms) | `923.49 ms` (**-53.7 ms**) | 不採用：`sA` 入力読込と `sIqGrid` 読込が 2 倍化 |
| 非融合 `Q4_K`/`Q5_K`/`IQ4_XS` の `BK=64`（SMEM `17.5 KiB`） | `134.98 ms` (-2.0 ms) | `566.91 ms` (-3.4 ms) | `867.26 ms` (+2.5 ms) | 不採用：SMEM が `16 KiB` を超え SM 占有率が 6→4 WG/SM へ低下 |
| `pp256` で `TILE_M=16`（`totalSlots > 2048` で `M32`） | `135.69 ms` (-2.7 ms) | `569.93 ms` (-6.4 ms) | `955.30 ms` (**-85.5 ms**) | 不採用：人気 Expert（>16 tok）の 2 タイル分割による重み二重読込が占有率増を上回る |

## 4. 実測結果（Windows 11, RTX 5060 Ti 16 GB, Release クリーン条件・診断環境変数すべて解除）

| モデル / 指標（`f16` KV・出力完全一致） | Phase 23-4 (`45bb812`) | **Phase 24-2** | 改善 |
| --- | ---: | ---: | ---: |
| `2× UD-Q4_K_M` **`pp256`** | `133.56–134.14 ms` (`1,908.5–1,916.7 tok/s`) | **`133.00–133.16 ms` (`1,922.5–1,924.9 tok/s`)** | **過去最高（`llama.cpp` 比 101.5%!!）** |
| `2× UD-Q4_K_M` **`pp2048`** | `567.86 ms` (`3,606.5 tok/s`) | **`563.50–565.08 ms` (`3,624.3–3,634.5 tok/s`)** | **`-4.36 ms`・過去最高（`llama.cpp` 比 157.1%!!）** |
| `1× UD-IQ2_M` **`pp256`** | `119.37 ms` (`2,144.6 tok/s`) | **`117.56–117.93 ms` (`2,170.7–2,177.6 tok/s`)** | **+1.5%・過去最高!!** |
| `1× UD-IQ2_M` **`pp2048`** | `872.84 ms` (`2,346.4 tok/s`) | **`869.79–871.23 ms` (`2,350.7–2,354.6 tok/s`)** | **過去最高!!** |
