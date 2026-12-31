# 152. Hyper-Connections インプレース残差更新 ＆ `hc_stream_inject_rmsnorm_vec4_ms4` スカラ展開（Phase 34-4・Milestone 29 完了）

Phase 34-4（PR #225）では、Phase 34-3 完了後の GPU タイミングプロファイルで残余上位（`1× UD-IQ2_M pp2048` `15.64 ms` / `2× UD-Q4_K_M pp2048` 計 `~25 ms`）を占めていた `hc_stream_inject_rmsnorm_vec4_ms4` に対して、**L2 キャッシュフットプリント削減（インプレース残差更新）** と **スカラ展開＋`normWDtypeMode` 分岐巻き上げ** を実施し、Milestone 29（Phase 34）を完遂しました。

---

## 1. インプレース残差更新による L2 ワーキングセット -31% ＆ バッファ確保撤廃

### 背景と課題
`Qwen4Model+Forward.swift` の各層（40 層 × Attention/MoE = 80 回/チャンク）では、`HyperConnection.combineAndNorm` と `combine` が毎回新しい `outResidual` バッファ（`seq=256, hcCount=4, hiddenSize=2048, FP32` で **8.0 MiB**）を確保し、直後に旧 `hiddenStates` を解放していました。

- 非インプレース時の 1 発火あたりワーキングセット:
  - `residual`（8.0 MiB）+ `outResidual`（8.0 MiB）+ `outNormed`（8.0 MiB）+ `blockOutput`（2.0 MiB）= **26.0 MiB**
- RTX 5060 Ti の L2 キャッシュは **32 MiB** のため、26.0 MiB の同時アクセスが別バッファへの write-allocate ミスを誘発し、周辺カーネル（`Q6_K`/`Q8_0` CoopMat 等）の L2 常駐データも押し出していました。

### 最適化
- `HyperConnection.combine` および `combineAndNorm` へ `inPlace: Bool = false`（既定値 `false` で既存 API 互換を維持）を追加し、`Qwen4Model+Forward.swift` の全呼び出し箇所（`hiddenStates` が単独所有かつ直後解放される箇所）で `inPlace: true` を指定。
- これによりワーキングセットを **26.0 MiB → 18.0 MiB（-31%）** へ圧縮し、1 チャンクあたり 80 回（`pp2048` で 640 回）の 8 MiB バッファ確保／解放と write-allocate ミスを撤廃しました。
- `hc_stream_inject_rmsnorm.comp` の `hiddenSize > 2048` 2 パスフォールバックでは、`OutResidualBuf` の `writeonly` を外して 2 パス目が `outResidualData4` / `outResidualData` を再読込するよう修正し、`residual === outResidual` のインプレース実行でも 2 重加算が起きないことを保証しました。

---

## 2. `hc_stream_inject_rmsnorm_vec4_ms4` のスカラ展開・`normWDtypeMode` 巻き上げ・SMEM 削減

- `MULTI_STREAM_4`（`Wave32` 専用）から未使用の `sWarp[8]`・`sFallback[256]` を除外し、共有メモリを **`1,184 B → 128 B`** へ削減。
- `vec4 c0[4] / c1[4]` および `for (uint s = 0u; s < 4u; ++s)` をスカラ変数 `c0_0..c0_3` / `c1_0..c1_3` へ明示展開してローカルメモリスピルを抑止し、一様な `pc.normWDtypeMode == 0u` 判定を 8 回 → 1 回へ巻き上げました。
- **A/B 排除実証（512 スレッド/WG 案）**: `local_size_x = 512`（1 `vec4`/スレッドでライブレジスタを 32→16 本へ半減）も実機 A/B 比較しましたが、`1× IQ2` で `15.27 → 15.46 ms`、`2× Q4` GPU 0 で `10.46 → 10.56 ms` と 16 ワープ同期のバリア遅延が勝り、`256` スレッド版が高速であることを実証して `256` スレッド版を採用しました。

---

## 3. クリーン Release 実測まとめ（RTX 5060 Ti 16 GB・`f16` KV・Milestone 29 完了）

| モデル / 計測条件 | Phase 34-3 (PR #224) | **Phase 34-4 (PR #225)** | 改善 |
| --- | ---: | ---: | ---: |
| **1× `UD-IQ2_M` `pp64`** | `41.40 ms` (`1,545.9 tok/s`) | **`40.94 ms` (`1,563.40 tok/s`)** | **`-0.46 ms`（初の 41 ms 切り・過去最速!!）** |
| **1× `UD-IQ2_M` `pp256`** | `93.48 ms` (`2,738.5 tok/s`) | **`92.27 ms` (`2,774.43 tok/s`)** | **`-1.21 ms`（過去最速!!）** |
| **1× `UD-IQ2_M` `pp2048`** | `692.79 ms` (`2,956.2 tok/s`) | **`685.40 ms` (`2,988.04 tok/s`)** | **`-7.39 ms`（単機 ~2,990 tok/s・過去最速!!）** |
| **2× `UD-Q4_K_M` `pp64`** | `58.44 ms` (`1,095.2 tok/s`) | **`57.52 ms` (`1,112.75 tok/s`)** | **`-0.92 ms`（初の 1,100 超・142.9%!!）** |
| **2× `UD-Q4_K_M` `pp4096`** | `924.59 ms` (`4,430.1 tok/s`) | **`923.27 ms` (`4,436.40 tok/s`)** | **`-1.32 ms`（214.3%・過去最速!!）** |

> **Milestone 29（Phase 34 全 4 PR）総括**: `2× UD-Q4_K_M pp4096` **`1,018.99 → 923.27 ms`（`-95.72 ms` / +10.4%・`4,436.4 tok/s`・`llama.cpp` 比 214.3%!!）**、`pp64` **`58.44 → 57.52 ms`（`1,112.8 tok/s`・142.9%）**、`1× UD-IQ2_M pp2048` **`703.14 → 685.40 ms`（`-17.74 ms`・`2,988.0 tok/s`）**、`pp256` **`94.07 → 92.27 ms`（`2,774.4 tok/s`）**、`pp64` **`42.64 → 40.94 ms`（`1,563.4 tok/s`）** と、長文・短文のすべての Prefill 指標で歴史的記録を塗り替えました。
