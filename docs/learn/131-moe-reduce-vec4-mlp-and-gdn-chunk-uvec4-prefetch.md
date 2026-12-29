# 131. `moe_reduce_weighted_id_vec4` 9 並列 MLP ＆ GDN Chunkwise Stage 2 128-bit `uvec4` 先発行（Phase 29-3）

## 1. 背景とプロファイル分析

Phase 29-2 完了後の `pp256` 実測プロファイル（`AMATSUBAME_GPU_TIMING=1`）で、GEMM 以外に残っていた主要 Prefill カーネルは以下 2 本でした。

1. **`gated_deltanet_chunk_state_coopmat`**（`1× UD-IQ2_M` `1.84 ms`・`2× UD-Q4_K_M` 両 GPU 計 `~1.7 ms`）:
   - `packedHalf`（`W` / `Q_scaled` / `K_scaled` / `M`）のグローバル読込が 64-bit `f16vec4`（`LDG.E.64` × 26 回/チャンク）であり、かつ各ステージ（A→B→C→D）の `barrier()` 直前に同期ロードしていたため、GDDR7 / L2 遅延が Tensor Core MMA と重複していませんでした。
2. **`moe_reduce_weighted_id`**（`2× UD-Q4_K_M` GPU 0 `1.43 ms` + GPU 1 `~1.35 ms` = 計 `~2.8 ms`）:
   - スカラー 32-bit `float` で 8 WG/トークン（`pp256` で 2,048 WG）を発火し、さらに `for (i = 0..k)` 内の `if (w != 0.0)` 分岐が各 Expert 出力ロードを直列化していたため、GDDR7 実効帯域が 59%（`266 GB/s`）に留まっていました。

> 注: `Qwen4GatedDeltaNet` の `seq > 16` での `inProjQKVZBAFused` 統合は、既存設計（`Qwen4GatedDeltaNet.swift` L386）の通り `[seq, 12288]` の `splitLastDim4` コピー（12.58 MiB/層）が CoopMat 統合利得を上回るため採用せず、純粋にメモリアクセス効率を改善する上記 2 施策へ集中しました。

---

## 2. 最適化設計と実装

### 2.1 `gated_deltanet_chunk_state_coopmat.comp`（新規 SPIR-V 0・追加 VRAM 0）

- **128-bit `uvec4`（8 FP16 = `LDG.E.128`）昇格**:
  - `packedHalf` の各チャンクストライドは `13,312 FP16 = 1,664 × 16 B`（`W`/`Q`/`K` 各 512 `uvec4`、`M` 128 `uvec4`）で完全 16B アライン済みです。
  - 読込命令を `f16vec4`（64-bit）から `uvec4`（128-bit `LDG.E.128`）へ昇格し、1 スレッドあたり反復回数を `W`/`Q`/`K` 各 `8 → 4` 回、`M` `2 → 1` 回へ半減。`unpackFloat2x16`（SPIR-V ビットキャスト・0 サイクル）で `sBuf` / `sM` へ展開します。
- **4 ステージ完全パイプライン先発行（同一 `pReg[0..3]` + `mReg` 再利用）**:
  - **ループ前**: `W_0` と `M_0` を初期状態 `coopMatLoad(s00..s11)` 直前に先発行し、Step A の `storeAccToSS` 4 回と重複。
  - **Step B（`accWS = W_c * S_prev` 完了直後）**: `Q_c` を `coopMatStore(accWS)` + `uIn4` 読込 + `sU` 展開の裏で先発行。
  - **Step C（`accO = Q_c * S_prev` 完了直後）**: `K_c` を `M_c * u_c` Tensor Core MMA + `coopMatStore(accO)` + `outData4` グローバル書出の裏で先発行。
  - **Step D（`K_c` 格納後の `barrier()` 直後）**: 次チャンク `W_{c+1}` / `M_{c+1}` を 8 回の状態更新 MMA（`s00..s11 = decay * S + K_c^T * u_c`）直前に先発行。

### 2.2 `moe_reduce_weighted_id_vec4`（`Shaders/glsl/moe_reduce_weighted_id.comp` `-DVEC4_IO`、+1 `.spv`）

- `width.isMultiple(of: 4) && accum.byteOffset.isMultiple(of: 16)` 条件で 128-bit `vec4`（`LDG.E.128` / `STG.E.128`）経路を選択し、発火 WG 数を 1/4（`pp256` で `2,048 → 512` WG）へ削減。
- **`k == 8` 全非ゼロ 9 並列 MLP（Memory-Level Parallelism）高速経路**:
  - 8 個のルーティング重み `w0..w7` を先にレジスタへ読み込み、すべて非ゼロ（常駐 MoE では 100% 該当）なら `accum4` と `outputs4[0..7]` の **計 9 本の `LDG.E.128` を同時に発行** してから厳密左結合順（ビット一致）で加算します。
  - 1 つでも `w == 0.0` が含まれる場合（動的ストリーミング時の未使用スロット）は直ちに既存ループへフォールバックし、未初期化スロット（NaN 等）を一切読まない安全性を 100% 維持します。

---

## 3. 実測結果（Windows RTX 5060 Ti 16 GB・Release クリーン条件・`f16` KV・100% ビット一致）

| モデル / 指標 | Phase 29-2 時点 | Phase 29-3 | 改善・`llama.cpp` Vulkan 比 |
| --- | ---: | ---: | ---: |
| **2× `UD-Q4_K_M` `pp256` GPU sum** | GPU 0 `70.69` / GPU 1 `55.66 ms` | **GPU 0 `69.87` / GPU 1 `54.80 ms`** *(boost GPU 0: **`57.19 ms`**)* | **計 `-1.68 ms`（両 GPU とも新基準突破!!）** |
| **1× `UD-IQ2_M` `pp256` GPU sum** | `68.76 ms` | **`67.82 ms`** *(GDN Stage 2 Top 12 消滅!!)* | **`-0.94 ms`（GDN Stage 2 ~50% 短縮!!）** |
| **2× `UD-Q4_K_M` `pp64`** | `1,035.26 tok/s` (`61.82 ms`) | **`1,044.81 tok/s`** (`61.26 ms`) | **+0.9%・`134.2%`（過去最速!!）** |
| **2× `UD-Q4_K_M` `pp2048`** | `4,415.68 tok/s` (`463.80 ms`) | **`4,430.17 tok/s`** (`462.28 ms`) | **+0.3%・`191.5%`（過去最速!!）** |
| **2× `UD-Q4_K_M` `pp4096`** | `3,692.40 tok/s` (`1,109.31 ms`) | **`3,742.94 tok/s`** (`1,094.33 ms`) | **`-14.98 ms` / 初 1.10s 切り・`180.8%`!!** |
| **1× `UD-IQ2_M` `pp2048`** | `2,688.20 tok/s` (`761.85 ms`) | **`2,723.19 tok/s`** (`752.06 ms`) | **`-9.79 ms` / 単機初 2,700 超（過去最速!!）** |
