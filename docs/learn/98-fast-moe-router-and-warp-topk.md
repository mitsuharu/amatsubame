# 98. Decode MoE ルーター高速化（Wave32 1 ワープ・バリア 0 `moe_topk_warp` & 4 ワープ `vec4` Dual Router）

## 1. 背景とプロファイル分析

Phase 20 完了時点の 2× RTX 5060 Ti `AMATSUBAME_GPU_TIMING=1` 計測で、Decode 1 トークンあたり MoE ルーター周りが **合計 `1.07 ms/tok`**（全 GPU 時間の約 8%）を占めていることが判明しました：

| カーネル | GPU 0（22 層） | GPU 1（18 層） | 合計 | ボトルネックの正体 |
| --- | ---: | ---: | ---: | --- |
| `moe_topk` | `0.26 ms` (22 回) | `0.25 ms` (18 回) | **`0.51 ms`** | `local_size_x = 256` で Subgroup 未使用・毎層 **~90 回の `barrier()`** と **10 回のグローバル再読込** |
| `linear_f32` | `0.29 ms` (44 回) | `0.27 ms` (36 回) | **`0.56 ms`** | スカラー `float` 4 回読み（非 `LDG.E.128`）＋`shared_expert_gate [1×2048]` の 1 WG 別起動（40 ディスパッチ/tok） |

---

## 2. 設計と実装（A/B 検証で判明した SM 占有率の罠）

### 2.1 `moe_topk_warp.comp`（1 ワープ・`barrier()` 0 回・読込 1 回）

`numExperts <= 256`（`Qwen4-35B-A3B` は 256）かつ Wave32 環境では、1 トークン = 1 ワープ（32 レーン）で完結できます：

1. 各レーンが最大 8 要素（`e = tid + i * 32`）を **1 回だけ** グローバルメモリからレジスタ `vals[8]` へ読み込み、ビットマスク `validMask` / `availMask` を生成。
2. `maxVal = subgroupMax(localMax)` と `sumExp = subgroupAdd(localSum)` を共有メモリ・`barrier()` ゼロで算出。
3. Top-K 選択（`k = 0 ..< topK`）では、`winVal = subgroupMax(...)` で最大値を取り、`candIdx = (hasCand && bestVal == winVal) ? bestIdx : 0xFFFFFFFFu` の **`picked = subgroupMin(candIdx)`** を取ることで、**同値時の最小インデックス優先タイブレークと全 NaN フォールバックを既存 `moe_topk.comp` と 100% 厳密一致させながら `barrier()` を 0 回へ削減**。

非 Wave32 環境（Lavapipe 等）や `numExperts > 256` では既存の `moe_topk.comp` へ自動フォールバックします。

### 2.2 `linear_f32_vec4.comp` & `_dual`（4 ワープ/列・`LDG.E.128`・4 行共有・Dual 融合）

初版では 1 ワープ/列（`local_size_x = 32, local_size_y = 2` → 256 列で 256 ワープ = 7.1 ワープ/SM）を試しましたが、実機計測で **`0.67 ms`（旧 `0.56 ms` より +0.11 ms 悪化）** となりました。36 SM に対して 7.1 ワープ/SM では GDDR7 メモリ遅延を隠蔽できなかったためです。

そこで **4 ワープ/列（`local_size_x = 128` → 256 列で 1,024 ワープ = 28.4 ワープ/SM）** へ戻しつつ以下を組み合わせました：

1. **真の 128-bit `LDG.E.128`（`vec4 xData4[]`, `vec4 wData4[]`）＋2 回先発行アンロール**
2. **MTP 検証バッチ（`rows = 2..4`）向け 4 行重み共有**: 1 回の `wData4` 読込を最大 4 行で再利用し、MTP `draft=3`（`seq=4`）のルーター重み帯域を **4 分の 1** へ削減。
3. **Decode Wave 1 の Dual 融合（`linear_f32_vec4_dual`）**: `outCol == numExperts` の追加 1 WG（計 257 WG）で `shared_expert_gate [1×2048]` を同一ディスパッチ内で同時算出し、毎層 1 WG だけ起動していた 40 ディスパッチ/tok を撤廃。

---

## 3. 実機ベンチマーク結果（2× RTX 5060 Ti・Release クリーン条件・`f16` KV）

| 指標 | Phase 20 完了時点 | **Phase 21-1** | 改善 |
| --- | ---: | ---: | --- |
| **Decode `tg64 @ d=64`** | `85.76 tok/s` (`11.66 ms/tok`) | **`87.35–87.39 tok/s`** (`11.44–11.45 ms/tok`) | **+1.63 tok/s（`llama.cpp` Vulkan 比 103.2%!!）** |
| **Decode MTP `draft=3` (`pp64`)** | `130.97 tok/s` (`7.64 ms/tok`) | **`140.32–140.67 tok/s`** (`7.11–7.13 ms/tok`) | **+9.70 tok/s（+7.4%・140 tok/s 突破!!）** |
| **Prefill `pp64`** | `797.4 tok/s` (`80.26 ms`) | **`827.4 tok/s`** (`77.35 ms`) | **+3.8%（`llama.cpp` 比 106.3%!!）** |
| **Prefill `pp256`** | `1,795.2 tok/s` (`142.6 ms`) | **`1,811.5 tok/s`** (`141.3 ms`) | **+0.9%（`llama.cpp` 比 95.5%）** |
| **Prefill `pp2048`** | `2,916.2–2,921.7 tok/s` | **`2,924.0 tok/s`** (`700.4 ms`) | **維持（`llama.cpp` 比 126.4%!!）** |

- `AMATSUBAME_GPU_TIMING=1`: `moe_topk_warp` は両 GPU の Top 12 から完全消滅（`0.51 ms → < 0.08 ms`）、`linear_f32_vec4_dual` は `0.56 ms → 0.39 ms`（GPU 0 `0.21 ms` + GPU 1 `0.18 ms`、-40 ディスパッチ/tok）。
- `tg64` と `MTP draft=3` は 64/64 トークン完全一致を確認。
