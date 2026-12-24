# 60. Decode MoE 4 ウェーブ完全融合（Shared Gate+Up+SiLU & Routed Down+SharedSigmoid+Reduce）

Phase 9-5 では、`Qwen4-35B-A3B` の 2× RTX 5060 Ti 16 GB（Vulkan）における Decode 推論をさらに詰めるため、ルーフライン解析に基づいて **MoE 層の残存ディスパッチ・パイプラインバリア・中間グローバルメモリアクセス** を徹底削減しました。

---

## 1. ルーフライン解析：なぜ「ディスパッチ／バリア削減」が最重要か

2× RTX 5060 Ti 16 GB（GDDR7 448 GB/s・連続層分割 `22/18`）で 1 トークン生成する際の主要演算の実測帯域を整理すると、以下の構造が見えてきます。

- `lm_head`（`[248320×2048] Q8_0`, 540 MB）: `1.26 ms` = **`429 GB/s`（GDDR7 理論ピークの 95.7%）**
- `in_proj`（`[12288×2048] Q8_0` × 30 層, 802 MB）: `1.86 ms` = **`431 GB/s`（GDDR7 理論ピークの 96.2%）**
- モデル全体の 1 トークンあたり総重み読込量は約 `3.1 GB`（単 GPU 連続層実行の理論下限は約 `7.3 ms`）であり、残りの `~4 ms` の大半は **約 700 回/tok の小規模ディスパッチ起動および `COMPUTE -> COMPUTE` バリア待機** が占めています。

実際、`hc_up_sigmoid_mul_mean_q8_0_4warp` を 2 列/WG → 4 列/WG へ広げた実験ではレジスタ圧増により逆に `+0.04 ms` 悪化したため不採用とし、**ディスパッチ数・バリア数・中間メモリ往復を同時に減らす 2 つの MoE 融合**に集中しました。

---

## 2. 実装した 2 つの MoE Decode 融合カーネル

### (1) `linear_q8_0_gate_up_silu_vec4.comp`（Shared Expert 融合 Gate+Up+SiLU）

`Qwen4-35B-A3B` の全 40 層にある Shared Expert（`sharedGateProj`, `sharedUpProj`: いずれも `[512×2048] Q8_0`）は、同一入力 `hiddenStates`（`[1, 2048]`）を読んで直後に `siluMul(sGate, sUp, sAct)` を行う構造です。

$$\text{sAct}[c] = \text{SiLU}\!\left(x \cdot W_{\text{gate}}[c]^T\right) \odot \left(x \cdot W_{\text{up}}[c]^T\right)$$

- `local_size_x = 128`（4 ワープ）・2 出力列/WG で Gate 2 行＋Up 2 行（計 4 行）を同時計算し、128-bit `vec4` ロードした入力 `x` を **4 倍再利用**して直接 `sAct` へ書き出します。
- 40 層分で **`sharedUp` 40 回＋`siluMul` 40 回＝80 ディスパッチ** と中間バッファ `sGate`/`sUp` 80 本を撤廃し、**`~0.55 ms → 0.18 ms`（3.1× 高速化、実効 L2 込み 495 GB/s）** を達成しました。
- さらに Wave 1 終了時点で `sAct` が確定するため、`sharedDownProj` を **Wave 2 で `moeRouterTopK` と並列実行** できるようになり、Shared Expert の計算がクリティカルパスから完全に隠蔽されます。

### (2) `linear_moe_down_reduce_dp4a.comp`（Routed Down + Shared Sigmoid Scale + Top-K Weighted Reduce）

従来は Wave 4（`sigmoidScaleRows` + `linear_<fmt>_dp4a_id` [4,096 WG、64 KiB 書込]）→ バリア 4 → Wave 5（`moe_reduce_weighted_id` [64 KiB 読込]）の 2 ウェーブ構成でした。

$$y[c] = \sigma(g_{\text{shared}}) \cdot s_{\text{out}}[c] + \sum_{k=0}^{K-1} w_k \cdot \left(\hat{a}_k \cdot W_{\text{down}}^{(e_k)}[c]^T\right)$$

- `local_size_x = 32, local_size_y = 8`（8 ワープ = 256 スレッド・Wave32）で、1 Workgroup が **連続 2 出力列（`1,024 WG` = `28.4 WG/SM`）× 全 Top-K エキスパート** を担当し、`Q4_K` / `Q5_K` / `Q6_K` / `IQ4_XS` の全 4 形式に対応します。
- 各ワープが担当エキスパートの `Q8_1` 入力を 1 回ロードして隣接 2 列へ同時先発行（メモリレベル並列化）し、末尾の共有メモリ `sSum[8][2]`（64 B）＋1 回の `barrier()` で 8 エキスパート重み付き和と $\sigma(g_{\text{shared}}) \cdot s_{\text{out}}[c]$ を一括出力します。
- 40 層分で **`sigmoidScaleRows` 40 回・`moe_reduce_weighted_id` 40 回・中間 `out[8, 2048]`（計 5.12 MiB 往復）・Wave 4→5 フルバリア 40 回** を完全撤廃し、MoE Decode 全体を **5 ウェーブ / 4 バリア → 4 ウェーブ / 3 バリア** へ圧縮しました。

---

## 3. 実機ベンチマーク結果（2× RTX 5060 Ti 16 GB・Release・クリーン条件）

`Qwen4-35B-A3B-UD-Q4_K_M`・`f16` KV・両 GPU フルブースト（診断用環境変数すべて解除）での計測結果です。

| 指標 | PR #98 (`main`) | **本 PR (#99)** | 改善 |
| --- | ---: | ---: | ---: |
| Decode `tg64` (`d=64`) | `82.12–82.24 tok/s` (`12.16 ms/tok`) | **`83.70–83.78 tok/s` (`11.94 ms/tok`)** | **`+1.9%`（12 ms 切り達成）** |
| 長文 Decode `tg32 @ d=4096` | `75.86–76.45 tok/s` (`13.08 ms/tok`) | **`76.10–77.94 tok/s` (`12.83 ms/tok`)** | **`+2.0%`（過去最高更新）** |
| Prefill `pp4096` | `1,745.7–1,766.5 tok/s` | **`1,730.8–1,775.0 tok/s` (`2,307.5 ms`)** | 同等〜微増（過去最高更新） |
| Decode GPU 合計 (`AMATSUBAME_GPU_TIMING=1`) | `11.16 ms` (`5.55 + 5.61`) | **`10.94 ms` (`5.41 + 5.53`)** | **`-0.22 ms/tok`** |
| Shared Expert Gate+Up+SiLU (40 層) | `~0.55 ms` + `siluMul` | **`0.18 ms`** (`0.10 + 0.08`) | **3.1× 高速化** |

## 4. 検証内容

- `./Shaders/compile.sh && ./Shaders/compile.sh --check`: 全 127 SPIR-V 生成・整合性 OK、新設 5 シェーダーの `OpVariable Function` ローカルスピル 0 件を確認。
- `AMATSUBAME_RUN_VULKAN_TESTS=1 AMATSUBAME_VULKAN_VALIDATION=1 VK_LAYER_VALIDATE_SYNC=1 swift test --filter "VulkanFastPathTests|VulkanQwen4ParityTests"`: 全 25 テスト通過・Validation / Sync エラー 0 件（新設テスト `phase9DecodeMoEFusedSharedGateUpAndDownReduceParity` で `Q8_0` Shared Expert＋`Q4_K`/`Q5_K`/`Q6_K`/`IQ4_XS` 全 4 形式・`topK=8`・奇数境界 `sharedInter=65` の CPU 厳密一致を検証）。
- クリーン Release 実機ベンチマークで 2 回連続実行のトークン出力 100% 一致・`nvlddmkm` エラー 0 件を確認。
