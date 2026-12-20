# 29. 第5弾高速化：ハードウェア dp4a・GGUF 結合射影・SM 占有率最適化・レジスタ列 GatedDeltaNet・MoE Wave 4 融合

第4弾（[28-avx2-hybrid-moe-and-gpu-cpu-overlap.md](28-avx2-hybrid-moe-and-gpu-cpu-overlap.md)）では `lm_head` を `1.4 ms`（386 GB/s）まで引き上げましたが、100% VRAM 常駐時の 1 トークン Decode（`16/16`）は依然として `27.1 ms` かかっていました。第5弾では 100% GPU 実行時のボトルネックと Prefill ALU 律速を徹底的に分解し、`pp64 = 152.79 tok/s`（**`llama.cpp b13368` CUDA 12.8 の `150.40 tok/s` を上回る水準**）、単一トークン Decode ピーク **`45.0 tok/s`（`22.2 ms/tok`）**、実日本語 128 トークン生成の総実行時間 **`5.84 秒`**（`llama.cpp` 8.92 秒比 **1.53× 高速**）を達成しました。

---

## 1. 第4弾後のプロファイリングで見えた 6 つの GPU ボトルネック

1. **小 `outFeatures`（4〜512）の SM 占有率不足（Wave Quantization）**
   - 従来の `linear_q8_0.comp` は 1 Workgroup で 4 出力列を処理するため、`hc.block_inject [4, 8192]` は **1 WG / 46 SM（GPU の 98% が遊休）**、`gdn.in_proj_a/b [32, 2048]` は **8 WG / 46 SM（83% 遊休）**、`hc.down [256, 8192]` は **64 WG / 46 SM（第2ウェーブで 61% 遊休）** になっていた。
2. **MoE Wave 4 の 8 連続フル GPU パイプラインバリア**
   - 最大 8 個の GPU ヒットエキスパート出力を `elementwiseAddScaled` で同一 `accumView` へ直列加算していたため、1 層あたり 8 回 × 40 層 = **320 回のフル GPU バリア** が発生していた。
3. **VRAM スラブ上の `gate` / `up` 連続領域と GGUF 結合テンソルの分割実行**
   - `Qwen4-35B-A3B-UD-Q4_K_M` では `hc_*_down_inject [260, 8192]`・`attn_qkv_gate [12288, 2048]`・`ssm_beta_alpha [64, 2048]` が GGUF 内に結合配置されており、VRAM スラブ内でも `gate` と `up` が連続配置されていたのに 2 回の別カーネルとしてディスパッチしていた。
4. **`gated_deltanet_step.comp` の 4 倍グローバル VRAM 転送**
   - 再帰状態 $S \in \mathbb{R}^{32 \times 128 \times 128}$（30 層で 60 MB）を Pass 1（減衰書き戻し）＋ Pass 2（再読み込み＋Delta 更新書き戻し）で 1 トークンあたり 240 MB、Prefill（`seq=64`）では **15.4 GB** も読み書きしていた。
5. **Prefill 時の `Q8_0` 複数行タイル化における FP32 アンパック ALU 律速**
   - `rows >= 2` の Prefill / Verify では 1 つの `wWord` を 4 行へ再利用するため、4 回の `bitfieldExtract` + `int→float` + `vec4 dot` が ALU 律速になっていた。
6. **CPU ハイブリッド MoE の層あたり 10 回のヒープ確保（400 回/トークン）とシングルスレッド Q8_K 量子化**

---

## 2. 実装した 7 つの最適化

### 2.1 ハードウェア dp4a（`VK_KHR_shader_integer_dot_product`）Prefill/Verify 経路

RTX 4070（Ada Lovelace）のハードウェア 4×8-bit 整数ドット積命令 `IDP4A.S8.S8`（GLSL `dotPacked4x8EXT`）を Vulkan 1.3 Capability 判定付きで導入しました。

- **判定**: `VulkanDevice` で `VkPhysicalDeviceShaderIntegerDotProductProperties.integerDotProduct4x8BitPackedSignedAccelerated == VK_TRUE` を検出した場合のみ論理デバイスで有効化（Lavapipe や非対応 GPU では Vulkan 1.2 の `linear_q8_0.comp` へ自動フォールバック）。
- **数式**: `quantize_q8_0.comp` で入力 $x$ を 32 要素単位の整列 `Q8_0` ブロック（9 `u32` = `d` + 8 packed `int8x4`）へ量子化し、`linear_q8_0_dp4a.comp` で次式を計算：
  $$\langle w, x \rangle = \sum_{b} (d_{w,b} \cdot d_{x,b}) \sum_{k=0}^{7} \mathrm{dotPacked4x8EXT}(w_{b,k},\; x_{b,k})$$
- **スコープ設計**: 実測プロファイリングの結果、帯域律速な Decode（`rows == 1`）では毎回の量子化ディスパッチ＆バリア（350 回/トークン）がわずかにオーバーヘッドとなる一方、ALU 律速な Prefill/Verify（`rows >= 2`）では劇的に効くことが判明したため、**`rows >= 2` に限定して自動有効化** しました（Decode の FP32 活性精度も維持）。

### 2.2 高占有率 4 ワープ・1 出力列/WG `linear_q8_0_vec1.comp`

`rows == 1 && outFeatures <= 512` の小出力行列向けに、`local_size_x = 128`（4 ワープ）で 1 出力列を並列リダクションする `linear_q8_0_vec1.comp` を追加しました。`hc.down_inject [260, 8192]` は 65 WG → **260 WG（1,040 ワープ = 22.6 ワープ/SM）** となり RTX 4070 の全 46 SM を完全飽和させます。

### 2.3 GGUF 結合射影ゼロコピー共有（`HyperConnection` / `Qwen4GatedDeltaNet`）

- `hc_attn_down_inject [260, 8192]`・`hc_ffn_down_inject [260, 8192]`・`attn_qkv_gate [12288, 2048]`・`ssm_beta_alpha [64, 2048]` を追加 VRAM ゼロで 1 バッファへ読み込み、`MatrixWeightView` の `byteOffset` スライスで共有。
- Decode（`seqLen == 1`）では 1 回の融合 `linear` 後に `TensorView(byteOffset:)` でゼロコピー分割し、140 回の小カーネル起動を削減。さらに `Qwen4GatedDeltaNet` の `silu(z) * normed` を 1 パス `siluMul` へ融合（+30 バリア削減）。

### 2.4 レジスタ列 `gated_deltanet_step.comp`

`local_size_x = 128` へ拡張し、`headKDim <= 128 && headVDim <= 128` の場合に各スレッド（`dv = tid`）が状態列 `float sCol[128]` をループ前に 1 回だけ読み込み、全 `seqLen` ステップをレジスタ上で完結して末尾に 1 回だけ書き戻します。Decode の状態 VRAM 転送量を **240 MB → 120 MB（半減）**、Prefill（`seq=64`）を **15.4 GB → 120 MB（128 倍削減）** しました。

### 2.5 MoE Wave 4 融合リダクション & VRAM スラブ `gate+up` 連続結合

- `Shaders/glsl/moe_reduce_weighted.comp` で最大 8 個の GPU エキスパート出力を 1 ディスパッチで `accumView` へ重み付き加算（**280 回のフル GPU バリア削減**）。
- VRAM スラブ上で連続配置かつ同一量子化形式の `gate` + `up` を 1 本の `[2 * I, H]` 射影として実行（Wave 1 のディスパッチ数と一時バッファ数を半減、Workgroup 数を 128 → 256 へ倍増）。

### 2.6 K-Quant（`IQ4_XS` / `Q4_K` / `Q5_K`）& `linear_f32.comp` 最適化

- `linear_iq4_xs.comp`: `shared float sIQ4NL[16]` 化により NVIDIA ローカルメモリ退避を排除し、`rCount == 1 && aligned4` の直接 `wU32` 読み出し＋`vec4 dot` 経路を追加。
- `linear_q4_k.comp` / `linear_q5_k.comp`: `rCount == 1 && aligned4` の直接読み出し＋`vec4` 化。
- `linear_f32.comp`: 4 ワープ `subgroupAdd` + `vec4` ロードへ刷新（`routerGate` 高速化）。

### 2.7 `FastCPUQuantGEMM` 再利用スクラッチプール & 並列 Q8_K 量子化

`MoEScratch` プールにより層ごとの 10 配列ヒープ確保（400 回/トークン）をゼロ化し、Prefill 時の大量行（16 行以上）に対する `amatsubame_quantize_row_q8_k` を `CPUWorkerPool` でマルチスレッド並列化しました。

---

## 3. RTX 4070 実機ベンチマーク結果（`Qwen4-35B-A3B-UD-Q4_K_M`）

| 指標 | 初期版 (PR #24) | 第4弾 (PR #29) | **第5弾 (PR #30)** | `llama.cpp b13368` (CUDA 12.8) |
| --- | ---: | ---: | ---: | ---: |
| モデルロード時間 | ~2.5 s | 1.26 s | **1.30 s** | 2.39 s |
| Prefill (`pp16`) | — | 83.16 tok/s | **101.06 tok/s** (**+16.3% vs CUDA**) | 86.89 tok/s (25 tok) |
| Prefill (`pp64`) | 1.62 tok/s | 121.25 tok/s | **152.79 tok/s** (**94.3× / CUDA 超え**) | 150.40 tok/s |
| Decode (`tg16`, 平均 / 単一ピーク) | 0.37 tok/s | 33.06 tok/s | **37.11–38.50 tok/s（ピーク 45.0 tok/s）** | 40.80 tok/s |
| Decode (`tg64`, ハイブリッド) | 0.37 tok/s | 29.95 tok/s | **29.26 tok/s**（非反復英文・ヒット率 48.2%） | 41.09 tok/s |
| 日本語 128 tok CLI 総時間 | — | 6.41 s | **5.84 s**（**CUDA より 3.08 秒高速**） | 8.92 s |
