# Tensor Core CoopMat（FlashAttention-2）による GQA-8 Prefill Attention 高速化（Dense & Sparse）

Phase 22-1 では、これまで FP32 スカラー `subgroupAdd`（SIMT）で実行されていた中〜長文 Prefill Attention（[gqa_attention_gqa8.comp](../../Shaders/glsl/gqa_attention_gqa8.comp) / [gqa_attention_sparse_gqa8.comp](../../Shaders/glsl/gqa_attention_sparse_gqa8.comp)）を、クロスベンダー `VK_KHR_cooperative_matrix`（`16×16×16` FP16→FP32 累積）による **Split-D FlashAttention-2 カーネル（[gqa_attention_gqa8_coopmat.comp](../../Shaders/glsl/gqa_attention_gqa8_coopmat.comp)）** へ刷新しました。

---

## 1. ボトルネックと設計上の課題（`headDim = 256`）

Qwen4-35B-A3B の Full Attention 層（10 層）は `numQHeads = 16, numKVHeads = 2`（GQA 比率 8）、`headDim = 256` です。

従来の `gqa_attention_gqa8` は 1 WorkGroup = 1 クエリトークン × 8 Q ヘッドだったため、256 トークンの Prefill で同一の KV キャッシュを 256 回読み直し、`Q·K^T` と `P·V` の全積和を FP32 SIMT で計算していました（`pp2560` 実測で Dense `41.4 ms` / GPU + Sparse `21.6 ms` / GPU）。

一方、Vision Encoder 向け `vision_bidirectional_attn_coopmat.comp`（`headDim = 72`）のように 1 ワープが全 `headDim` を抱える方式をそのまま `headDim = 256` へ持ち込むと、1 ワープあたり `matQ` 16 個（64 レジスタ）＋出力 `O` 16 ブロック（128 レジスタ）＝192 レジスタとなり、レジスタスピルと共有メモリ超過（`> 32 KiB`）を引き起こします。

---

## 2. Split-D 4-Warp FlashAttention-2 設計（`25.6 KiB` SMEM・スピル 0）

`headDim = 256` を **4 ワープ（128 スレッド）で 64 次元ずつ水平分割（Split-D）** することで、レジスタ消費と共有メモリを大幅に圧縮しつつ 100% Tensor Core 化を実現しました。

| 要素 | 設計値 | 狙い |
| --- | --- | --- |
| **ワープ分担** | 4 ワープ × 64 次元（`d = warpId*64 .. +64`） | 各ワープの常駐レジスタを `matQ[4]`（16 reg）＋`O[4]`（32 reg）へ圧縮しスピル 0 |
| **行ブロック `Br`** | Dense: **16 行（2 トークン × 8 GQA ヘッド）**<br>Sparse: **8 行（1 トークン × 8 GQA ヘッド＋8 行パディング）** | Dense は KV 読込量を従来のさらに 1/2（計 1/16）へ削減、`seq=256` で 256 WG 発火 |
| **列ブロック `Bc`** | **32 キー（= Wave32 レーン幅）** | Online Softmax の最大値・正規化和を `subgroupMax` / `subgroupAdd` 各 1 命令で完結 |
| **共有メモリ時分割** | `sKV`（`16.5 KiB`）を K→V で共有、`sS`（`8.0 KiB`）を `S`→`dO` で再利用 | 合計 **`25.625 KiB < 32 KiB`**（全 Vulkan 1.3 GPU で保証上限内・高占有率） |
| **Sparse 高速経路** | `compressRatio == 16` で `Bc = 32` = 正確に 2 グループ（`g0, g1`） | 32 キーにつき `selectedGroups` 読込 2 回のみ・除算/剰余を撤廃 |
| **FP16 / Q8_0 KV 共通化** | 1 テンプレートから 4 SPIR-V（Dense/Sparse × FP16/Q8_0）を生成 | `f16` KV と `q8` KV の両方で Tensor Core 経路を利用可能 |

### バリア回数の最小化（32 キーあたり 3 バリア）

1. `K` タイルロード → `barrier()` → Tensor Core `S_w = Q_w K_w^T` を `sS[warpId]` へ書き出し → `barrier()`
2. 全 4 ワープ並列 Online Softmax（`sS[0..3]` 合算 → `sP` 書き出し）＋直後に空いた `sKV` へ `V` タイルロード → **`barrier()` 1 回で `sP` と `sKV` を同時同期**
3. Tensor Core `dO_w = P V_w`（4 個の `16×16` タイル）を `sS[warpId]` 経由で FP32 レジスタ `o0..o3` へオンライン累積 → `barrier()`

### 適用閾値

- **Dense (`causalGQAAttention`)**: `seqLen >= 16 && totalKVLen > 256`（短文 `pp64` / `pp256` は Attention 自体が `< 1 ms` のため FP32 `Q` 精度と高 WG 数の `gqa_attention_gqa8` を維持）。
- **Sparse (`sparseCausalGQAAttention`)**: `seqLen >= 16`（常に `totalKVLen > 2048` でのみ呼ばれる）。

---

## 3. 実測結果（2× / 1× RTX 5060 Ti 16 GB・Release クリーン条件）

| 指標（`f16` KV） | Phase 21-4 時点 | **Phase 22-1（CoopMat FlashAttention-2）** | 改善・`llama.cpp` Vulkan 比 |
| --- | ---: | ---: | --- |
| **Dense Attention GPU 時間（`pp2560`, 40 回）** | `41.40 ms` / GPU | **`15.09 ms` / GPU** | **`2.74×` 高速化（`-26.3 ms`/GPU）!!** |
| **Sparse Attention GPU 時間（`pp2560`, 10 回）** | `21.58 ms` / GPU | **`18.78 ms` / GPU** | **`-13.0%`（KV 帯域律速近傍へ到達）** |
| **2× `UD-Q4_K_M` Prefill `pp2048`（クリーン）** | `653.1 ms` (`3,136.1 tok/s`) | **`628.49 ms` (`3,258.61 tok/s`!!)** | **`-24.6 ms` (+3.9%)・`llama.cpp` 比 140.9%!!** |
| **1× `UD-IQ2_M` Prefill `pp2048`（クリーン）** | `1,156.3 ms` (`1,771.2 tok/s`) | **`1,107.63 ms` (`1,849.0 tok/s`!!)** | **`-48.6 ms` (+4.4%)・単機 1,849 tok/s!!** |
| **2× `UD-Q4_K_M` `pp2560`（`GPU_TIMING=1` 有効時）** | `922.7 ms` (`2,774.4 tok/s`) | **`836.6 ms` (`3,060.2 tok/s`)** | **`-86.2 ms`（計測オーバーヘッド込みでも 3,060 tok/s）** |
