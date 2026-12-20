# 28. 第4弾高速化：AVX2 Q8_K ハイブリッド MoE・スピンバリア・GPU/CPU 非同期並列重複・VRAM 帯域最適化

第3弾（[27-batched-upload-gpu-topk-and-real-mtp.md](27-batched-upload-gpu-topk-and-real-mtp.md)）では、GPU ステージングバッチ化・GPU Top-K・実モデル MTP により `pp64 = 67.55 tok/s`、`tg16 = 27.09 tok/s`、`tg64 = 23.80 tok/s` まで到達しました。しかし、`llama.cpp b13368`（CUDA 12.8）の `pp64 = 150.40 tok/s`、`tg64 = 41.09 tok/s` と比較すると、依然として 1.7〜2.2 倍の差がありました。

第4弾では、ハードウェアの物理帯域（RTX 4070 VRAM `504 GB/s`・Ryzen 7 5700X DDR4 `~28 GB/s`・PCIe 4.0 x16 `~24 GB/s`）から逆算したプロファイリングに基づき、CPU 側・GPU 側・ホスト転送のすべてを根本から刷新しました。

---

## 1. 物理帯域プロファイリングで見えた 5 つのボトルネック

実モデル `Qwen4-35B-A3B-UD-Q4_K_M`（全 40 層・256 Experts Top-8・`Q8_0` 693 テンソル）の 1 トークン生成あたりのデータ移動量を分解すると、以下の 5 つが支配的でした。

1. **VRAM スラブ枯渇後の PCIe DMA スラッシング（`dma-fallback`）**
   - 3,639 スラブ（全 10,240 エキスパートの 35.5%）が埋まると、1 ミスあたり `1.84 MiB` の PCIe DMA 転送と LRU 追い出しが発生し、Prefill や長文生成で PCIe が飽和していた。
2. **CPU 側量子化行列積の計算律速と ARC 競合**
   - Swift `SIMD8<Float>` 経路は 1 要素ごとに FP32 展開するため計算律速になりやすく、さらにベースライン `x86_64` ビルドでは `SIMD8.addProduct` が `libm fmaf()` 呼び出しへ展開されていた。
   - 8 コア並列での `NSCondition`（Linux `futex`）による層あたり 2 回 × 40 層 = 80 バリア/トークンが ~13 ms のスリープ/起床オーバーヘッドを生んでいた。
3. **`downloadStagingBuffer` の Write-Combining（非キャッシュ）読み出しストール**
   - `VulkanDevice` のダウンロード用ステージングバッファが `VK_MEMORY_PROPERTY_HOST_CACHED_BIT` なしで確保されていたため、CPU が `lm_head` の出力ロジット（`248,320 × 4B = 993 KB`）や 40 層分の `hiddenStates` を非キャッシュ WC メモリから読み出すだけで 1 トークンあたり **約 4〜5 ms** ストールしていた。
4. **`linear_q8_0.comp` の 34 バイト非整列読み出しとワープ発散**
   - `Qwen4-35B-A3B-UD-Q4_K_M` の非 MoE 重み（`lm_head` 540 MB + Hyper-Connections + GatedDeltaNet + Sparse Attention + Shared Expert = 合計約 `2.4 GB/tok`）はすべて `Q8_0`（32 要素 = 34 バイト）であり、`linear_q8_0.comp` が RTX 4070 帯域の 20%（`~105 GB/s`）しか引き出せていなかった。
5. **GPU と CPU の完全直列化 & Hyper-Connections の過剰バリア**
   - GPU の VRAM ヒットエキスパート（Wave 1–4）がコマンドバッファに積まれたまま未送信の状態で CPU ミスエキスパートを実行していたため、GPU 使用率が 43% に留まっていた。
   - また `HyperConnection.mix` が 1 回あたり 12 ディスパッチ・11 フルバリアを発行し、80 回/トークンで 960 ディスパッチ・880 バリアになっていた。

---

## 2. 実装した 6 つの最適化

### 2.1 `hybridWarmupCPU` オフロード戦略（ゼロ追い出し・59% VRAM ヒット）

`ExpertMissStrategy.hybridWarmupCPU`（CLI `--miss-strategy hybrid-warmup`、新既定値）を導入しました。

- **動作**: 空きスラブ（RTX 4070 では 3,639 スラブ）が残っている間は初出エキスパートを VRAM へ DMA 配置してウォームアップし、満杯になった後は **追い出し（Eviction）を一切行わず**、ミスしたエキスパートを即座にマルチスレッド AVX2 CPU で計算する。
- **効果**: `llama.cpp` の静的レイヤー固定（先頭 14 層固定 = 35% ヒット）に対し、プロンプト実行でホットなエキスパートを全 40 層から自然に保持できるため **55〜75% の VRAM ヒット率** を維持しながら PCIe DMA スラッシングをゼロ化できる。

### 2.2 自前 C11 AVX2+FMA+F16C `Q8_K` 融合内積カーネル（`CAmatsubameSIMD`）

外部推論ランタイムに一切依存せず、標準 C11 + 実行時 CPUID 判定（`amatsubame_simd_has_avx2()`）と `__attribute__((target("avx2,fma,f16c")))` による自前モジュール `Sources/CAmatsubameSIMD` を実装しました（ARM64 / 非 AVX2 環境では既存のポータブル Swift SIMD8 経路へ自動フォールバック）。

入力活性ベクトル $x \in \mathbb{R}^{256}$ を GGML 互換の `Q8_K` ブロック（スケール $d_x = \max_i |x_i| / 127$、量子化値 $q_{x,i} = \mathrm{round}(x_i / d_x) \in [-127, 127]$、16 要素ブロック和 $\mathrm{bsums}_k$）へ 1 回だけ量子化することで、重みブロックとの内積を 8-bit 整数 SIMD 命令だけで実行できます：

$$\langle w, x \rangle \approx d_w \cdot d_x \sum_{ib=0}^{7} s_{ib} \cdot \left( \sum_{j=0}^{31} \mathrm{sign}(w_j) |w_j| \cdot q_{x,j} \right)$$

- **`IQ4_XS`**: `vpshufb`（`_mm256_shuffle_epi8`）で 16 エントリ非線形 LUT を 32 要素同時ルックアップし、`vpsignb` + `vpmaddubsw` + `vpmaddwd` で 256 要素ブロック全体を 1 本の `__m256i` に整数累積し、水平和（`hsum`）をブロック末尾の 1 回に削減。
- **`Q4_K` / `Q5_K` / `Q6_K` / `Q8_0`**: 同様に `vpmaddubsw` + `vpmaddwd` と `bsums` による最小値補正を実装し、さらにデコード（`rows == 1`）専用のレジスタ特化関数（`*_r1_avx2`）とスレッド担当範囲一括実行関数（`amatsubame_avx2_moe_wave1_range` / `wave2_range`）により Swift↔C FFI 呼び出しを 36 万回/トークンから **16 回/層** へ削減。
- 単体マイクロベンチマーク（Ryzen 7 5700X）で **`27.97 GB/s`** を達成し、DDR4 の実効読み出し上限（~28 GB/s）を 100% 飽和。

### 2.3 キャッシュライン分離・ロックフリースピン後スリープバリア（`CPUWorkerPool`）

`amatsubame_barrier_state` の `generation`・`remaining`・`sleeping_workers` をそれぞれ 64 バイトキャッシュラインへ分離して偽共有を排除し、C11 アトミック（`__ATOMIC_SEQ_CST` / Windows `Interlocked*`）による **Spin-then-Park バリア** を実装しました。

- 推論中の連続 80 バリア/トークンは `pause` / `yield` スピンで **~0.5 µs** で同期（カーネル `futex` ゼロ）。
- スピン上限を超えたアイドル時は Dekker 順序（SEQ_CST）で起床取りこぼしを防ぎつつ `NSCondition` へ自動スリープし、待機中の CPU 使用率を 0% に保つ。

### 2.4 `HOST_CACHED` ダウンロードステージング + 2 ブロックペア展開 `linear_q8_0.comp`

1. **`VK_MEMORY_PROPERTY_HOST_CACHED_BIT` 追加**: `VulkanDevice.ensureDownloadStagingLocked` の優先メモリ型に `HOST_CACHED_BIT` を追加し、`lm_head` ロジット（1 MB）や `hiddenStates` の読み出しを非キャッシュ WC メモリ（~250 MB/s）から L1/L2/L3 キャッシュ経由（40+ GB/s）へ高速化。
2. **`linear_q8_0.comp` の 2 ブロック（68B = 17 `u32`）ペア展開**:
   - 連続 2 ブロック（68 バイト）は常に 4 バイト整列するため、1 ペアを 8 レーンで分担（32 スレッドワープが 4 ペア = 128 バイトを完全コアレス読み出し）。
   - 全 32 スレッドが偶数ブロック → 奇数ブロックを同一制御パスで処理するため **分岐・ワープ発散が完全ゼロ** となり、さらに `bitfieldExtract(int(w), shift, 8)`（NVIDIA `BFE.S32` 1 命令）と `vec4` `dot` を組み合わせて `lm_head`（540 MB）が **`5.2–7.1 ms → 1.4 ms`（実効 386 GB/s = 理論帯域の 77%）** へ劇的に短縮。

### 2.5 2 スロット非同期コマンドリングによる GPU + CPU 真の並列重複

`VulkanDevice` に 2 スロットのコマンドバッファ・フェンス・32 MiB ステージング 2 分割・`2 × 512` ディスクリプタリングを導入し、`ComputeBackend.kickPendingWork()` を実装しました。

```
従来（直列）:
  CPU: [Record Wave 1-4] ────────► [CPU MoE 0.35ms] ──► [Record L+1] ──► [Wait GPU 0.45ms]
  GPU: (idle ────────────────────► idle)            ──► [Run L Wave 1-4 + L+1 Non-MoE 0.45ms]

第4弾（2 スロット非同期重複）:
  CPU: [Record Wave 1-4] ─kick─► [CPU MoE 0.35ms] ──► [Record L+1] ──► [Wait GPU 0.30ms]
  GPU:                   └─────► [Run L Wave 1-4 0.14ms] ──► [Run L+1 Non-MoE 0.30ms]
```

- `kickPendingWork()` で GPU の VRAM ヒットエキスパートをフェンス待ちせず即座に `vkQueueSubmit` し、裏で RTX 4070 が計算している間に Ryzen 7 5700X がミスエキスパートを計算。
- 結果として GPU MoE の実行時間（~5 ms/トークン）が CPU MoE の裏へ完全に隠蔽され、さらに `VulkanPipeline.dispatch` の `withUnsafeTemporaryAllocation` 化でディスパッチごとの Swift ヒープ確保もゼロ化。

### 2.6 `HyperConnection.mix` カーネル融合

- `Shaders/glsl/elementwise_unary.comp` に `op=3`（`SiLU(x * scale)`）と `op=4`（`postScale * Sigmoid(x * scale)`）を追加。
- 新規シェーダー `Shaders/glsl/hc_sigmoid_mul_reduce.comp` で `sigmoid(upRaw) * normed` と 4 ストリーム平均を 1 パス融合。
- `HyperConnection.mix`（1 トークンあたり 80 回実行）を **12 ディスパッチ / 11 GPU バリア → 6 ディスパッチ / 4 GPU バリア** へ半減（1 トークンあたり 480 ディスパッチ・560 バリア削減）。

---

## 3. RTX 4070 実機ベンチマーク結果（`Qwen4-35B-A3B-UD-Q4_K_M`）

測定環境: NVIDIA GeForce RTX 4070（12 GB VRAM, 504 GB/s）+ AMD Ryzen 7 5700X（8C/16T, AVX2/FMA/F16C, ~28 GB/s DDR4）+ 60 GiB RAM（Ubuntu 26.04 LTS）

### 3.1 `amatsubame` 最適化の推移

| 段階 | ロード時間 | Prefill (`pp16`) | Prefill (`pp64`) | Decode (`tg16`) | Decode (`tg64`) | 初期比（Decode） |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 初期版（PR #24） | ~2.5 s | — | 1.62 tok/s | 0.37 tok/s | 0.37 tok/s | 1.0× |
| 第2弾（PR #27） | ~1.4 s | — | 21.67 tok/s | 20.14 tok/s | — | 54.4× |
| 第3弾（PR #28） | 1.05 s | 20.03 tok/s | 67.55 tok/s | 27.09 tok/s | 23.80 tok/s | 73.2× |
| **第4弾（PR #29）** | **1.26 s** | **83.16 tok/s** | **121.25 tok/s** | **33.06 tok/s** | **29.95 tok/s** | **89.4×（`tg16`）** |

### 3.2 `llama.cpp b13368`（CUDA 12.8）との直接比較

| 指標 | `amatsubame`（Swift 6 + Vulkan 1.2 + C11 AVX2） | `llama.cpp b13368`（C++ + CUDA 12.8） | 比率 / 備考 |
| --- | ---: | ---: | --- |
| モデルロード時間 | **1.26 s** | 2.39 s | **`amatsubame` が 1.90× 高速** |
| Prefill (`pp16` / 短文) | **83.16 tok/s** | 86.89 tok/s（25 tok） | **CUDA の 95.7%** |
| Prefill (`pp64`) | **121.25 tok/s** | 150.40 tok/s | **CUDA の 80.6%** |
| Decode (`tg16`) | **33.06 tok/s** | 40.80 tok/s | **CUDA の 81.0%** |
| Decode (`tg64`) | **29.95 tok/s** | 41.09 tok/s | **CUDA の 72.9%** |
| 実日本語 128 トークン生成（CLI 起動〜完了総時間） | **6.41 s** | 8.92 s | **`amatsubame` が 2.51 秒高速**（ロード＋`-fit` 試算含む） |

> 注: `llama.cpp b13368` は `-fit on -fitt 1024 -ctk q8_0 -ctv q8_0`（CUDA 12.8 + FP16/Q8 KV）での実測値、`amatsubame` は既定の `--backend vulkan --miss-strategy hybrid-warmup`（Vulkan 1.2 + F32 KV）での実測値です。

---

## 4. 今後の伸びしろ（第5弾以降）

- **GatedDeltaNet / Shared Expert / QKV 射影の融合と Q8_0 dp4a（`VK_KHR_shader_integer_dot_product`）**: 現在の 1 層 GPU 待ち `0.30 ms`（40 層で `12 ms`）は `Q8_0` の FP32 内積と GDN 内の小ディスパッチ群が占めており、入力を GPU 上で Q8_1 化して 8-bit 整数ドット積（`dotPacked4x8EXT`）と融合射影（`qkvz` 結合）へ進めることで、単一トークン Decode でも `40 tok/s` 超が視野に入ります。
- **MTP ドラフト検証時の CPU バッチ最適化**: 現在は合成プロンプトや短文で受容率 52% 前後ですが、自然文長文かつ MTP ドラフト時の VRAM ヒット優先化を組み合わせることでさらなる実効スループット向上が期待できます。
