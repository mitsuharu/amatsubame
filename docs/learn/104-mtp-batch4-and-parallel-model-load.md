# 104. MTP 検証バッチ（`seq=2..4`）並列融合 & Windows `ReadFile` 直接ステージング転送

Phase 22-4（PR #176）では、MTP 投機的デコードの検証バッチ（`seq=2..4`）のカーネル並列化・重み共有、および Windows 環境におけるモデルロード時間・ホストメモリ消費（`host_rss`）の抜本改善を行いました。

---

## 1. MTP 検証バッチ（`seq=2..4`）のボトルネックと最適化

`AMATSUBAME_GPU_TIMING=1` で `MTP draft=3`（`seq=4` 検証ステップ）を計測した結果、単発 Decode（`seq=1`）では既に融合済みの経路が `seq=2..4` で非融合フォールバックへ落ちており、以下のボトルネックが残っていました。

1. **`linear_iq4_xs_dp4a_gate_up_grouped_id`（GPU 0 8 層 = `1.49–2.34 ms`）**:
   - 1 ワード（8 ニブル）ごとに 40 命令の分岐 ALU（`lutU8`）で非線形 LUT を展開し、さらに Gate と Up で同一の `xQ8` ブロックを 2 回読み込んでいました。
   - **改善**: `gl_SubgroupSize >= 16 && (outColBase + 3) < outFeatures` の一様ワープでは 1 命令 `subgroupShuffle` で LUT 展開する `unpackIQ4WordShfl`（Wave<16 / 端数向け `lutU8` フォールバック完備）を導入し、さらに `rCount = 2..4` で `xQ8` をレジスタ保持して Gate/Up 間で再利用しました。
   - **効果**: `1.49–2.34 ms → 0.45–0.49 ms`（**3.3×〜4.8× 高速化!!**）。
   - *（※ `Q4_K` / `Q5_K` にも同様の `xQ8` レジスタ保持を試しましたが、20 レジスタ増による占有率低下で逆に `+22 ms` 悪化することを A/B 実証したため不採用とし、`IQ4_XS` のみ採用しました。）*
2. **`moe_group_tiles` の `vkCmdDispatchIndirect` 化**:
   - `tiles[1..6]` の未使用パディング領域へ `VkDispatchIndirectCommand`（Gate+Up 用オフセット 4 B、Down 用オフセット 16 B）を書き出し、`dp4a_gate_up_grouped_id` / `dp4a_grouped_id` を実アクティブタイル数だけで間接起動して空タイル WG を一掃しました。
3. **`Qwen4SparseMoE` `seq=2..4` 並列ウェーブ融合（`forwardIndirectMoEBatch4`）**:
   - `linear_q8_0_gate_up_silu_vec4.comp` を `rows = 1..4` 重み共有へ拡張し、既存の `linear_f32_vec4_dual`（`routerGate + sharedExpertGate` 融合）と組み合わせて、Wave 1 で `dualRouter + sharedGateUpSiLU + quantize_q8_1`、Wave 2 で `sharedDown + moeRouterTopK`、Wave 3 で `sigmoidScaleRows + moe_group_tiles` を完全並列実行しました。
   - 検証ステップあたり **120 ディスパッチ・80 一時バッファ・120+ バリア**を削減し、`linear_f32_vec4_dual` は Top 12 から消滅、`linear_q8_0_gate_up_silu_vec4` は `0.79 (+silu) → 0.63 ms` へ短縮。
4. **`linear_q8_0_2col_vec4` の `rows = 1..4` 重み共有拡張**:
   - `outFeatures = 1024..4096`（`out_proj [2048×4096]` 等）の 2 列/ワープ経路を `rows = 1..4` へ拡張し、`[2048×4096]` を **`1.60 → 1.19 ms`（-26%）** へ短縮。
   - *（※ `hc_up_sigmoid_mul_mean_q8_0_4warp` の `seq=2..4` 化も実装・検証しましたが、4 行ループに伴う 7 回の `barrier()` がバリア 0 の `linear_q8_0_vec4` より `+0.16 ms` 遅く、かつ加算順変化で合成入力の 1-ULP タイに影響したため、A/B 実測に基づき `seqLen == 1` 専用を維持しました。）*

---

## 2. Windows モデルロード高速化 & ホスト RAM `-98%` 削減

### 2.1 Windows `MapViewOfFile` 4 KiB ソフトページフォルトの壁

Windows 環境でのマイクロベンチマーク（実モデル `UD-Q4_K_M` 4 GiB 読込、OS ページキャッシュ常駐時）により、モデルロードが遅くかつ `host_rss` が 23 GiB まで膨らむ根本原因が **Windows カーネルの `MmWorkingSetLock`（4 KiB ソフトページフォルト競合）** であることを実証しました。

| 読込方式（Windows 実測・4 GiB） | 所要時間 | 実効スループット | 特徴 |
| --- | ---: | ---: | --- |
| `MapViewOfFile` + `memcpy` (1t) | `1,491 ms` | `2.88 GB/s` | 105 万回の 4 KiB ソフトページフォルト＋RSS 膨張 |
| `MapViewOfFile` + `PrefetchVirtualMemory` (1t) | `1,657 ms` | `2.59 GB/s` | syscall 追加分だけむしろ微減 |
| **`ReadFile` 直接読込 (1t)** | **`513 ms`** | **`8.37 GB/s`** | **3.0× 高速・ページフォルト 0・RSS 増 0** |
| **`ReadFile` 直接読込 (2t 並列)** | **`416 ms`** | **`10.30 GB/s`** | **3.6× 高速・ページフォルト 0・RSS 増 0** |

### 2.2 実装した 3 つの改善

1. **プール済み Win32 `ReadFile` → Vulkan 永続ステージング直接転送（`MappedFile.readDirect` + `VulkanDevice.uploadFromDirectReader`）**:
   - `MappedFile` にスレッド安全な Win32 `HANDLE` プールと `readDirect(offset:into:count:)` を追加し、`WeightLoader` / `Qwen4SparseMoE` の `>= 1 MiB` テンソル（モデル全体の 99% 以上）を `MapViewOfFile` へ触れずに `64 MiB`（2×32 MiB）ダブルバッファリング Vulkan ステージングへ直接 `ReadFile` します。
   - ステージングメモリには `VK_MEMORY_PROPERTY_HOST_CACHED_BIT` を優先指定し、CPU 書き込みと PCIe DMA 読み出しを高速化しました。
   - 非 `ReadFile` 経路（`upload`）でも `>= 4 MiB` チャンクを最大 4 スレッド並列 `memcpy` 化しています。
2. **2× GPU 時の `embed_tokens`（540 MB × 2 = 1.08 GB）並列ロード化**:
   - 従来 `Qwen4Model.init` の並列スレッド起動前に直列転送していた `embed_tokens` を各 GPU ワーカースレッド内へ移設しました。
3. **2× GPU 環境の物理 PCIe 帯域上限の実証**:
   - `nvidia-smi` 確認の結果、本検証機の **GPU 0 は PCIe Gen5 x8（31.5 GB/s）**、**GPU 1 は PCIe Gen4 x2（物理上限 ~3.5 GB/s）** に接続されていることが判明しました。
   - GPU 0 単機（`1× UD-IQ2_M`, 13.3 GB）では **`load_ms` が `4,671 → 2,658 ms`（1.76×・`-2.01 s`）** と劇的に短縮。2× GPU（`UD-Q4_K_M`, GPU 1 側 13.3 GB）も **`4,962 → 4,502 ms`**（PCIe Gen4 x2 物理天井 100% 到達）へ短縮しつつ、**`host_rss` は `23,013 → 467 MiB`（`-22.5 GiB` = `-98.0%`!!）** へ激減しました。

---

## 3. 実機ベンチマーク結果（2× / 1× RTX 5060 Ti・Release クリーン計測）

| 計測項目 | Phase 22-3（PR #175） | **Phase 22-4（本 PR）** | 改善 |
| --- | ---: | ---: | --- |
| **2× `MTP draft=3`（64/64 一致）** | `139.73–140.67 tok/s` (`450.9 ms`) | **`142.81–142.85 tok/s` (`441.0 ms`, `7.00 ms/tok`)** | **過去最高記録（GPU 0 `seq=4` `-17〜-23%`・`IQ4_XS` `3.3〜4.8×`）** |
| **2× `MTP draft=2`（64/64 一致）** | `119.58 tok/s` | **`125.80–126.29 tok/s` (`498.9 ms`, `7.92 ms/tok`)** | **+5.6%（過去最高記録!!）** |
| **2× `UD-Q4_K_M` `host_rss`** | `23,013 MiB` | **`466.9–519.1 MiB`** | **`-22.5 GiB`（-98.0% ホスト RAM 削減!!）** |
| **2× `UD-Q4_K_M` `load_ms`** | `4,962 ms` | **`4,502 ms`** | **`-460 ms`（GPU 1 PCIe Gen4 x2 物理天井到達）** |
| **1× `UD-IQ2_M` `load_ms`**（GPU 0 Gen5 x8） | `4,671 ms` | **`2,658 ms`** | **`1.76× 高速（-2.01 秒短縮!!）`** |
| **1× `UD-IQ2_M` `host_rss`** | `14,867 MiB` | **`628.1 MiB`** | **`-14.2 GiB`（-95.8% ホスト RAM 削減!!）** |
