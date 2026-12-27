# 84. 重要度量子化（IQ2_XXS / IQ2_XS / IQ2_S / IQ3_XXS / IQ3_S）と共通 17 KiB GPU LUT 設計

Phase 17-2 では、Unsloth Dynamic 2-bit / 3-bit GGUF（`Qwen4-35B-A3B-UD-IQ2_M` 等）で MoE Expert 重みに広く採用される GGML 重要度量子化（Importance Quantization）全 5 形式 **`IQ2_XXS` / `IQ2_XS` / `IQ2_S` / `IQ3_XXS` / `IQ3_S`** を、`amatsubame` の全実行経路（GGUF ローダ・CPU 参照実装・Swift SIMD8・C AVX2 `Q8_K`・Vulkan Baseline / `dp4a` / Indirect MoE Decode 直接 `Q8_1` / Prefill Tensor Core CoopMat16・32）へ一気通貫で実装しました。

## 1. 各形式のバイナリ仕様（256 要素 / スーパーブロック）

全 5 形式のバイナリレイアウトおよびグリッド LUT は、公式 `ggml-org/llama.cpp`（`ggml/src/ggml-common.h`・`ggml-quants.c`）と 1 ビット単位で照合しています。

| 形式 | GGML Type | ブロック長 | 実効 bpw | 構成 | グリッド LUT | スケール式 |
| :--- | :---: | :---: | :---: | :--- | :--- | :--- |
| `IQ2_XXS` | `16` | 66 B | 2.0625 | `d(2)` + `qs(64)` | `iq2xxs_grid[256]` (8 B/entry) | $d \cdot (0.5 + s) \cdot 0.25$ |
| `IQ2_XS` | `17` | 74 B | 2.3125 | `d(2)` + `qs(64)` + `scales(8)` | `iq2xs_grid[512]` (8 B/entry) | $d \cdot (0.5 + s) \cdot 0.25$ |
| `IQ2_S` | `22` | 82 B | 2.5625 | `d(2)` + `qs(64)` + `qh(8)` + `scales(8)` | `iq2s_grid[1024]` (8 B/entry) | $d \cdot (0.5 + s) \cdot 0.25$ |
| `IQ3_XXS` | `18` | 98 B | 3.0625 | `d(2)` + `qs(64)` + `ss(32)` | `iq3xxs_grid[256]` (4 B/entry) | $d \cdot (0.5 + s) \cdot 0.5$ |
| `IQ3_S` | `21` | 110 B | 3.4375 | `d(2)` + `qs(64)` + `qh(8)` + `signs(32)` + `scales(4)` | `iq3s_grid[512]` (4 B/entry) | $d \cdot (1 + 2s)$ |

実モデル `Qwen4-35B-A3B-UD-IQ2_M`（2 シャード計 24.79 GB、うちホスト常駐 `per_layer_token_embd` を除く GPU 本体 ~13.3 GB）のヘッダでは、MoE Expert 重みに **`IQ3_XXS` × 72・`IQ3_S` × 32・`IQ2_S` × 16** が混在配置されています。

## 2. 共通 17 KiB GPU LUT バッファによる SPIR-V 肥大化・ローカルメモリスピル回避

GLSL シェーダー内へ `const uint grid[2048]` のような大きな定数配列を直接埋め込むと、`glslc -O` が関数スコープの `OpVariable Function`（スレッドローカル領域）として生成し、SPIR-V バイナリが 1 本あたり 40 KiB 超へ膨張するうえ、Lavapipe / Intel / AMD ドライバでスレッドごとのコピーが発生するリスクがあります。

そこで `amatsubame` では以下の一元管理設計を採用しました。

1. **単一情報源 (`Sources/CAmatsubameSIMD/amatsubame_iq_grids.c`)**: 全 5 グリッドを C 定数テーブルとして保持し、CPU 参照実装・Swift SIMD8・C AVX2・Vulkan GPU 転送のすべてが同一バイナリを参照。
2. **17,408 B（4,352 `u32`）単一 GPU ストレージバッファ (`VulkanDevice.iqGridVkBuffer()`)**: 初回の IQ2/IQ3 ディスパッチ時に 1 回だけデバイスローカルメモリへ遅延アップロード。17 KiB は全 GPU の L1 キャッシュ（32〜128 KiB）へ丸ごと常駐するため、追加メモリ帯域コストほぼゼロ・SPIR-V サイズ 8〜16 KiB の軽量性を両立します。

## 3. 分岐なし・キャリーなし `int8x4` 符号反転と `dp4a` / AVX2 統合

全 5 グリッドの全バイト値を検証すると、**最小値 `1`・最大値 `62`・ゼロ要素 `0` 件** です。この数学的性質により、以下の 2 つの高速化が厳密成立します。

- **7-bit 符号パリティ復元（`ksigns_iq2xs` の LUT 不要化）**:
  `ksigns_iq2xs[s]` の bit 7 は `popcount(s & 0x7F) & 1` に厳密一致するため、GLSL では `v | ((uint(bitCount(v)) & 1u) << 7u)` の 2 命令で計算します。
- **キャリーなし 4 要素同時符号適用 (`iqApplySign4x8`)**:
  ```glsl
  uint neg   = ((s4 & 0x0Fu) * 0x00204081u) & 0x01010101u;
  uint mask8 = ((neg << 7u) - neg) | (neg << 7u);
  int  q4    = int((gWord ^ mask8) + neg);
  ```
  各バイトが $g \in [1, 62]$ のとき、負符号側の 2 の補数は $(255 - g) + 1 = 256 - g \in [194, 255] \le 255$ となり、上位バイトへのキャリーが絶対に発生しません。そのまま `dotPacked4x8EXT(q4, xQ8)` へ投入でき、1 レーン 8 要素 × 32 レーン = 256 要素を全 5 形式共通の 2 命令 `dp4a` ループで処理します。
- **AVX2 `Q8_K` のオーバーフロー保証**:
  `_mm256_maddubs_epi16` のペア積和最大値は $2 \times 62 \times 127 = 15,748 < 32,767$ のため、全 5 形式で `int16` 飽和なしに単一統合カーネル `dot_iq_q8_k_batch_avx2` で処理できます。

## 4. 実モデル `Qwen4-35B-A3B-UD-IQ2_M` 実機検証結果（1× RTX 5060 Ti 16 GB）

Release ビルド・診断用環境変数なし（`f16` KV）のクリーン条件で、`Qwen4-35B-A3B-UD-IQ2_M`（2 シャード計 24.79 GB・GPU 本体 ~13.3 GB）を実測した結果、**単一 16 GB GPU に全 40 層＋MTP が CPU オフロードゼロで常駐**し、流暢な日本語生成および以下のスループットを達成しました。

| 条件（1× RTX 5060 Ti 16 GB・オフロード 0） | Load | Prefill (`pp`) | Decode (`tg`) | Host RSS |
| :--- | :---: | :---: | :---: | :---: |
| `pp64 / tg64`（通常） | 4.54 s | **407.1 tok/s** (157.2 ms) | **78.96 tok/s** (12.66 ms/tok) | 14.31 GiB |
| `pp256 / tg16`（通常） | 4.57 s | **611.7 tok/s** (418.5 ms) | **77.32 tok/s** (12.93 ms/tok) | 14.32 GiB |
| `pp2048 / tg16`（通常） | 4.49 s | **623.0 tok/s** (3,287.5 ms) | **70.34 tok/s** (14.22 ms/tok) | 14.52 GiB |
| `pp64 / tg64`（**MTP `draft=3`**） | 4.54 s | **381.6 tok/s** (167.7 ms) | **100.83 tok/s** (9.92 ms/tok・64/64 完全一致) | 14.34 GiB |

- 単 GPU 16 GB でハイブリッドオフロードが必要だった `UD-Q4_K_M`（通常 `57.02 tok/s`・`d=2048` `50.40 tok/s`）と比較して、Decode 速度が **+38.5〜+39.6%** 向上し、MTP 併用で **単機 16 GB GPU による 35B モデル 100 tok/s 突破** を達成しました。
- GPU タイムスタンプ分析では、新規実装した `IQ3_XXS` / `IQ3_S` / `IQ2_S` の MoE Decode カーネルは `24〜40 µs / 層` と極めて高速である一方、Dense 射影（`attn_qkv_gate` `Q4_K`・`ssm_out` `Q6_K`・Shared Expert `Q5_K`）が現状 `dp4a` 経路（計 ~175 ms / `pp256`）のため、将来の非 MoE Dense `Q4_K`/`Q5_K`/`Q6_K` CoopMat 化で Prefill のさらなる大幅高速化（1,500+ tok/s 圏）が見込めます。
