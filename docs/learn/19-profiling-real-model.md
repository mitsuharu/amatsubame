# 19. 実モデル結合・GGML 全 5 量子化型とベンチマーク計測（`amatsubame bench`）

PR #20 では、実モデル `unsloth/Qwen4-35B-A3B-GGUF`（`UD-Q4_K_XL`）を構成する **全 5 種類の GGML 量子化型（`Q8_0` / `Q4_K` / `Q5_K` / `Q6_K` / `IQ4_NL`）の Vulkan Compute Shader を完遂**し、GGUF メタデータからの設定自動復元（`GGUFConfigExtractor`）および実測ベンチマーク CLI（`amatsubame bench`）を実装しました。

---

## 1. `UD-Q4_K_XL` の全 5 GGML 量子化型の Vulkan 完備

実ヘッダ検査で確認した `unsloth/Qwen4-35B-A3B-GGUF`（`UD-Q4_K_XL`）の量子化構成と、`AmatsubameVulkan` の対応シェーダーは以下の通りです。

| 量子化型 | ブロックサイズ | 実モデルでの用途例 | Vulkan シェーダー |
| --- | --- | --- | --- |
| `Q8_0` | 34 B / 32 要素 | Attention 射影・高精度層 | `linear_q8_0.comp` |
| `Q4_K` | 144 B / 256 要素 | MoE エキスパート主力 | `linear_q4_k.comp` |
| `Q5_K` | 176 B / 256 要素 | 重要 MLP / ゲート層 | `linear_q5_k.comp`（PR #20 追加） |
| `Q6_K` | 210 B / 256 要素 | `lm_head`・出力射影 | `linear_q6_k.comp`（PR #20 追加） |
| `IQ4_NL` | 18 B / 32 要素 | Engram / PLE テーブル・一部重み | `linear_iq4_nl.comp` + `EngramHostLoader` |

---

## 2. LLM ベンチマークで見るべき 5 つの指標（`amatsubame bench`）

推論エンジンの性能評価では単一の数値ではなく、フェーズごとにボトルネックを切り分けて計測します。

1. **TTFT（Time To First Token, `ttft_ms`）**: プロンプト一括処理（Prefill）完了〜先頭トークン出力までの遅延。Cooperative Matrix（Tensor Core）の効き目が直接現れます。
2. **Prefill スループット（`prefill_tokens_per_sec`）**: 長文入力時の演算スループット。
3. **Decode スループット（`decode_tokens_per_sec` / `ms_per_decode_token`）**: 対話時の体感速度。VRAM 帯域と MoE オフロード効率（キャッシュヒット率・DMA 転送量）が支配します。
4. **MoE キャッシュ統計（`offload: hits / misses / evictions / cpu_fallbacks / hit_rate / dma`）**: `--offload-slabs` 指定時に、VRAM スラブ数とミス戦略（`dma` / `hybrid` / `dma-fallback`）のトレードオフを定量比較できます。
5. **ホスト RSS メモリ（`host_rss`）**: Linux `/proc/self/status`（`VmRSS`）から計測し、64 GB RAM 枠内に収まっているかを監視します。

---

## 3. 実行例

```sh
# Tiny Qwen4 で RTX 4070 実機 + 4 スラブオフロードを計測（人間向け / JSON 出力）
swift run -c release amatsubame bench Tests/AmatsubameModelTests/Fixtures/tiny-qwen4 \
  --backend vulkan --offload-slabs 4 --miss-strategy dma-fallback \
  --prompt-tokens 8 --decode-tokens 8

swift run -c release amatsubame bench Tests/AmatsubameModelTests/Fixtures/tiny-qwen4 \
  --backend vulkan --json
```
