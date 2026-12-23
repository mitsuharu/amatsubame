# 55. Qwen4 Vision Encoder（`mmproj-F16.gguf` / `qwen3vl_merger`）と純 Swift 画像デコーダ

## 実ヘッダから裏取りした `Qwen4-35B-A3B` Vision 仕様

`unsloth/Qwen4-35B-A3B-GGUF` に同梱される `mmproj-F16.gguf`（899 MB・全 334 テンソル）の GGUF ヘッダを直接検証し、以下の構造を確認しました。

| メタデータキー | 実測値 | 意味 |
| --- | --- | --- |
| `clip.projector_type` | `qwen3vl_merger` | Qwen3-VL 系の 2×2 空間マージ + 2 層 MLP 射影 |
| `clip.vision.image_size` | `768` | 基準解像度（`768 / 16 = 48`、`v.position_embd.weight` は `48 × 48 = 2304` 格子） |
| `clip.vision.patch_size` | `16` | パッチサイズ 16×16 px |
| `clip.vision.spatial_merge_size` | `2` | 2×2 パッチ（32×32 px）を 1 個の LLM 視覚トークンへ統合 |
| `clip.vision.embedding_length` | `1152` | ViT 隠れ次元（`16` ヘッド × `head_dim = 72`） |
| `clip.vision.feed_forward_length` | `4304` | ViT FFN 中間次元（`clip.use_gelu = true`） |
| `clip.vision.block_count` | `27` | ViT Transformer ブロック数（DeepStack は全層 `false`） |
| `clip.vision.projection_dim` | `2048` | LLM 埋め込み空間次元（`Qwen4-35B-A3B` `hidden_size = 2048` と一致） |
| `clip.vision.image_mean` / `std` | `[0.5, 0.5, 0.5]` | 正規化 `(x / 255 - 0.5) / 0.5`（範囲 `[-1, +1]`） |

## 処理パイプラインと数式

1. **純 Swift 画像デコーダ（`ImageDecoder`）**:
   - 外部 C/Swift 画像ライブラリに依存せず、PNG（RFC 1950/1951 Deflate・全 5 フィルタ・RGBA 白背景合成）、Baseline JPEG（SOF0・Huffman・8×8 IDCT・YCbCr→RGB）、BMP（24/32-bit）、PPM（P6）をクロスプラットフォームにデコード。
2. **動的解像度リサイズ & 2×2 空間ブロック順パッチ抽出（`Qwen4ImagePreprocessor`）**:
   - アスペクト比を保ちつつ `factor = patch_size × spatial_merge_size = 32` の倍数へ双線形リサイズ。
   - `llama.cpp` の `qwen3vl.cpp` と同一の `(by, bx, dy, dx)` 順でパッチを並べることで、最終層の 2×2 統合をゼロコピーのリシェイプ `[n_patches, 1152] → [n_patches / 4, 4608]` にできます。
3. **時間フレーム結合パッチ埋め込み（`temporal_patch_size = 2`）**:
   - 静止画は同一フレームを 2 枚並べた入力と等価なため、初期化時に `v.patch_embd.weight + v.patch_embd.weight.1` を事前合算し、単一の `ComputeBackend.linear` で計算します。
4. **絶対位置埋め込み補間 + 2D Vision RoPE**:
   - `v.position_embd.weight`（48×48）を `align_corners = true` で `(gridH, gridW)` へ双線形補間して加算。
   - 各 ViT ブロックの Q/K（`head_dim = 72`, `half = 36`, `quarter = 18`）に `GGML_ROPE_TYPE_VISION` 準拠の 2D RoPE（前半 18 ペアが `y` 座標、後半 18 ペアが `x` 座標、`(i, i + 36)` の NeoX 回転、`θ = 10000`）を適用。
5. **27 層双方向 ViT + Post-LN + `qwen3vl_merger`**:
   - 全線形層（`attn_qkv` / `attn_out` / `ffn_up` / `ffn_down` / `mm.0` / `mm.2`）を `ComputeBackend.linear` 越しに実行するため、`CPUBackend` だけでなく `VulkanBackend` の F16 行列積カーネルでもそのまま高速化されます。
   - 最後に `v.post_ln`（1152 次元）→ 2×2 結合（4608 次元）→ `mm.0` → `GELU` → `mm.2` を通して `[n_vision_tokens, 2048]` の LLM 入力埋め込みを生成します。
