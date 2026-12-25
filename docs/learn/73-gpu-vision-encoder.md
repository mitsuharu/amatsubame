# 73. Vision Encoder（27 層 ViT）の 100% GPU 常駐実行化と Tensor Core FlashAttention-2（PR #128）

## 1. 背景と課題（111 回の PCIe 往復と CPU 単スレッド Attention）

`Qwen4-35B-A3B` のマルチモーダル投影モデル（`mmproj-F16.gguf`、`clip.projector_type = qwen3vl_merger`）は、パッチサイズ $16 \times 16$、埋め込み次元 $D = 1152$、ヘッド数 $H = 16$（`headDim = 72`、非 2 冪）、FFN 次元 $4304$、全 **27 層** の Vision Transformer（ViT）と $2 \times 2$ 空間マージャー（`mm.0` → `GELU` → `mm.2`、`projectionDim = 2048`）から構成されます。

PR #128 以前の [Qwen4VisionEncoder.swift](../../Sources/AmatsubameModel/Qwen4VisionEncoder.swift) は、線形層 111 回（`patch_embd` 1 + 27 層 × 4 + `mm.0`/`mm.2` 2）のみ `backend.linear` を呼び、**毎回 `uploadFloat32` → `linear` → `downloadFloat32`** を行ったうえで、以下の演算をすべて CPU シングルスレッドで実行していました。

1. `LayerNorm`（55 回）
2. バイアス加算（111 回）および残差加算（54 回）
3. `gelu_pytorch_tanh` 活性化（28 回）
4. 2D Vision RoPE（27 回）
5. 非因果 Multi-Head Self-Attention（27 回、$O(N^2 D)$ 三重ループ）

たとえば標準解像度 `768×768`（$N = 48 \times 48 = 2{,}304$ パッチ）では、Attention だけで約 $165\,\text{GFLOPs}$、さらに 111 回の PCIe 往復・GPU 同期が積み重なり、CPU 実行では 1 枚あたり数十秒〜1 分以上の待機が発生していました。

---

## 2. 100% デバイス常駐パイプラインと 5 本の GPU カーネル設計

```mermaid
flowchart LR
  IN["前処理済みパッチ + 補間 posEmb + 2D RoPE cos/sin<br/>（初回アップロードのみ）"] --> PATCH["Patch Linear + Bias + PosEmb<br/>(addBiasPostLinear mode=2)"]
  PATCH --> BLK["27 層 ViT（中間ダウンロード 0）<br/>LayerNorm → QKV Linear+Bias → 2D RoPE<br/>→ Bidirectional FlashAttn-2 → Out+Res<br/>→ LayerNorm → FFN Up+GELU → Down+Res"]
  BLK --> POST["Post-LN → 0-copy Reshape [N/4, 4D]<br/>→ mm.0+GELU → mm.2+Bias"]
  POST --> DL["唯一の downloadFloat32<br/>[mergedTokens, 2048]"]
```

### 2.1 `init` での 1D パラメータ常駐化とスクラッチ再利用

- 27 層すべての LayerNorm 重み・バイアスおよび線形層バイアス（計約 1.6 MB）を `init` 時に一度だけデバイスへアップロードし、`encodePreprocessed` 中の重み・バイアス転送をゼロ化しました。
- `encodePreprocessed` では 7 本のスクラッチバッファ（`768×768` で計 ~109 MB）のみ確保し、27 層全体と `2×2` 空間マージ（`[N, D]` → `[N/4, 4D]` のゼロコピーリシェイプ）を通して使い回します。

### 2.2 追加・刷新した GPU シェーダー

1. **`layernorm_bias.comp`**（Vulkan 1.2 Baseline）:
   - 1 Workgroup（256 スレッド）が 1 行を担当。$D \le 2048$（Qwen4 ViT $D = 1152$）では入力をレジスタ `regX[8]` にキャッシュし、グローバルメモリ読み込みを 1 回に抑えつつ厳密 2-pass（$\mu_r \to \sigma_r^2$）で数値安定な LayerNorm を計算します。
2. **`bias_gelu_add.comp`**（Vulkan 1.2 Baseline・2D グリッド）:
   - Linear 出力直後の 3 パターンを 1 カーネルに融合し、残差加算 54 回分の余計なメモリ往復を排除します。
     - `mode = 0`: $x_{r,c} \leftarrow x_{r,c} + b_c$
     - `mode = 1`: $v = x_{r,c} + b_c$, $x_{r,c} \leftarrow \tfrac{1}{2} v \left(1 + \tanh\!\left(\operatorname{clamp}\!\left(\sqrt{2/\pi}(v + 0.044715 v^3), -15, 15\right)\right)\right)$
     - `mode = 2`: $r_{r,c} \leftarrow r_{r,c} + x_{r,c} + b_c$
   - 2D ディスパッチ（`X = ceil(cols/256), Y = rows`）により、`1536×1536`（`9216 × 4304` 要素）でも Vulkan 1.2 下限 `maxComputeWorkGroupCount.x = 65535` を超えません。
3. **`vision_rope_2d.comp`**（Vulkan 1.2 Baseline）:
   - 事前計算した `cosTable` / `sinTable`（`[N, headDim / 2]`）を初回のみ転送し、連続 `[Q | K | V]` バッファ（行幅 $3D$）の Q と K へ 2D NeoX 回転を in-place 適用します。
4. **`vision_bidirectional_attn.comp` / `vision_bidirectional_attn_coopmat.comp`**:
   - **Baseline（Vulkan 1.2）**: `local_size = (32, 8)`（8 ワープ = 256 スレッド）で `TILE_Q = 32` クエリ・`TILE_KV = 16` の共有メモリ（計 17 KiB）オンライン Softmax FlashAttention。Wave32 + `headDim <= 96` 特化の完全スカラレジスタ経路（配列スピルゼロ + `exp2()`）と、非 Wave32（Lavapipe 等）および `headDim > 128` 汎用フォールバックを内蔵します。
   - **Tensor Core 高速経路（Vulkan 1.3 `VK_KHR_cooperative_matrix`）**: `headDim <= 80`（Qwen4 実寸 `headDim = 72`）かつ `nPos >= 16` で自動選択。4 ワープ（128 スレッド）で `Br = 64` クエリ・`Bc = 32` K/V タイルを処理し、$S = Q K^\top$（`16×32`）と $\Delta O = P V$（`16×D`）の両方を FP16→FP32 Tensor Core MMA で実行しつつ、FP32 出力を `vec4` レジスタへオンライン累積します（共有メモリ総量 27.6 KiB ≤ 32 KiB）。
5. **`linear_f16_coopmat.comp`（4-warp `64×64×32` 刷新）**:
   - 従来の 1-warp `16×16×16` 実装から、`linear_bf16_coopmat.comp` と同等の **4-warp `64×64×32` 共有メモリタイル（`sA` / `sB`）Tensor Core GEMM** へ刷新し、端数タイル（例: ViT `ffn = 4304`）も `storeSubtile` で安全に出力します。これにより `768×768` の全 111 回 FP16 行列積が **`784.0 ms → 86.3 ms`（9.1× 高速化）** となりました。

### 2.3 Windows WDDM 2 秒 TDR 回避（非同期フラッシュ）

全 27 層を中間ダウンロードなしで 1 つのコマンドバッファへ記録すると、高解像度画像（`1024px` / `1536px`）で単一 `vkQueueSubmit` が Windows WDDM の 2 秒 TDR（Timeout Detection & Recovery）に抵触し `VK_ERROR_DEVICE_LOST` が発生します。3 ブロックごとにフェンス待ちを伴わない `backend.kickPendingWork()` を挟むことで、ホストストールゼロのまま `1536×1536`（9,216 パッチ）まで安定動作させています。

---

## 3. 実測結果（RTX 5060 Ti・実機 `mmproj-F16.gguf` 899 MB）

### 3.1 実 `mmproj-F16.gguf`（27 層全層）数値一致と解像度別速度

- **128×128 CPU vs GPU 全 27 層一致**: CPU `80,698.1 ms` → GPU `201.3 ms`（初回コンパイル込み）、`maxAbsErr = 0.00345`、**コサイン類似度 `0.999997`**。

| 画像解像度 | パッチ数 → 出力トークン数 | 初期 GPU 常駐版（旧 `16×16` F16 + スカラ Attn） | **最終 GPU 常駐版（4-warp `64×64×32` F16 + Tensor Core FlashAttn-2）** | `AMATSUBAME_GPU_TIMING=1` 主要内訳（1 回平均） |
| --- | --- | ---: | ---: | --- |
| **512×512**（軽量） | 1,024 → 256 tok | 348.3 ms | **99.0 ms** | `linear_f16_coopmat` `29.1 ms` + `vision_attn_coopmat` `23.7 ms` + `bias_gelu_add` `11.9 ms` |
| **768×768**（ViT 標準） | 2,304 → 576 tok | 1,312.2 ms | **336.8 ms** | `vision_attn_coopmat` `153.1 ms` + `linear_f16_coopmat` `86.3 ms` + `bias_gelu_add` `22.2 ms` |
| **1024×1024**（標準） | 4,096 → 1,024 tok | 2,978.1 ms *(TDR 修正前クラッシュ)* | **772.9 ms** | `vision_attn_coopmat` `447.5 ms` + `linear_f16_coopmat` `146.6 ms` + `bias_gelu_add` `34.3 ms` |
| **1536×1536**（高精細） | 9,216 → 2,304 tok | TDR クラッシュ | **3,343.1 ms** *(TDR ゼロ)* | `vision_attn_coopmat` `2,618.5 ms` + `linear_f16_coopmat` `336.4 ms` + `bias_gelu_add` `65.5 ms` |

### 3.2 クリーン Release 実モデルマルチモーダル E2E（2× RTX 5060 Ti・`amatsubame serve`）

`Qwen4-35B-A3B`（`UD-Q4_K_M`）+ `mmproj-F16.gguf`（GPU 0 常駐）、診断用環境変数すべて解除、Studio スクリーンショット PNG を `/v1/chat/completions` へ投入した実測値です。

| 入力画像 | プロンプト総トークン数 | **E2E TTFT（画像デコード + 27 層 ViT + 35B LLM Prefill 合算）** | Decode 速度 |
| --- | ---: | ---: | ---: |
| `512×512` PNG | 304 tok（画像 256 tok） | **`297.0 ms`** | `82.67 tok/s` |
| `768×768` PNG（既定上限） | 624 tok（画像 576 tok） | **`468.0–469.0 ms`** | `60.55–67.08 tok/s` |

画像内の日本語 UI テキスト（「Temperature」ツールチップの内容）も正確に読み取り、**画像送信から初回トークン出力まで 0.30〜0.47 秒** で応答を開始できるようになりました。
