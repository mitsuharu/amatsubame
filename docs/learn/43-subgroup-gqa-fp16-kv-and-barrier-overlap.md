# 43. Subgroup レジスタ常駐 Flash GQA・GPU FP16 KV キャッシュ・FIFO スクラッチによるバリア削減

PR #66 の `VK_KHR_cooperative_matrix` 導入後、`seq=256` の 2× RTX 5060 Ti プロファイル（`AMATSUBAME_GPU_TIMING=1`）では、非 MoE 密線形変換が 7 倍以上高速化された結果、次のボトルネックとして以下が顕在化しました。

- **`gqa_attention`**: `seq=256` で **`27.12 ms`**（GPU 0: `13.43 ms` + GPU 1: `13.69 ms`、10 Full Attention 層で `local_size_x = 64` 共有メモリ木リダクションによる毎 KV ステップ 8 回の `barrier()` が支配的）。
- **GPU 常駐 KV キャッシュ精度**: `AttentionDeviceKVBox` が常に `FP32`（`4 B/elem`）固定だったため、`--kv-precision f16` を指定してもホスト移行前（密アテンション範囲）の VRAM 使用量と Attention 読み出し帯域が半減していなかった。
- **不要な WAR / WAW フルバリア**:
  - `VulkanDevice.freeBufferPool` が LIFO（`popLast()`）だったため、直前に解放されたばかりの「まだ `dirtyReadBuffers` / `dirtyWriteBuffers` に残るバッファ」が最優先で再利用され、独立したディスパッチ間でも不要な `insertFullPipelineBarrier` が発動していた。
  - `Qwen4SparseMoE` の `sharedExpertGate`（`hiddenStates` のみを読む独立線形射影）が `siluMul`・`sharedDownProj` の後ろに置かれており、同じ `hiddenStates` を読む 4 射影（`routerGate` / `sharedGateProj` / `sharedUpProj` / `sharedExpertGate`）の並列投入機会を逃していた。

---

## 1. Subgroup レジスタ常駐 Flash-style GQA Attention

### 1.1 従来の共有メモリ型 GQA のボトルネック

従来の `Shaders/glsl/gqa_attention.comp` は `local_size_x = 64` で各 `kIdx` ごとに以下の処理を繰り返していました。

1. `qData[qBase + d]` をグローバルメモリから毎回再ロード
2. `sDot[64]` を介した 6 段の共有メモリ木リダクション（`barrier()` × 6）
3. `shared float outAcc[512]` への読み書き＋`barrier()` × 2

合計で **1 KV トークンあたり 8 回のワークグループ `barrier()`** が発生しており、`seq=256` では `validKeyCount` の総和が膨らむほどバリア待機が計算時間を支配していました。

### 1.2 1-Warp 完全レジスタ常駐化（`headDim <= 256` 偶数時）

`local_size_x = 32`（1 Warp）とし、`gl_SubgroupSize == 32 && headDim <= 256 && headDim % 2 == 0` の高速経路では各レーンが以下をレジスタに保持します（`Qwen4-35B-A3B` の `headDim = 256` は 32 レーン × 4 `vec2` = 256 要素にぴったり一致）。

- `vec2 qReg[4]`: ループ開始前にグローバルメモリから **1 回だけ** ロードし、全 KV 走査中ずっとレジスタ上で再利用。
- `vec2 oReg[4]`: Online Softmax の出力累算を完全レジスタ上で更新。
  $$
  m_{\text{new}} = \max(m, s_k), \quad
  \alpha = e^{m - m_{\text{new}}}, \quad
  \beta = e^{s_k - m_{\text{new}}}, \quad
  o_{\text{reg}} \leftarrow \alpha\, o_{\text{reg}} + \beta\, v_k
  $$
- ドット積リダクションは `subgroupAdd(partial)` **1 命令** で完結し、**KV ループ内の `barrier()` と共有メモリアクセスが完全に 0 回** になります。
- Lavapipe（`gl_SubgroupSize != 32`）や `headDim > 256` / 奇数 `headDim` では、従来の共有メモリフォールバック経路が自動的に選択され、全 Vulkan 1.2 デバイスで単一 SPIR-V バイナリが動作します。

---

## 2. `shaderFloat16` 非依存の GPU FP16 KV キャッシュ

GPU 常駐 KV キャッシュ（`AttentionDeviceKVBox`）で `--kv-precision f16` をネイティブに扱うため、Vulkan 1.2 標準の 32-bit ストレージバッファ + `packHalf2x16` / `unpackHalf2x16` を採用しました。

- **書き込み（`Shaders/glsl/kv_cache_append.comp`）**:
  - `mode = 0`: FP32 → FP32（従来通り）
  - `mode = 1`: FP32 入力 2 要素を `[-65504, 65504]` へクランプし `packHalf2x16` で 1 `uint` へパック書き込み（帯域・VRAM を 50% 削減）
  - `mode = 2`: FP16 → FP16 32-bit そのままコピー（KV バッファの 2 倍リサイズ拡張時に再量子化なしで高速コピー）
- **読み出し（`Shaders/glsl/gqa_attention.comp`）**:
  - `kvIsF16 != 0` 時、`uint kU32[]` / `uint vU32[]` から 1 回の 32-bit ロードで 2 要素を取り出し `unpackHalf2x16` で `vec2` 展開し、`dot(qReg[i], kv)` と `oReg[i]` 更新をそのまま実行します。
- **ホスト移行（`migrateLayerToHost`）**:
  - スパース境界（`indexerBudget`）超過時に GPU から `UInt16` 配列をダウンロードし `Float16Bits` で復元してホスト `LayerKVCache` へ引き継ぎます。

---

## 3. FIFO スクラッチ再利用と MoE 独立射影の並列投入

- **`VulkanDevice.allocateBuffer` の FIFO 再利用**: `freeBufferPool[allocBytes]` から `removeFirst()` で最も古く解放されたバッファを優先再利用することで、直前ディスパッチが参照中のバッファでの不要な WAR / WAW フルバリアを回避します。
- **`Qwen4SparseMoE` の 4 独立射影連続投入**: `routerGate` / `sharedGateProj` / `sharedUpProj` / `sharedExpertGate` はすべて同一の `hiddenStates` を読むだけの完全独立な演算であるため連続投入し、中間バリアなしで GPU 上の Wavefront 重複を最大化します。

---

## 4. 2× RTX 5060 Ti 実機ベンチマーク結果

対象モデル: `Qwen4-35B-A3B` UD-Q4_K_M（`--backend vulkan --gpus all`、GPU 0: 層 `0..<20` / GPU 1: 層 `20..<40`、Validation Layer OFF）

| 条件 | PR #66 | PR #67（2 回平均） | 変化 |
| --- | ---: | ---: | ---: |
| Prefill `seq=64`（`f32` KV） | `431.17 tok/s` (`148.44 ms`) | **`438.94 tok/s`** (`145.81 ms`, peak `440.01`) | **+1.8%** |
| Decode `64/64`（`f32` KV） | `59.80 tok/s` (`16.72 ms/tok`) | **`65.69 tok/s`** (`15.22 ms/tok`) | **+9.8%** (`-1.50 ms/tok`) |
| Prefill `seq=64`（`f16` KV） | — | **`443.78 tok/s`** (`144.22 ms`, peak `444.69`) | **+2.9%**（vs PR #66 f32） |
| Decode `64/64`（`f16` KV） | — | **`64.33 tok/s`**（peak **`65.99 tok/s`**, `15.15 ms/tok`） | **+10.4%**（peak） |
| Prefill `seq=256`（`f32` KV） | `514.65 tok/s` (`497.44 ms`) | **`535.39 tok/s`** (`478.18 ms`, peak `538.25`) | **+4.0%** (`-19.26 ms`) |
| Prefill `seq=256`（`f16` KV） | — | **`534.59 tok/s`** (`478.87 ms`) | **+3.9%**（vs PR #66 f32） |
| KV Cache VRAM（`64/64` / `256/8`） | `5.58 MiB` / `11.56 MiB` (`f32`) | **`3.10 MiB` / `6.42 MiB`** (`f16`) | **-44.5%**（KV 本体 **-50.0%**） |

### GPU タイミング内訳（`AMATSUBAME_GPU_TIMING=1`、`seq=256`、`f16` KV）

- **`gqa_attention`（GPU 0 + GPU 1 合計）**: `27.12 ms`（`13.43 + 13.69`）→ **`8.16 ms`**（`4.04 + 4.12`、**3.32× 高速化、-18.96 ms**）
- **Prefill GPU 合計時間（`seq=256`）**: `424.39 ms`（PR #66）→ **`377.81 ms`**（`187.46 + 190.35`、**-11.0%**）
- **Decode（`64/64`）**: FIFO バッファ再利用と MoE 4 独立射影の並列投入により、1 トークンあたりの壁時計時間が `16.72 ms → 15.22 ms`（`-1.50 ms/tok`、`+9.8%`）へ短縮。全設定内で 2 回連続 100% ビット一致を確認しました。
