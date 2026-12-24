# 58. GQA 8-Head 共有 SMEM Prefill Attention（`TILE_KV=16`・`uvec4` ゼロスピル）と真の `vec4` SSBO、および Blackwell CoopMat2 実測検証

Phase 9 の第 3 PR（PR #97）では、2× RTX 5060 Ti 環境（両 GPU フルブースト `2835–2857 MHz`）で `pp4096` の GPU 時間のうち **597.6 ms（約 20%）** を占めていた Dense / Sparse Prefill Attention を、GQA 比率 8 を活かした共有メモリタイリング・ゼロスピルカーネルへ刷新し、あわせて要素演算・RMSNorm の真の 128-bit `vec4` SSBO 化を実施しました。

また本 PR の検討過程で、Blackwell（RTX 5060 Ti）上で **`VK_NV_cooperative_matrix2`・`BN=128` タイル拡大・融合 Prefill HC Up** を実測検証し、性能・移植性・CI 互換性の観点から採否をデータに基づいて判断したため、その知見も記録します。

---

## 1. なぜ従来の Prefill Attention は `pp4096` で 597.6 ms もかかっていたのか？

`Qwen4-35B-A3B` の Full Attention 層（10 層）は `numQHeads = 16`, `numKVHeads = 2`, `headDim = 256` であり、**GQA 比率は 8（8 個の Q ヘッドが 1 個の KV ヘッドを共有）** です。

従来の `gqa_attention.comp` / `gqa_attention_sparse.comp` は **1 Workgroup = 1 ワープ = 1 Q ヘッド** 構成だったため、次の 3 つの無駄が発生していました。

1. **グローバル K / V・`selectedGroups` の 8 倍重複読込**:
   同一トークン `qIdx`・同一 `kvHead` を共有する 8 個の Q ヘッドが、まったく同じ K / V 行（Sparse 時は `selectedGroups` 索引も同一）を 8 つの独立 Workgroup から別々に読み込んでいました。
2. **毎キーの `oReg *= alpha` リスケールと `exp()`**:
   1 キー読むたびに `alpha = exp(runningMax - newMax)` を計算して `oReg` 全要素をリスケールしており、`pp4096` ではトークンあたり最大 2,048 回の `exp()` とベクトル乗算が走っていました。
3. **32-bit スカラー読込**:
   FP16 KV（`headDim = 256` = 512 B/行）を `uint32` 単位で 4 回ループ読込していました。

---

## 2. GQA 8-Head 共有 SMEM タイリング（`TILE_KV=16`・`uvec4`・ゼロスピル）

新カーネル `gqa_attention_gqa8.comp` / `gqa_attention_sparse_gqa8.comp`（FP16 KV・`headDim == 256`・`gqaGroup == 8`・16B アライン・Wave32 専用）は、次の設計で上記 3 点を一掃します。

### 2.1 Workgroup 構成と 128-bit コアレス協調ロード

- **Workgroup**: `local_size = (32, 8, 1)`（8 ワープ = 256 スレッド）
  - `gl_WorkGroupID.x = kvHead`（0..1）、`gl_WorkGroupID.y = qIdx`
  - `warpId = gl_LocalInvocationID.y`（0..7）が GQA グループ内の 8 個の Q ヘッド `qHead = kvHead * 8 + warpId` を 1 つずつ担当します。
- **共有メモリ（16 KiB）**:
  ```glsl
  shared uvec4 sK[16][32];
  shared uvec4 sV[16][32];
  ```
  - 1 キー（256 FP16 = 512 B）はちょうど **`32 uvec4`（32 レーン × 16 B）** です。
  - 各ワープが 2 キー（`warpId` と `warpId + 8`）を **`LDG.E.128`（`uvec4` 1 命令/キー）** でコアレス読込し、1 回の `barrier()` で 16 キー分の K / V を全 8 ワープへ共有します。
  - `sK[j][lane]` / `sV[j][lane]` は 32 レーンが連続 `uvec4` を読むため **32 バンクコンフリクト完全ゼロの `LDS.128`** になります。

### 2.2 `OpVariable Function` ローカルメモリスピルの完全排除

初版（`TILE_KV=8`、`vec2 qReg[4] / oReg[4]`・`float scores[8]` 配列）を `spirv-dis` で解析したところ、`glslc -O` が動的ループ添字のために配列をすべて `OpVariable Function`（ローカルメモリスピル）へ落としており、`gqa_attention_sparse_gqa8` が `261.2 ms` に留まる原因になっていました。

そこで第 2 版では、全レジスタ変数を明示的スカラー／`vec2`（`q0..q3`, `o0..o3`, `s0..s7`）へ展開し、`tileLen == 16` のフルタイル経路を 8 キー × 2 サブタイルで完全展開しました。

- **SPIR-V 検証結果**: `spirv-dis` 上で **`OpVariable ... Function` = 0 個**（100% ハードウェアレジスタ常駐）
- **Online Softmax リスケール**: 8 キーごとに 1 回（従来の **1/8**）
  $$\text{tileMax} = \max\left(\text{runningMax}, \max_{j=0}^{7} s_j\right), \quad \alpha = \exp(\text{runningMax} - \text{tileMax})$$
  $$\mathbf{o} \leftarrow \alpha\,\mathbf{o} + \sum_{j=0}^{7} \exp(s_j - \text{tileMax})\,\mathbf{v}_j$$
- **`barrier()` 回数**: 16 キーあたり 2 回（`TILE_KV=8` の **1/2**）

### 2.3 実測改善効果（`pp4096`、`AMATSUBAME_GPU_TIMING=1`）

| カーネル | 従来（PR #96） | 初版 GQA-8（`TILE_KV=8`・スピル有） | **最終 GQA-8（`TILE_KV=16`・`uvec4`・ゼロスピル）** | 倍率 |
| --- | ---: | ---: | ---: | ---: |
| `gqa_attention_sparse`（GPU 0 + 1） | `426.89 ms` (`199.2 + 227.7`) | `261.19 ms` (`118.5 + 142.7`) | **`168.53 ms` (`74.0 + 94.5`)** | **2.53× 高速化（`-258.4 ms`）** |
| `gqa_attention` Dense（GPU 0 + 1） | `170.66 ms` (`85.0 + 85.7`) | `111.07 ms` (`55.1 + 56.0`) | **`~60 ms`（Top-12 圏外）** | **~2.8× 高速化（`-110 ms`）** |
| **Attention 合計** | **`597.55 ms`** | `372.26 ms` | **`~230 ms`** | **~2.6× 高速化（`-368 ms`）** |

クリーン壁時計（2× RTX 5060 Ti・両 GPU フルブースト・`f16` KV）では、`pp4096` が **`1,409.57 tok/s`（`2,905.9 ms`）→ `1,521.1 tok/s` avg / `1,533.1 tok/s` peak（`2,671–2,687 ms`、+7.9〜8.8%）** へ向上しました。

---

## 3. 真の 128-bit `vec4[]` SSBO 化（RMSNorm・HC Inject+RMSNorm・Elementwise）

PR #96 で導入した `vec4` 化は `float xData[]` に対して `vec4(xData[4*i], xData[4*i+1], xData[4*i+2], xData[4*i+3])` を組み立てていたため、スレッド間でストライド 4 の非コアレス 32-bit 読込になっていました。

本 PR では以下の 5 シェーダーへ `-DVEC4_IO`（`vec4 xData4[]` / `vec4 yData4[]`）バリアントを追加し、16B アラインメント条件を満たす呼び出しで真の 128-bit コアレス `LDG.E.128` / `STG.E.128` を発行し、非アライン時はストライド 1 のコアレスフォールバックへ切り替えるように修正しました。

- `rmsnorm_warp.comp`（`groupSize == 128`・16B アライン時）
- `rmsnorm.comp` → `rmsnorm_vec4.spv` / `rmsnorm.spv`
- `hc_stream_inject_rmsnorm.comp` → `hc_stream_inject_rmsnorm_vec4.spv` / `hc_stream_inject_rmsnorm.spv`
- `elementwise_unary.comp` → `elementwise_unary_vec4.spv` / `elementwise_unary.spv`
- `elementwise_binary.comp` → `elementwise_binary_vec4.spv` / `elementwise_binary.spv`

---

## 4. Blackwell（RTX 5060 Ti）での `VK_NV_cooperative_matrix2` 等・実測棄却知見

本 PR の設計段階で、以下 4 つの最適化案を実装・RTX 5060 Ti 実機で直接ベンチ計測し、いずれも既存経路より遅いか移植性上の問題があるため**採用せずクリーンに撤回**しました。同じ試行を繰り返さないよう実測根拠を残します。

1. **`VK_NV_cooperative_matrix2`（スカラー `decodeFunc`）**:
   `GL_NV_cooperative_matrix_decode_vector`（2026 年追加の最新拡張で Ubuntu 26.04 apt `glslc` 非対応リスクあり）を使わず標準のスカラー `decodeFunc` で `coopMatLoadTensorNV` を実装したところ、MoE K-Quant の要素ごとにブロックヘッダ／スケールを再読込するため **5.3〜6.6× 悪化**（`18 ms → 121 ms`）しました。
2. **`VK_NV_cooperative_matrix2`（`gl_ScopeWorkgroup` + ユーザー SMEM `coopMatLoad`）**:
   ユーザー管理 `shared` 配列から `gl_ScopeWorkgroup` 行列をロードする経路は、NVIDIA ドライバ上で低速パスに入り、`linear_q8_0[8192×2048]` で **1.4〜3.4× 悪化**（`6.37 ms → 21.92 ms`、`K_MMA=16` 変更でも改善せず）しました。標準のクロスベンダー `VK_KHR_cooperative_matrix`（`gl_ScopeSubgroup`）の方が圧倒的に高速かつ AMD / Intel / CI 互換です。
3. **`BN=128` タイル拡大（Subgroup CoopMat1、アキュムレータ 4 → 8 個）**:
   RTX 5060 Ti（36 SM）ではレジスタ使用量と SMEM（15 → 27 KiB）の増大でワープ占有率が急落し、`linear_q8_0_coopmat` が `11.6 → 17.9 ms`（+54% 悪化）、`linear_moe_kquant_coopmat32` が `88.3 → 105.4 ms`（+19% 悪化）と明確に悪化しました。`BN=64` が Blackwell の最適点です。
4. **Prefill `hc_up_sigmoid_mul_mean_q8_0_coopmat` 融合**:
   4 ストリーム（`8192` 列）を 1 WG 内で直列ループ処理する融合カーネルは、512 WG 並列で動く既存 `linear_q8_0_coopmat[8192×256]`＋`hc_sigmoid_mul_reduce` より並列度が落ち、実測で純減とならなかったため不採用としました。

---

## 5. 次のステップへの発見

本 PR の `AMATSUBAME_GPU_TIMING=1` と `nvidia-smi` サンプリングにより、さらに 2 つの大きな伸びしろが特定できました。

1. **4K+ 長文スパース Decode（PR 4 対象）**: `d=4096` の実 GPU 演算時間はすでに `12.90 ms/tok`（`77.5 tok/s`相当）まで詰まっている一方、毎トークン `scoresBuf` / `selectedGroupsBuf` / `partialOutBuf` / `partialLSEBuf` の確保・解放（30 回/tok）と 50 回の追加ディスパッチが `~3.5 ms/tok` のオーバーヘッドを生んでいます。永続スクラッチバッファ再利用と Indexer/Top-K 融合で `d=4096` の `68+ tok/s` 化を狙います。
2. **マルチ GPU チャンク Prefill の GPU 0 / GPU 1 重複率改善**: `pp4096` の GPU 0 合計は `1,778 ms`（`111 ms/chunk`）、GPU 1 合計は `1,361 ms`（`85 ms/chunk`）であるにもかかわらず、壁時計は `2,687 ms`（`168 ms/chunk`）かかっており、GPU 0/1 の利用率が交互に落ちるパイプラインバブルが残っています。ステージ間非同期ハンドオフを Prefill チャンクへも拡張することで、さらなる大幅短縮が見込めます。
