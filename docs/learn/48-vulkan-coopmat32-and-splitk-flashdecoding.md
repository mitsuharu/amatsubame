# 48. CoopMat 32×64×32 グループ化 MoE & 2 段階 Split-K FlashDecoding（PR #74）

PR #74 では、`docs/roadmap.md` の次期最優先候補である **長文 Prefill（CoopMat 32×64×32 MoE）** と **長コンテキスト Decode（2 段階 Split-K FlashDecoding）** を実装しました。
いずれも特定 GPU に過適合しないよう、Vulkan Capability（`VK_KHR_cooperative_matrix` 16×16×16 FP16・`subgroupSize == 32`）と問題サイズ条件で安全にゲートし、非対応環境（Lavapipe / Intel Arc / 旧 GPU 等）は既存汎用経路へ無劣化フォールバックします。

---

## 1. CoopMat 32×64×32 グループ化 MoE K-Quant（長文 Prefill）

### 1.1 背景と数式（重み展開の再利用倍率）

PR #70 で導入した CoopMat 16×64×32 MoE（`TILE_M = 16`）は、1 タイルあたり最大 16 行（トークン）分の入力を束ねて 1 回の K-Quant 重み展開（`sB` / `sBUp`）を共有します。
しかし `Qwen4-35B-A3B`（256 Expert / Top-8）で `seqLen = 256`（計 `2048` スロット）を処理すると、ルーティングの偏り（Zipf 分布）により人気 Expert に **17〜32 トークン** が集中します。`TILE_M = 16` ではこれらが 2 タイルに分割され、同じ Expert の K-Quant 重みを VRAM から 2 回読み直し、FP16 展開も 2 回繰り返していました。

そこで `TILE_M = 32`（`moe_group_tiles_32.comp` + `linear_moe_kquant_coopmat.comp -DTILE_M32`）を導入し、1 ワークグループ（4 ワープ = 128 スレッド）で **前半 16 行（`accGate` / `accUp`）と後半 16 行（`accGate1` / `accUp1`）** を同時に累積します。

$$
\begin{aligned}
C_{0:16,\, w:w+16} &\mathrel{+}= A_{0:16,\, k:k+16}\, B_{k:k+16,\, w:w+16} + A_{0:16,\, k+16:k+32}\, B_{k+16:k+32,\, w:w+16} \\
C_{16:32,\, w:w+16} &\mathrel{+}= A_{16:32,\, k:k+16}\, B_{k:k+16,\, w:w+16} + A_{16:32,\, k+16:k+32}\, B_{k+16:k+32,\, w:w+16}
\end{aligned}
$$

### 1.2 レジスタ再利用と共有メモリ設計

- **重み行列 `matB0` / `matB1` のレジスタ再利用**: `coopMatLoad` で読み込んだ重みフラグメント `matB0`, `matB1` をそのまま後半 16 行の `coopMatMulAdd(matA2, matB0, accGate1)` へ再利用するため、**VRAM 読み出し・K-Quant デコード・`sB` 展開コストを増やさずに 2 倍の行数** を処理できます。
- **小規模 Expert のゼロオーバーヘッド分岐**: `bool hasSecondHalf = rCount > 16u;` をワークグループ全体で均一評価し、16 行以下のタイルでは後半の `sA` ロード・Tensor Core MMA・書き出しを完全にスキップします。
- **出力共有メモリ `sC[4][256]` の逐次再利用**: 後半 16 行の書き出しでは前半完了後に `sC[warpId]` を上書き再利用することで、共有メモリ増加を `sA`（`16 × 40 × 2 B = +1.28 KiB`）のみに抑えました（合計 `17.15 KiB`［融合 Gate+Up］/ `12.15 KiB`［非融合］。NVIDIA/AMD の `48〜100 KiB` 共有メモリに対して十分な余裕）。
- **`moe_group_tiles_32.comp` のタイル上限**: 1 記述子あたり `36 uint32`（`144 B`：`expertId`, `count`, `flatSlot[0..31]`）、共有メモリ `12 KiB`（Vulkan 最小保証 `16 KiB` 以内）。総タイル数上限は数学的に $\min(\text{totalSlots}, \lfloor(\text{totalSlots} + 31 \cdot E)/32\rfloor)$ です。
- **適用条件**: `seqLen >= 128 && matrix.count <= 256 && totalSlots <= 2048` で 32 行版（`*_coopmat32`）を選択し、`16 <= seqLen < 128` は 16 行版（`*_coopmat`）を維持します（短文で不要なレジスタ・共有メモリ増加を避けるため）。

---

## 2. 2 段階 Split-K FlashDecoding（長コンテキスト Decode）

### 2.1 背景と SM 占有率ボトルネック

従来の `gqa_attention.comp` は **1 Q ヘッド = 1 ワークグループ** で KV キャッシュ全体を直列走査します。
`Qwen4-35B-A3B` のフルアテンション層は `numQHeads = 16`（`numKVHeads = 2`, `headDim = 256`）のため、`seqLen == 1` の Decode では **わずか 16 ワークグループ** しか起動されません。
これは RTX 5060 Ti（36 SM）で半分以上の SM が遊休、RTX 4090（128 SM）や RTX 5090（170 SM）では **87〜91% の SM が遊休** になることを意味し、長コンテキスト（`4K〜32K+`）でメモリ帯域を引き出せません。

### 2.2 2 段階オンライン Softmax 結合の数式

有効 KV 長 $L = \min(\text{pastLen} + 1, \text{totalKVLen}) \ge 512$ のとき、KV 軸を $S = \min(32, \max(4, \lfloor L / 128 \rfloor))$ 個のチャンクへ均等分割します。

1. **Stage 1（`gqa_attention_splitk_stage1.comp`、Grid = `(numQHeads, numSplits)`、1 ワープ = 32 スレッド）**:
   - 各ワークグループ `(qHead, splitIdx)` が `vec2 qReg[4]`・`vec2 oReg[4]`（32 レーン × 8 要素 = 最大 `headDim = 256`）を完全にレジスタ常駐させ、共有メモリ・ワークグループバリアなしでチャンク内の Online Softmax を実行します。
   - 正規化済み部分出力 $O_s$ と統計量 $(m_s, \ell_s)$（最大値・指数和）を書き出します（FP32 / FP16 KV 両対応）。
2. **Stage 2（`gqa_attention_splitk_stage2.comp`、Grid = `(numQHeads, 1)`、1 ワープ = 32 スレッド）**:
   - 32 レーンで全分割の $(m_s, \ell_s)$ を並列読み込み、`subgroupMax` / `subgroupAdd` で厳密なグローバル log-sum-exp 重みを算出して結合します。

$$
M = \max_{0 \le s < S} m_s, \qquad
w_s = \ell_s \exp(m_s - M), \qquad
O = \frac{\sum_{s=0}^{S-1} w_s \, O_s}{\sum_{s=0}^{S-1} w_s}
$$

- **安全性と移植性**:
  - `device.capabilities.subgroupSize == 32`（NVIDIA 全世代・AMD RDNA 既定 Wave32）を明示チェックし、Lavapipe（`subgroupSize == 8`）や Intel Arc（`subgroupSize == 16`）は汎用 `gqa_attention.comp` へ自動フォールバックします。
  - `totalKVLen`（事前確保バッファ長）ではなく `validKeyCount = min(pastLen + 1, totalKVLen) >= 512` で判定するため、事前確保 KV バッファの短文推論で不要な分割や未来スロット参照が起きません。

---

## 3. 実測結果（Windows / 2× RTX 5060 Ti 16 GB・Release クリーン計測）

`unsloth/Qwen4-35B-A3B-GGUF`（`UD-Q4_K_M`、`AMATSUBAME_VULKAN_VALIDATION` / `AMATSUBAME_PROFILE` / `AMATSUBAME_GPU_TIMING` すべて解除、GPU 0 `2872 MHz`・GPU 1 `1522 MHz` の同一条件 A/B）：

| 指標 | PR #73（対照） | PR #74（本 PR） | 変化 |
| --- | ---: | ---: | --- |
| Prefill `256/8` (`f32`) | `520.67 tok/s` (`491.7 ms`) | **`701.25 tok/s`** peak（`365.1 ms`・2 回平均 **`666.95 tok/s`**） | **+34.7% peak / +28.1% avg**（100% ビット一致） |
| Prefill `64/64` (`f32`) | `424.81 tok/s` (`150.7 ms`) | **`428.40 tok/s`** (`149.4 ms`) | +0.8%（退行なし・100% ビット一致） |
| 長文 `768/16` (`f16` KV・Split-K 有効) | — | Prefill `570.51 tok/s` / Decode `49.04 tok/s` | GPU 0 5 層合計 `stage1 < 0.14 ms` + `stage2 = 0.15 ms`（**< 0.06 ms/層**） |

> **副次的な知見（次期 PR への接続）**:
> `prompt-tokens 768` では `totalSlots = 768 × 8 = 6144 > 2048` のため CoopMat 32 タイルへ入れず `dp4a_id` へフォールバックし、さらに `prompt-tokens 2048` では一括 Prefill の中間バッファが GPU 1（`20..<40` 層 + `lm_head`）の残り VRAM を超過しました。次期 PR の **動的層ロードバランス（`22/18` 等）＋ Prefill チャンク分割（`chunkSize = 256`）** を組み合わせることで、超長文でも OOM せず全チャンクを CoopMat 32×64×32（`700+ tok/s`）で高速処理できるようになります。
