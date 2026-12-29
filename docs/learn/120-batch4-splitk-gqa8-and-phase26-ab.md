# 120. Batch-4（`seq=1..4`）Dense/Sparse Split-K GQA-8 と Phase 26-4 A/B 実証（`Q3_K` ドラフト・`Q8_0` CoopMat 先読み）

## 1. 背景とボトルネック分析

Phase 26-1〜26-3 で単発 Decode（`2× UD-Q4_K_M`: `94.49 tok/s` / `1× UD-IQ2_M`: `103.26 tok/s`）および Prefill（`2× Q4 pp256`: `2,099 tok/s` / `pp2048`: `3,883 tok/s`）が大幅に前進した結果、残る主要な最適化対象は **MTP 投機検証バッチ（`seqLen = 2..4`）** の Attention 経路と長コンテキスト MTP 速度となりました。

従来の `VulkanBackend+Attention.swift` には 2 つの構造的ギャップがありました。

1. **`seqLen = 2..3`（`MTP draft=1..2` および末尾部分検証）のスカラー `gqa_attention` 転落**:
   - `allowSplitK` / `allowSparseSplitK` が `seqLen == 1` 専用、かつ `useGQA8` / `useSparseGQA8` が `seqLen >= 4` 専用だったため、`seqLen = 2..3` では Dense / Sparse ともに **1 Q ヘッド = 1 WG のスカラー `gqa_attention` / `gqa_attention_sparse`**（KV 8 重読込）へ転落していました。
2. **中〜長コンテキスト MTP 検証（`seqLen = 2..4`, `d = 64..4096`）での WG 占有率不足**:
   - `seqLen == 4` でも `gqa_attention_gqa8` / `gqa_attention_sparse_gqa8` は `numKVHeads × seqLen = 2 × 4 = 8 WG` しか発火せず、RTX 5060 Ti の 36 SM の大半が遊休化していました。

## 2. 設計と実装詳細：Batch-4 Dense/Sparse Split-K GQA-8

### 2.1 Z 軸トークン並列化（Push Constant 変更 0・SMEM 増加 0）

既存の単発 Decode 用 GQA-8 Split-K シェーダー 4 本（FP16 / Q8_0 × Dense / Sparse）と Stage 2 シェーダー 2 本を、Push Constant レイアウトを変えずに **`gl_WorkGroupID.z`（Stage 1） / `gl_WorkGroupID.y`（Stage 2）= トークン添字 `tok ∈ [0, seqLen)`** へ拡張しました。

- **Dense Stage 1（`gqa_attention_splitk_gqa8_stage1.comp`）**:
  - `tokValidKeys = min(pc.validKeyCount + tok, pc.totalKVLen)` により、各検証トークンの厳密な因果マスク長をトークンごとに算出。
  - `flatHead = tok * pc.numQHeads + qHead` で `Q` 読込と `partialOut` / `partialLSE` 書込スロットを一意に分離。
- **Sparse Stage 1（`gqa_attention_sparse_splitk_gqa8_stage1.comp`）**:
  - `tokValidTokens = min(pc.validTokens + tok, pc.totalKVLen)` と `selBase = tok * pc.groupBudget` をトークンごとに解決し、`compressRatio = 4` のグループ境界をバッチ内で跨ぐ場合（例：`pastLen = 638, seqLen = 4` で `completeGroups` が 159→160 に遷移）でも各トークンが自身の選択グループ配列と未完末尾を厳密参照する構造に統一。
- **Stage 2（`gqa_attention_splitk_stage2_vec4.comp` / `gqa_attention_splitk_stage2.comp`）**:
  - `groupCountY = seqLen` で `flatHead = tok * pc.numQHeads + qHead` の部分結果を Online Safe-Softmax で集約。
- **ホスト側（`VulkanBackend+Attention.swift`）**:
  - Dense は `(2...4).contains(seqLen) && canUseGQA8SplitK && validKeyCount >= 32`、Sparse は `(2...4).contains(seqLen) && useGQA8SparseSplitK && totalSelected >= 512` で Batch-4 Split-K GQA-8 を有効化し、短文フォールバックの `useGQA8` / `useSparseGQA8` 下限も `seqLen >= 4` → `seqLen >= 2` へ引き下げてスカラー転落経路を完全に塞ぎました。
  - これにより `seqLen = 4, d = 2048` では WG 数が `8 WG` → **`2 × 32 × 4 = 256 WG`**（36 SM を完全飽和）へ増加し、`seq=3 @ d=2048` の Sparse Attention 8 層合計は **`0.33 ms`（`0.041 ms/層`）** まで短縮されました。

## 3. 実機 A/B 検証で不採用とした 2 案の記録

Phase 26-4 ではロードマップ候補の 2 案についても実装・クリーン Release A/B 計測を行い、数値根拠に基づき不採用・撤去しました。

### 3.1 `Q3_K` MTP ドラフト専用 `lm_head`（`quantize_to_q3_k` + `linear_q3_k_dp4a_2col`）

- **仮説**: 現行の `Q4_K` ドラフト `lm_head`（`286 MB`, `0.68 ms/回`, GDDR7 理論帯域の 94%）を `Q3_K`（`219 MB`, -23%）へ圧縮すれば MTP ドラフトが高速化する。
- **実測 A/B 結果（クリーン Release・RTX 5060 Ti）**:
  - **2× `UD-Q4_K_M` `MTP d=3`**: 受諾率が **`92.00% → 81.48%`** へ低下し、スループット **`177.77 → 150.52 tok/s`**、さらに 1 検証あたりの単価も **`19.69 → 20.93 ms/verify`（+1.24 ms 悪化）**。
  - **1× `UD-IQ2_M` `MTP d=3`**: 受諾率が完全同一（`59.70%`）の条件でも **`19.76 → 20.43 ms/verify`（+0.67 ms 悪化）**。
- **原因**: `Q3_K` の 110 B ブロックは `hmask`/`qs`/`scales` が非整列かつビット分解が複雑なため、コアレス読込にブロックあたり 36 回の `subgroupShuffle`（`SHFL.IDX`）を要し、ゼロシャッフル・128-bit `uvec4` で 94% 帯域に到達している `Q4_K` と比べて ALU / SHFL ボトルネックへ陥ったため。結果、**現行 `Q4_K` ドラフト `lm_head` が帯域・受諾率の両面で最適解**と実証されました。

### 3.2 `linear_q8_0_coopmat.comp` のソフトウェアパイプライン先読み（20 レジスタ追加）

- **仮説**: `k = 0..K` ループ内で `blk + 2` のグローバルロード（`pA[8]`, `pD[4]`, `pQ0[4]`, `pQ1[4]`）を Tensor Core MMA 16 発の前へ先発行すれば、追加 SMEM 0 のままレイテンシを隠蔽できる。
- **実測 A/B 結果（クリーン Release・2× `UD-Q4_K_M`）**:
  - `pp256`: `121.96 → 138.03 ms`（`-11.6%` 悪化）
  - `pp2048`: `527.46 → 565.11–575.50 ms`（`-6.7%` 悪化）
  - `pp4096`: `1,231.58 → 1,627.83 ms`（`-24%` 悪化）
- **原因**: 20 本のライブ先読みレジスタ追加が Blackwell SM のレジスタ占有率境界（4→2 WG/SM 低下またはローカルスピル）を跨ぎ、ワープ切替によるレイテンシ隠蔽能力を逆に損ねたため。即時リバートし、回復（`pp256`: `121.55 ms` / `2,106.2 tok/s`）を確認しました。

## 4. 実測パフォーマンス（Windows・RTX 5060 Ti 16 GB・Release クリーン条件・100% ビット一致）

| ベンチマーク（`f16` KV） | 変更前（Phase 26-3 / 24-1） | **Phase 26-4** | 改善・特徴 |
| --- | ---: | ---: | --- |
| **2× `UD-Q4_K_M` `MTP d=3 @ d=64`** | `172.88–177.77 tok/s` (`19.69–20.25 ms/verify`) | **`179.26–180.65 tok/s` (`5.54 ms/tok`, `19.37 ms/verify`)** | **初の 180 tok/s 突破!!**（64/64 ビット一致） |
| **2× `UD-Q4_K_M` `MTP d=2 @ d=64`** | `145.19 tok/s` *(Phase 24-1)* | **`160.92 tok/s` (`6.21 ms/tok`, `17.02 ms/verify`)** | **+10.8%・`seq=3` スカラー転落完全解消!!** |
| **2× `UD-Q4_K_M` `MTP d=3 @ d=2048`** | — *(旧 `gqa_attention_gqa8` 8 WG)* | **`156.62 tok/s` (`6.38 ms/tok`, `21.17 ms/verify`)** | **2K 長文 MTP で 156.6 tok/s!!** |
| **2× `UD-Q4_K_M` `MTP d=2 @ d=2048`** | — *(旧スカラー `gqa_attention_sparse`)* | **`141.22 tok/s` (`7.08 ms/tok`, `18.59 ms/verify`)** | **Sparse 8 層計 `0.33 ms` (`0.041 ms/層`)!!** |
| **2× `UD-Q4_K_M` `MTP d=3 @ d=4096`** | — *(旧 `gqa_attention_sparse_gqa8` 8 WG)* | **`169.95 tok/s` (`5.88 ms/tok`, `21.81 ms/verify`)** | **4K 長文 MTP で 170 tok/s!!**（100% 受諾） |
| **1× `UD-IQ2_M` `MTP d=3 @ d=64`** | `132.22 tok/s` (`19.85 ms/verify`) | **`133.70 tok/s` (`7.48 ms/tok`, `19.63 ms/verify`)** | **単機 16 GB 過去最高更新!!** |
| **1× `UD-IQ2_M` `MTP d=3 @ d=2048`** | — | **`138.43 tok/s` (`7.22 ms/tok`, `20.69 ms/verify`)** | **単機 16 GB・2K 長文で 138.4 tok/s!!** |
| **2× `UD-Q4_K_M` `pp256`** | `2,098.97 tok/s` (`121.96 ms`) | **`2,106.21 tok/s` (`121.55 ms`)** | Prefill 回帰ゼロ（2,100 tok/s 突破!!） |
