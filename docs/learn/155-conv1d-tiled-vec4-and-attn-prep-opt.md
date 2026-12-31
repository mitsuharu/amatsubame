# 155: 2D 時間タイル 128-bit `vec4` `causal_conv1d_silu`・Wave32 単一バリア `attn_qkv_split_norm_rope`・PLE インプレース加算（Milestone 30 完了）

Phase 35-3（Milestone 30 最終 PR）では、Prefill の残存補助ボトルネック 3 箇所（`causal_conv1d_silu`・`attn_qkv_split_norm_rope`・PLE 残差加算）を解消し、**単機 16 GB GPU（`1× UD-IQ2_M`）で `pp2048` 初の 3,000 tok/s 超え（`680.30 ms` / `3,010.42 tok/s`）** と **`pp256` `90.57 ms`（`2,826.64 tok/s`）** を達成しました。

---

## 1. `causal_conv1d_silu_tiled_vec4`：WAR 競合ゼロの 2D 時間タイル＋128-bit `vec4`

### 1.1 旧実装のボトルネック

GatedDeltaNet（30 層）および PLE の `causal_conv1d_silu.comp` は、従来 `groupCountX = convDim / 256`（`convDim = 8192` で **32 WG のみ**・36 SM GPU で 4 SM 遊休）・`groupCountY = 1` の構成で、1 スレッドが全 `seqLen` ステップ（`seq = 256` で 256 反復）をスカラー `float[]`（`LDG.E.32` / `STG.E.32`）で直列実行していました。

1 チャンクあたり `8.39 MiB` 読込＋`8.39 MiB` 書込 × 30 層 = **`504 MiB`/chunk（`pp4096` で `8.06 GB`）** をわずか 32 WG のスカラー命令で捌いていたため、SM 占有率・メモリ命令効率ともに大きく不足していました。

### 1.2 時間軸並列化と WAR 競合ゼロの履歴更新設計

`kernelSize == 4` の Causal Conv1D は再帰を持たない FIR フィルタであり、時刻 $t$ の出力は $(x_{t-3}, x_{t-2}, x_{t-1}, x_t)$ のみに依存します。

$$
y_{t, c} = \operatorname{SiLU}\!\left(h_{0, c} w_{c, 0} + h_{1, c} w_{c, 1} + h_{2, c} w_{c, 2} + x_{t, c} w_{c, 3}\right)
$$

ここで最大の設計課題は `updateHistory == true` 時の `histData` に対する **WAR（Write-After-Read）競合** です。`tileY == 0` が初期 `histData` を読み込むのと同時に末尾タイルが `histData` を上書きすると、別 WG 間の非同期実行によりデータ競合が発生します。

本 PR では追加バッファ・追加バリア・アトミック命令を一切使わずに、次の構造で競合を完全に排除しました。

1. **16 トークン時間タイル × `local_size_x = 64`（256 チャネル/WG）**:
   - `convDim = 8192` で `groupCountX = 32`、`groupCountY = ceil(seqLen / 16)`（`pp64` で **128 WG**、`pp256` で **512 WG** — 並列度 **4〜16×**）。
   - `xData4` / `yData4` を 128-bit `vec4` で読み書きし、2 ステップアンロールで次トークンの `LDG.E.128` と現在トークンの `exp()` / 除算を重複実行。
   - 重み `wData4[cBase + 0..3]` は 4 本の `LDG.E.128` でタイル先頭に 1 回だけロードしてレジスタ内で 4×4 転置。
2. **単一インボケーション所有による WAR 競合ゼロ更新**:
   - `tileY == 0` のみが冒頭で `histData` を読み込み、自タイル（`t = 0..<min(16, seqLen)`）を処理した**後で**、同じスレッドがシーケンス末尾 3 トークン（`xData4[seqLen - 3 .. seqLen - 1]`）を `histData` へ書き戻す。
   - `tileY > 0` は常に $t_0 \ge 16 \ge 3$ のため前段 3 トークンを `readonly` の `xData4[t0 - 3 .. t0 - 1]` から直接取得し、`histData` へ一切アクセスしない。

これにより、`histData` の各要素の読込・書込は常に **同一スレッドのプログラム順** に直列化され、Vulkan メモリモデル上で完全に競合フリーかつ 0 ULP でスカラー版と一致します。

---

## 2. `attn_qkv_split_norm_rope` 単一バリア化＋`dispatch7`・PLE インプレース加算

1. **`attn_qkv_split_norm_rope.comp`**:
   - Wave32 環境（`gl_SubgroupSize == 32u`）の `computeInvRms` で 8 ワープの部分和 `sWarp[0..7]` を全スレッドで直接左→右合算する経路を追加し、ヘッド毎の同期バリアを **2 回 → 1 回** へ半減・`tid == 0` 直列ループを撤廃しました（0 ULP 厳密一致のため左→右の加算順序と元の RoPE 角度式を維持）。
   - `VulkanBackend+SamplingAndVision.swift` の呼び出し側を 2 回の `lookupBuffers` + ヒープ配列 `[VkBuffer]` 確保から、単一ロック 7 引数 `lookupBuffers` + スタックタプル `pipe.dispatch7` へ統合しました。
2. **PLE インプレース加算（`Qwen4Model+Forward.swift`）**:
   - `elementwiseAdd(lhs: hiddenStates, rhs: pleOut, output: hiddenStates)` へ変更し、PLE 層での 8 MiB 一時バッファ確保と L2 ライトアロケートを排除しました。

---

## 3. 実測結果（Windows 11 + 2× RTX 5060 Ti 16 GB・Release クリーン計測）

| 条件 | Phase 35-2 (`dc2b54f`) | Phase 35-3（本 PR） | 差分 / 備考 |
| --- | ---: | ---: | --- |
| **`1× UD-IQ2_M` `pp256`** | `91.36 ms` (`2,802.0 tok/s`) | **`90.57 ms` (`2,826.6 tok/s`)** | **`-0.79 ms`・初の 91 ms 切り!!** |
| **`1× UD-IQ2_M` `pp2048`** | `687.24 ms` (`2,980.1 tok/s`) | **`680.30 ms` (`3,010.4 tok/s`)** | **`-6.94 ms`・単機 16 GB 初の 3,000 tok/s 突破!!** |
| **`2× UD-Q4_K_M` `pp64`** *(19/21)* | `47.63 ms` (`1,343.8 tok/s`) | **`47.23 ms` (`1,355.2 tok/s`)** | **`-0.40 ms`!!** |

- `AMATSUBAME_GPU_TIMING=1` 計測（`1× IQ2 pp256`）でクエリプール内 GPU 合計が `66.43 → 66.07 ms`（`-0.36 ms`、全 40 層換算 `~-0.50 ms/chunk`）へ短縮。
- 全 6 実モデル条件で `generated_tokens` は 100% ビット一致。
- Vulkan Validation Layer 有効化テスト（`testPhase35CausalConv1DTiledVec4Parity`＋`VulkanQwen4ParityTests` 全 16 テスト）すべて 0 エラーで通過。

---

## 4. Milestone 30（Phase 35）総括と天井到達判断

Phase 35 の 3 PR（#226〜#228）により、Prefill 補助カーネルの 128-bit `vec4` 化・Split-K 融合（-110 発火/-110 フルバリア/chunk）・2D 時間タイル `vec4` Conv1D・単一バリア Attention 前処理を完了しました。再プロファイルの結果、主要 Decode カーネルは GDDR7 理論帯域の 94–96%、主要 Prefill カーネルはすべて CoopMat + `uvec2` + ゼロ `sC` + 128-bit `vec4` 補助カーネルへ到達し、残余の単体改善余地はすべて 0.5% 未満となったため、本 PR をもって **Milestone 30（Phase 35）完了** とします。
