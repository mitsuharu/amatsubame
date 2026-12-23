# 46. Vulkan Decode 最適化 第 2 弾：MoE 直接 `Q8_1` 出力（16 ワープ占有率最適化）・5 ウェーブ並列化・GPU 1 非同期先行記録

本ドキュメントでは、PR #72 で実装した **Decode（`seqLen == 1`）特化の MoE 直接 `Q8_1` 出力・5 ウェーブ並列化・ゼロスレッド次段 GPU コマンド先行記録（`AsyncStageHandoffBackend`）** の数式・GPU マイクロアーキテクチャ上の設計意図・実機での失敗と改善の教訓を解説します。

---

## 1. PR #71 後の残存ボトルネック（2× RTX 5060 Ti 16 GB）

PR #71 で非 MoE `Q8_0` 射影・HC Up 融合・2 段並列 Argmax を最適化した後、2× RTX 5060 Ti での Decode 1 トークン（`seqLen == 1`）には大きく 2 つのボトルネックが残っていました。

1. **MoE 層内の `gate_up → quantize_q8_1 → down` 直列依存とバリア（40 層分）**:
   - 従来経路では毎層で `linear_<fmt>_dp4a_gate_up_id` が中間 FP32 テンソル `act[8, 512]`（16 KB）を VRAM へ書き出し、フルパイプラインバリアを挟んで `quantize_q8_1` で `Q8_1`（5.12 KB）へ再量子化し、再びバリアを挟んで `linear_<fmt>_dp4a_id`（`down_proj`）を実行していました。
   - さらに Shared Expert（`sharedGate/Up → siluMul → sharedDown → sigmoidScaleRows`）と Routed Expert が直列に記録されており、1 層あたり 8 回（全 40 層で 320 回）の GPU バリアが発生していました。
2. **GPU 0 完了待ち中の CPU アイドルと GPU 1 コマンド記録の直列化**:
   - 連続層分割（GPU 0: `0..<20` 層、GPU 1: `20..<40` 層 + `lm_head`）では、CPU が GPU 0 の完了を `vkWaitForFences` で `~4.5 ms` ブロック待機した後で、初めて GPU 1 の約 400 ディスパッチを `~1.8 ms` かけて記録し、さらに `kickPendingWork()` で 2 回の `vkQueueSubmit` を発行していました。

---

## 2. MoE 融合 Gate+Up+SiLU 直接 `Q8_1` 出力（`linear_moe_gate_up_q81_dp4a.comp`）

### 数式

各ルーティングスロット $s \in \{0, \dots, K-1\}$（$K = 8$）と連続 32 出力列 $j \in \{32b, \dots, 32b + 31\}$（ちょうど 1 つの `Q8_1` ブロック）に対し、1 ワークグループ内で次を一気通貫で計算します。

$$
a_{s, j} = \mathrm{SiLU}\!\left(x \cdot W^{(e_s)}_{\mathrm{gate}, j}\right) \cdot \left(x \cdot W^{(e_s)}_{\mathrm{up}, j}\right)
$$

$$
d = \frac{\max_{r=0}^{31} |a_{s, 32b+r}|}{127}, \qquad
q_r = \mathrm{clamp}\!\left(\mathrm{roundEven}\!\left(\frac{a_{s, 32b+r}}{d}\right), -127, 127\right), \qquad
s_q = d \sum_{r=0}^{31} q_r
$$

結果をそのまま `Q8_1` ブロック（`[d, s_q, q_0..q_31]` = 10 `uint32` = 40 B）として書き出し、次段の `down_proj`（既存の 1 列/ワープ・4,096 WG 高並列 `linear_<fmt>_dp4a_id`）へ直接供給します。`Q4_K` / `Q5_K` / `Q6_K` / `IQ4_XS` の全 4 形式を単一 GLSL ソースのプリプロセッサ分岐で生成しています。

### 設計上の 2 つの重要な実機教訓

#### 教訓 A: 16 ワープ × 2 列/ワープ（512 スレッド/WG）による SM 占有率 100% 化

`routedInter = 512, topK = 8` のとき、1 WG = 32 出力列のためグリッドは $16 \times 8 = 128$ WG になります。

- **初期実装（8 ワープ × 4 列/ワープ = 256 スレッド/WG）**:
  - 128 WG × 8 ワープ = **1,024 ワープ** となり、RTX 5060 Ti（36 SM × 48 ワープ/SM = **1,728 ワープ**）の **59% しか埋まらず**、さらに 4 列分の累算器（`accG[4]`, `accU[4]`）によるレジスタ圧増が重なり、GPU 0 合計は `5.95 ms` に留まりました。
- **改善後（16 ワープ × 2 列/ワープ = 512 スレッド/WG）**:
  - 128 WG × 16 ワープ = **2,048 ワープ** で第 1 ウェーブから **SM ワープ占有率 100%** に達し、ワープあたりの累算器も半分（`accG[2]`, `accU[2]`）へ軽減。入力 `xQ8`（2.56 KB）は全 16 ワープで L1 キャッシュ共有されるため VRAM 帯域増はゼロです。
  - 実機 A/B 比較では、この 10 行の変更だけで GPU 0 合計が **`5.95 → 5.67 ms`（`-0.28 ms`）**、GPU 1 合計が **`9.20 → 8.78 ms`（`-0.42 ms`）**、クリーン Decode 壁時計が **`58.82 → 60.04 tok/s`（平均 `58.10 → 59.72 tok/s`）** へ一気に伸びました。

#### 教訓 B: `down_proj` の 4 列/ワープ化を採らず既存 4,096 WG `dp4a_id` を維持した理由

当初 `down_proj` も 4 列/ワープへ統合する専用カーネル（1,024 WG）を試作しましたが、`routedDown` は `inFeatures = 512`（K ブロック数 = 2）と短く、1,024 WG へ削減＋22 レジスタの入力キャッシュ＋4 回の `subgroupAdd` 直列化により逆に `+1.96 ms/tok` 悪化しました。既存の `linear_<fmt>_dp4a_id`（4,096 WG・1 列/ワープ）は入力 `binding = 0` に直接 `Q8_1` バッファを受け取れるため、`gate_up_q81_dp4a` の出力 `qActBuf` を無変換で直結する構成が最速でした。

#### 教訓 C: `Q4_K`/`Q5_K` の `lWord == 0` 減算と `IQ4_XS` レジスタ LUT

- `dm.y * float(m1) * sxLo` の減算を三項演算子で全レーン実行すると浮動小数点丸め差（1 ULP）で 5 トークン目に僅差分岐が生じたため、既存 `dp4a` と同じ `if (lWord == 0u)` 分岐へ揃えて **100% ビット一致** を達成しました。
- `linear_iq4_xs_dp4a.comp` と `linear_moe_gate_up_q81_dp4a.comp` の双方で、16 要素の量子化 LUT を `const uint[4]` 配列ではなくレジスタ上の `uvec4` ビット抽出（`lutU8`）に統一し、ローカルメモリスピルを排除しました。

---

## 3. 5 ウェーブ並列 Decode MoE（`forwardIndirectMoEDecode`）

`VulkanIndirectMoE.swift` に Decode（`seqLen == 1`）専用の 5 ウェーブ実行計画を実装し、1 層あたりの MoE GPU バリアを **8 回 → 4 回（全 40 層で 160 バリア削減）** へ圧縮しました。

```mermaid
flowchart LR
    W1["Wave 1 (5 並列)<br/>router / sharedGate / sharedUp<br/>sharedExpertGate / quantize_q8_1(x)"]
    W2["Wave 2 (2 並列)<br/>siluMul(shared) / moe_topk"]
    W3["Wave 3 (2 並列)<br/>sharedDownProj<br/>gate_up_q81_dp4a"]
    W4["Wave 4 (2 並列)<br/>sigmoidScaleRows<br/>down_dp4a_id"]
    W5["Wave 5 (1)<br/>moeReduceWeighted"]
    W1 -->|"Barrier 1"| W2 -->|"Barrier 2"| W3 -->|"Barrier 3"| W4 -->|"Barrier 4"| W5
```

また `VulkanIndirectMoE.swift` 内の全間接ディスパッチを `lookupBuffers` + スタック割当 `dispatch2..5` へ統一し、MoE 記録経路からもヒープ確保を排除しました。

---

## 4. ゼロスレッド次段 GPU コマンド先行記録（`AsyncStageHandoffBackend`）

### 設計原理（Vulkan Spec Section 6.9 の `HOST_COHERENT` 保証）

別スレッドやロック競合を増やさず、メインスレッド 1 本のまま GPU 0 実行と GPU 1 コマンド記録を完全に並列化します。

```mermaid
sequenceDiagram
    participant CPU as メインスレッド (CPU)
    participant G0 as GPU 0 (Layers 0..19)
    participant G1 as GPU 1 (Layers 20..39 + lm_head)

    CPU->>G0: Layers 0..19 記録 + beginAsyncStageDownload (vkQueueSubmit・非同期)
    activate G0
    Note over CPU,G0: GPU 0 実行中に CPU が止まらず GPU 1 全 ~400 コマンドを先行記録 (~1.8 ms)
    CPU->>G1: recordDeferredStageUpload (vkCmdCopyBuffer のみ記録、fill は遅延)
    CPU->>G1: Layers 20..39 + finalMixer + lmHead + argmaxRows を 1 バッチへ記録
    CPU->>G0: vkQueueSubmit(G1) 直前フック → finishAsyncStageDownload (残り ~2.5 ms 待機)
    deactivate G0
    CPU->>G1: HOST_COHERENT ステージングへ 32 KB 直接 memcpy → vkQueueSubmit(G1) (1 回のみ)
    activate G1
    CPU->>G1: vkWaitForFences(G1) → 4 B argmax 取得
    deactivate G1
```

- **安全性**: Vulkan 仕様（Memory Model / Host Write Ordering）により、`vkQueueSubmit` 呼び出し前に `HOST_COHERENT` メモリへ完了したホスト書込は、そのサブミッション内の全デバイスコマンド（先頭の `vkCmdCopyBuffer` を含む）から自動的に可視になります。そのため、ステージング領域の中身がまだ空の状態で `vkCmdCopyBuffer` と後続 400 コマンドをすべて記録しておき、`vkQueueSubmit(gpu1)` の直前フック（`pendingPreSubmitHook`）で GPU 0 完了待ち + 32 KB `memcpy` を行うだけで厳密に整合します。
- **副次効果**:
  1. GPU 1 側の `kickPendingWork()` をスキップして全 ~400 コマンドを単一バッチへまとめることで、GPU 1 の `submits` を **`2 → 1`** へ削減し、立ち上げバブルを解消。
  2. GPU 0 → CPU `[Float]`（32 KB）の中間配列確保を排除し、GPU 0 ダウンロードステージングから GPU 1 アップロードステージングへ直接 `memcpy`。
  3. エラー発生時は `defer` で `cancelAsyncStageDownload` と `clearPendingDeferredUpload` を確実に呼び出し、フェンスやフックの残留を防ぎます。

---

## 5. 2× RTX 5060 Ti 実機 A/B 実測結果

同一マシン状態（GPU 0: `2872 MHz`、GPU 1: WDDM 省電力クロック `1522 MHz` 張り付き状態）で Release ビルド・診断環境変数 OFF のクリーン計測を行いました。

| 指標（`Qwen4-35B-A3B` UD-Q4_K_M / `64/64`） | PR #70 対照 | PR #71 | **PR #72（本 PR・16 ワープ）** | 改善（対 PR #71 / 対 PR #70） |
| --- | ---: | ---: | ---: | --- |
| 通常 Decode `f32` KV（壁時計・ピーク） | 50.96 tok/s (`19.62 ms/tok`) | 57.70 tok/s (`17.33 ms/tok`) | **60.04 tok/s (`16.66 ms/tok`)** | **`-0.67 ms/tok` (+4.1%) / `-2.96 ms/tok` (+17.8%)** |
| 通常 Decode `f32` KV（2 回平均） | — | 57.05 tok/s (`17.53 ms/tok`) | **59.72 tok/s (`16.74 ms/tok`)** | **`+2.67 tok/s` (+4.7%)** |
| GPU 0 合計 GPU 時間（`2872 MHz`・`AMATSUBAME_GPU_TIMING=1`） | 6.65 ms | 5.78–5.90 ms | **5.67–5.70 ms** | **`-0.20 ms` / `-0.98 ms` (-14.7%)** |
| GPU 1 合計 GPU 時間（`1522 MHz`・クリーンステップ） | — | 9.23 ms | **8.78 ms** | **`-0.45 ms` (-4.9%)** |
| GPU 0 `waitMs`（`AMATSUBAME_PROFILE=1`） | 4.95 ms | 4.49 ms | **2.40–2.53 ms** | **約 `-2.0 ms` の CPU 記録を隠蔽** |
| GPU 1 `submits` / `waits` | 2 / 2 | 2 / 2 | **1 / 1** | **GPU 1 提出回数を半減** |
| MoE `quantize_q8_1(act)` / 中間 FP32 `act` 確保 | 40 回 / 40 個 | 40 回 / 40 個 | **0 回 / 0 個** | **完全撤廃（バリア 160 回削減）** |
| 生成トークン決定論性（通常 `f32`） | `[82, 13, 198, 760, ...]` | `[82, 13, 198, 760, ...]` | `[82, 13, 198, 760, ...]` | **100% ビット一致** |
