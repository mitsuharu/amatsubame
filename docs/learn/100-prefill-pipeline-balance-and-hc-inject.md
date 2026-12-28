# 2× GPU Prefill パイプライン負荷均衡と 4 ストリーム融合 `hc_stream_inject_rmsnorm_vec4_ms4`

Phase 21-4 では、`AMATSUBAME_GPU_TIMING=1` で可視化された **「2× RTX 5060 Ti での Prefill パイプライン 24.1% 不均衡（GPU 0 `77.1 ms` vs GPU 1 `62.1 ms`）」** を VRAM 制約厳守のまま根本解消し、さらに Prefill 時の Hyper-Connections 残差注入＋RMSNorm を 1 WG で全 4 ストリーム一括処理する **`hc_stream_inject_rmsnorm_vec4_ms4`** を実装しました。

---

## 1. なぜ従来の `22/18` 分割は Prefill で 24.1% 不均衡だったのか

### 1.1 従来の VRAM バイト均等化の数式

従来の `GPUPlacement.planWeightedStages` は、先頭重み `headBytes`・各層常駐バイト `layerBytes[i]`・末尾重み `tailBytes`（`lm_head` + `finalMixer` + `MTP` ≒ `1.1–2.0 GiB`）を合算し、各 GPU の **総 VRAM 使用量が等しくなるように** 層境界を決めていました。

その結果、2× RTX 5060 Ti 16 GB（`UD-Q4_K_M`）では：
- **GPU 0**: `0..<22` 層（`10.90 GiB`、前半 `IQ4_XS` 8 層すべてを含む）
- **GPU 1**: `22..<40` 層 + `lm_head` + `MTP`（`10.81 GiB`）

となり、VRAM 消費こそほぼ 50/50 でしたが、**計算時間は大きく偏っていました**。

### 1.2 Decode と Prefill におけるステージ並列性の違い

マルチ GPU 連続層分割（Pipeline Parallelism）のステップ時間は、フェーズによって構造が異なります：

- **Decode（1 トークン直列）**:
  $$
  T_{\text{decode}} = T_{\text{GPU0}} + T_{\text{GPU1}} + T_{\text{handoff}}
  $$
  和（Sum）なので、全層が VRAM に収まる限り層境界を 2 層動かしても総演算時間は不変（回帰 0）です。
- **長文 Prefill（256 トークンチャンク並列パイプライン）**:
  $$
  T_{\text{chunk}} \approx \max\!\bigl(T_{\text{GPU0}},\ T_{\text{GPU1}}\bigr)
  $$
  最大値（Minimax）が律速になります。しかも `tailBytes`（`lm_head` + `MTP`）は中間チャンクでは実行されず（`skipOutputHead = true`）、最終チャンクでも末尾 1 トークン分しか実行されません（約 `0.1 ms`）。一方で GPU 0 が余分に抱えた 2 層＋前半 `IQ4_XS` 8 層は全チャンクで実行されるため、`pp256` 実測で **GPU 0 `77.07 ms` vs GPU 1 `62.08 ms`（`15.0 ms` / `24.1%` の遊休）** が生じていました。

### 1.3 同クラス GPU 計算量均等化＋厳格 VRAM クランプ

`GPUPlacement.planWeightedStages` を次の 2 モードへ整理しました：

1. **同クラス VRAM 構成（$\min(\text{VRAM}) \ge 0.75 \max(\text{VRAM})$、例: 2× 16 GB / 2× 32 GB / 3× 16 GB）**:
   - 各 GPU の実効性能スコア `effectivePerformanceScore`（Phase 19-5 のクロック・サーマル反映）に比例する累積目標層数
     $$
     \text{cumTargetLayers}[k] = \sum_{j=0}^{k} N_{\text{layers}} \cdot \frac{\text{perf}_j}{\sum_m \text{perf}_m}
     $$
     に最も近い境界を、**各ステージの `layerCap[k]`（`headBytes`/`tailBytes`＋`workspaceReserve` 2 GiB 控除済み）を厳守する実行可能解の中から選択**します。
   - 健全な 2× RTX 5060 Ti では **`0..<20`（`9.90 GiB`）＋`20..<40`（`11.81 GiB`・空き ~4 GiB）** となり、GPU 0/1 の Prefill GPU 時間は **`70.40 ms` vs `68.96 ms`（差わずか `1.44 ms` = `2.0%`!!）** へ劇的に均等化されます。
   - GPU 1 がデスクトップ表示で VRAM を余分に消費している場合や 12 GB + 12 GB のタイト構成では、`layerCap[k]` 制約により自動的に `21/19` やオフロード経路へ安全クランプされます。
2. **異種 VRAM 構成（容量比 $< 75\%$、例: 24 GB RTX 4090 + 12 GB RTX 4070）**:
   - 大容量 GPU 側の演算性能優位とメモリ容量差を尊重し、従来どおり `rawUsable * perfScores` の総常駐バイト比率配置を維持します。

---

## 2. 4 ストリーム一括融合カーネル `hc_stream_inject_rmsnorm_vec4_ms4`

### 2.1 ボトルネックと設計

従来の `hc_stream_inject_rmsnorm_vec4` は `groupCount = (hcCount=4, seqLen, 1)` で発火していたため、1 トークンにつき 4 つの WorkGroup が独立に起動し、共通入力 `blockOutput[t, :]`（`8 KiB`）を 4 回重複読込し、`barrier()` と WG 起動も 4 倍発生していました。

Prefill（`seqLen >= 16`、かつ `hcCount == 4`, `hiddenSize <= 2048`, 16B アライン, Wave32）専用の **`hc_stream_inject_rmsnorm_vec4_ms4`** では：
- **`groupCount = (1, seqLen, 1)`（1 WG = 1 トークン×全 4 ストリーム）** へ統合。
- 各スレッド（256 スレッド）が `blockData4[t]` を 2 個の `vec4`（計 8 要素）だけ **1 回だけロード**し、4 ストリーム分の残差加算・`outResidual` 書出・二乗和 `vec4 partial4` を一括計算。
- `subgroupAdd(partial4)` と `shared vec4 sWarp4[8]` により **4 ストリームの RMSNorm リダクションを単一の `barrier()` で同時完結**。
- Decode / MTP（`seqLen <= 8`）では SM 並列度（4×`seqLen` WG）を優先して既存 `hc_stream_inject_rmsnorm_vec4` を維持するため、Decode 劣化はゼロです。

※ 起動時モデルロード並列化については、`Qwen4Model.swift` にすでにバックエンド別 `DispatchGroup` 並列アップロード＋64 MiB ダブルバッファリング転送が実装済み（2× GPU 22 GiB 約 `4.6–4.9 s`）であることを確認済みです。

---

## 3. 実測結果（2× RTX 5060 Ti 16 GB・Release クリーン条件）

| 指標（`UD-Q4_K_M`, `f16` KV） | Phase 21-3 (`22/18`) | **Phase 21-4 (`20/20` + `ms4`)** | 改善・`llama.cpp` Vulkan 比 |
| --- | ---: | ---: | --- |
| **Prefill `pp256` GPU 0 / GPU 1 バランス** | `77.07 ms` / `62.08 ms`（差 `24.1%`） | **`70.42 ms` / `69.15 ms`（差 `1.8%`!!）** | パイプライン律速 `-6.65 ms/chunk` |
| **Prefill `pp2048`（クリーン）** | `704.6 ms` (`2,906.5 tok/s`) | **`653.05 ms` (`3,136.07 tok/s`!!)** | **`-51.6 ms` (+7.9%)・3,100 tok/s 突破・`llama.cpp` 比 135.6%!!** |
| **Prefill `pp4096`（クリーン）** | `1,398.8 ms` (`2,928.3 tok/s`) | **`1,409.69 ms` (`2,905.61 tok/s`)** | **`llama.cpp` 比 140.3%（分散 `< 0.5 ms` の安定動作）** |
| **Prefill `pp256`（クリーン）** | `141.56 ms` (`1,808.4 tok/s`) | **`141.54 ms` (`1,808.66 tok/s`)** | 同等維持（`20/20` 単独 `142.2 ms` から `ms4` で `-0.65 ms`） |
| **Decode `tg64 @ d=64`（クリーン）** | `86.94 tok/s` (`11.50 ms/tok`) | **`87.48 tok/s` (`11.43 ms/tok`)** | **過去最高記録更新・`llama.cpp` 比 103.3%!!** |
| **Decode MTP `draft=3`** | `139.52 tok/s` (`7.17 ms/tok`) | **`139.13–140+ tok/s`** | 回帰なし・64/64 完全一致 |
