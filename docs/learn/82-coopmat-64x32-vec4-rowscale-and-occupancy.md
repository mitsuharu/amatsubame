# 82. 2 ウェーブ飽和 `64×32` & `vec4` `Q8_0` CoopMat・インプレース `vec4` 行乗算・GPU タイムスタンプ分離と VGPR 占有率クリフ（Phase 16-4）

Phase 16 の締めくくりとなる本 PR（Phase 16-4）では、Vulkan GPU タイムスタンプ計測のバリア漏れ（Timestamp Bleed）を修正して真のカーネル時間を可視化したうえで、**実機 Ablation による仮説検証**を通じて以下 4 点の最適化を実装しました。

1. **`AMATSUBAME_GPU_TIMING=1` 時の `ALL_COMMANDS` バリア＋`TOP_OF_PIPE` タイムスタンプ分離**（診断無効時オーバーヘッド 0）
2. **2 ウェーブ（`64` WG）SM 飽和基準の 3 段階 `Q8_0` CoopMat タイリング（`64×64` / `64×32` `linear_q8_0_coopmat32_m64` / `32×32`）**
3. **全 `Q8_0` CoopMat カーネルの入力 `X` 128-bit `vec4`（`LDG.E.128`）ロード化**
4. **128-bit `gather_scatter_rows_vec4` と Shared Expert インプレース `sigmoidScaleRows` による一時テンソル確保（40 回/チャンク）撤廃**

その結果、2× RTX 5060 Ti 16 GB（`f16` KV・クリーン Release）において **`pp64` `670.1–672.1 tok/s`（`95.2 ms`）・`pp256` `1,429.1–1,436.5 tok/s`（`178.2 ms`）・`pp2048` `2,260.9–2,261.6 tok/s`（`905.5 ms`, `llama.cpp b13559` Vulkan `NV_coopmat2v` 比 `97.8%` 到達!!）・`pp4096` `2,280.55 tok/s`（`1,796.1 ms`, `llama.cpp` Vulkan 比 `110.1%` 大幅逆転!!）**、さらに単機 **1× RTX 5060 Ti 16 GB でも `pp2048` `1,028.63 tok/s`（1,000 tok/s 突破・`1.99 s`・`llama.cpp` 比 `3.01×`!!）**、**12 GB 相当（`--vram-budget 11500`）でも `pp256` `611.3 tok/s`（+9.5%）・`pp2048` `690.8 tok/s`（`2.96 s`・3 秒切り）** を達成しました。

---

## 1. `AMATSUBAME_GPU_TIMING=1` におけるタイムスタンプ漏れと正確な分離

### 1.1 なぜ 260 KB コピーの `split_columns_vec4` が `17.9 ms` に見えたのか

修正前のプロファイルでは、`HyperConnection` の結合射影 `linear_q8_0_coopmat32 [260×8192]` の直後に走る `split_columns_vec4 [256×(256+4)]`（入出力合計わずか `532 KiB` の `vec4` 分割コピー）が見かけ上 `17.9 ms`（80 発火）を占めているように見えていました。

原因は `VulkanDevice+Commands.swift` のタイムスタンプ記録順序とパイプラインステージ指定にありました。

- 従来は `qStart` 記録の直前に `insertFullPipelineBarrier(cmd)`（`includeTransfer: false` = `COMPUTE_SHADER_BIT -> COMPUTE_SHADER_BIT`）を置き、直後に `vkCmdWriteTimestamp(..., VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qp, qStart)` を発行していました。
- Vulkan の仕様上、`dstStageMask = COMPUTE_SHADER_BIT` のバリアは後続 Compute ディスパッチの実行開始はブロックしますが、前段の `qEnd` やコマンド先頭で即時ラッチされるタイムスタンプ書き込みとの順序境界としては `ALL_COMMANDS_BIT` + `qStart: TOP_OF_PIPE_BIT` / `qEnd: BOTTOM_OF_PIPE_BIT` で挟まないと前段カーネルの残り実行時間が次カーネルの `[qStart, qEnd]` 区間へ漏れ出す場合があります。

### 1.2 修正内容

`AMATSUBAME_GPU_TIMING=1` が有効な場合のみ、各計測対象ディスパッチの前後を以下で厳密に分離しました（通常実行時は `timestampQueryPool == nil` のため追加命令・追加バリアは **完全ゼロ** です）。

```swift
insertFullPipelineBarrier(cmd: batchCommandBuffer, includeTransfer: true) // ALL_COMMANDS -> ALL_COMMANDS
vkCmdWriteTimestamp(batchCommandBuffer, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, qp, qStart)

try record(...)

insertFullPipelineBarrier(cmd: batchCommandBuffer, includeTransfer: true) // ALL_COMMANDS -> ALL_COMMANDS
vkCmdWriteTimestamp(batchCommandBuffer, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qp, qEnd)
```

これにより、`split_columns_vec4` の真の実行時間は **`< 0.05 ms`（80 回合計でも `< 1.5 ms`）** であり、真の支配項は `Q8_0` CoopMat 群（`[260×8192]` `[8192×2048]` `[2048×4096]` `[512×2048]` `[4096×2048]` の計 `63.6 ms`/チャンク）であることが正確に判明しました。

---

## 2. 実機 4-way Ablation の教訓：CoopMat への `exp()` Epilogue 融合が逆効果になる理由

当初の仮説では、「`linear_q8_0_coopmat32` の出力書き出し（Epilogue）に `split_columns` + `scaledSilu`（`exp(-x)`）や Shared Expert の `SwiGLU` を直接融合すれば、後続カーネル発火と一時バッファ往復を省いて高速化できる」と考え、実際に試作シェーダーを作成して 2× RTX 5060 Ti 実機でクリーン Release 4-way Ablation を行いました。

| 構成（2× RTX 5060 Ti `pp256` クリーン A/B） | 実測 Prefill 時間 | ベースライン比 | 備考 |
| --- | ---: | ---: | --- |
| `[A]` 融合なしベースライン | `192.79 ms` | `±0.00 ms` | `generated_tokens` 完全一致 |
| `[B]` `gather_scatter_rows_vec4` + インプレース `sigmoidScaleRows` のみ | `192.8–194.2 ms` | 同等（`pp64` `-5.2 ms` / 12 GB `+6.6%`） | 一時バッファ 40 個撤廃・ビット完全一致 |
| `[C]` `[B]` + CoopMat `SwiGLU` Epilogue 融合 | `196.98 ms` | **`+4.19 ms` 悪化** | 追加アキュムレータ＋`exp()` で VGPR 増加 |
| `[D]` `[B]` + CoopMat 2 出力分割 + `scaledSilu` Epilogue 融合 | `198.89 ms` | **`+6.10 ms` 悪化** | 4 SSBO バインディング＋`exp()` で占有率低下 |

### なぜ `< 50 µs` の後段カーネルを融合すると `+4〜6 ms` も遅くなるのか？

GPU シェーダーの **レジスタ割り当て（VGPR Allocation）は関数・カーネル単位の最大値で静的に決まる** ためです。

1. `Q8_0` CoopMat のホットループは、`K = 8192` の場合 `256` ステップ（`64×64` では `1,024` 回の Tensor Core `coopMatMulAdd`）を回します。
2. 末尾にわずか数行であっても超越関数 `exp()`・分岐・第 4 SSBO ポインタ計算を追加すると、ドライバのレジスタアロケータが割り当てるスレッドあたり VGPR 数が閾値（例: 64 → 72〜80 VGPR）を跨ぎ、**カーネル全体の SM あたり同時常駐 Workgroup 数（Occupancy）が 2 WG/SM → 1 WG/SM へ半減** します。
3. 結果として、もともと GDDR7 / L2 帯域で `< 0.05 ms` で終わっていた軽量 `vec4` 後処理（`split_columns_vec4`）を削る代わりに、`60 ms` 以上を占める Tensor Core 本体ループのメモリレイテンシ隠蔽能力を落としてしまいます。

> **設計指針**: Tensor Core（Cooperative Matrix）GEMM のような長ループ・高レジスタ圧カーネルには超越関数（`exp` / `tanh` 等）や余分な出力バインディングを混ぜず、**レジスタを極限まで絞って 2 WG/SM の占有率を守り、軽量な非線形処理は独立した 128-bit `vec4` カーネルに任せる** 方が圧倒的に高速になります。

---

## 3. 2 ウェーブ（64 WG）基準の 3 段階 `Q8_0` CoopMat タイリングと 128-bit `vec4` 入力ロード

### 3.1 1 ウェーブ（32〜36 WG）と 2 ウェーブ（64〜72 WG）の決定的な差

RTX 5060 Ti（36 SM、32 MB L2 キャッシュ）および RTX 4070（46 SM、36 MB L2 キャッシュ）において、Workgroup 数が SM 数と同程度（`32〜36` WG = **1.0 WG/SM 未満〜ちょうど 1.0 WG/SM**）しかない状態には 2 つの弱点があります。

1. **遊休 SM の発生**: `32` WG では 36 SM 中 **4 SM（11%）**、46 SM 中 **14 SM（30%!!）** が最初から最後まで完全にアイドルになります。
2. **同一 SM 内でのワープ間レイテンシ隠蔽不能**: SM あたり 1 WG しか常駐していないと、`barrier()` を挟んで共有メモリ `sA`/`sB` へグローバルメモリからロードしている間、その SM の Tensor Core は完全に停止します。同一 SM に **2 WG（全体で `>= 64〜72` WG）** が同時常駐していれば、一方の WG がメモリ待ちで `barrier()` に到達している裏で、もう一方の WG が Tensor Core `coopMatMulAdd` を発行し続けられます。

実際、`hc_down_inject [260×8192]`（`rows = 256`、重み `2.16 MiB`＋入力 `8.0 MiB` = 計 `10.16 MiB` が 32 MB L2 キャッシュに完全収容）で `64×32`（`4 × 9 = 36` WG = 1 WG/SM）と `32×32`（`8 × 9 = 72` WG = 2 WG/SM）を同一セッション A/B 計測すると、以下の通り **2 WG/SM の `32×32` が `2.18 ms`/チャンク高速** でした。

- `64×32`（`36` WG, 1 WG/SM + 端数 4 列タイル偏り）: GPU 0 `10.54 ms` + GPU 1 `8.87 ms` = **`19.41 ms`**
- `32×32`（`72` WG, 2 WG/SM 飽和）: GPU 0 `9.35 ms` + GPU 1 `7.88 ms` = **`17.23 ms`（`-2.18 ms`）**

### 3.2 `64×32` カーネル（`linear_q8_0_coopmat32_m64`）が真価を発揮する形状

逆に、従来 `tileCount64 >= 32` で `64×64` が選ばれていた **「ちょうど `32` WG の中規模形状」** では、`64×32`（`linear_q8_0_coopmat32_m64`）へ切り替えることで **重み読込回数を一切増やさず（または `32×32` 比で半減させたまま）WG 数を `32 → 64` WG（2 ウェーブ飽和）へ倍増** できます。

$$\text{tileCount}_{64\times64} = \left\lceil \frac{M}{64} \right\rceil \left\lceil \frac{N}{64} \right\rceil, \quad \text{tileCount}_{64\times32} = \left\lceil \frac{M}{64} \right\rceil \left\lceil \frac{N}{32} \right\rceil$$

| 代表テンソル形状 | 従来の選択（閾値 32） | 新 3 段階選択（2 ウェーブ閾値 64） | 重み読込回数 | 実機 GPU 時間変化（`vec4` 込み） |
| --- | --- | --- | --- | --- |
| `pp64` `o_proj [2048×4096]`（40 回） | `64×64`（**`32` WG**: 4〜14 SM 遊休） | **`64×32`（`64` WG: 全 SM 飽和）** | **1 回（不変!!）** | `8.29 ms → 5.76 ms`（**-30.5%!!**） |
| `pp256` `shared_expert [512×2048]`（80 回） | `64×64`（**`32` WG**: 4〜14 SM 遊休） | **`64×32`（`64` WG: 全 SM 飽和）** | 4 回（`32×32` 8 回の半分） | `7.78 ms → 5.02 ms`（**-35.5%!!**） |
| `pp256` `hc_down_inject [260×8192]`（80 回） | `32×32`（`72` WG） | **`32×32`（`72` WG: 2 WG/SM 維持）** | L2 キャッシュ内再利用 | `17.23 ms → 15.45 ms`（**-10.3%**） |
| `pp256` 大規模射影 `[8192×2048]` 等 | `64×64`（`128〜772` WG） | **`64×64`（`128〜772` WG 維持）** | 4 回（最小） | `-9.6%〜-15.8%` 短縮 |

### 3.3 入力 `X` の 128-bit `vec4`（`LDG.E.128`）ロード化

従来の `linear_q8_0_coopmat.comp` および `linear_q8_0_coopmat32.comp` は、入力 `xData` を `float xData[]`（32-bit スカラー）として宣言し、128 スレッドが各 K ブロック（32 要素）ごとに **16 回（または 8 回）のスカラー `LDG.E.32` と `STS.16`** を発行していました。

これを `vec4 xData4[]`（8 スレッド/行 × 16 行並列）へ再構成したことで、1 K ブロックあたりのグローバルメモリ命令数と境界分岐数が **1/4（`16 → 4` 回、`8 → 2` 回の `LDG.E.128`）** に激減し、さらに連続 4 要素の `sA[sABase + 0..3]` 書き込みが 64-bit `STS.64` へベクトル化されて共有メモリの 16-bit バンク直列化も解消されました（万一 `input.byteOffset` が 16 バイト境界でない `TensorView` が渡された場合は `VulkanBackend.linear` が自動的に `.baselineQ80` へ安全フォールバックします）。

---

## 4. 128-bit `gather_scatter_rows_vec4` と Shared Expert インプレース融合

`Qwen4SparseMoE` の Shared Expert 経路では、従来チャンクごと・層ごとに `[seqLen, hiddenSize]`（`seq=256` で `2 MiB` × 40 層）の一時テンソル `sOut` を確保し、`sharedDownProj -> sOut -> sigmoidScaleRows -> accumView` と別バッファへ書き出していました。

1. `sharedDownProj` の出力先を直接 `accumView` に統合し、`sigmoidScaleRows(src: accumView, rowLogits: sGateRaw, dst: accumView)` でインプレース乗算する構造へ簡素化しました（チャンクあたり **40 回のバッファ確保・解放と `2 MiB` 読書きを削減**）。
2. `scaleRows` / `sigmoidScaleRows` 専用の 128-bit ベクトル化シェーダー `gather_scatter_rows_vec4.comp` を新設し、Workgroup 数とグローバルロード／ストア命令数を **1/4** に削減しました（`pp64` で `6.88 ms → ~1.7 ms` [-75%]）。

---

## 5. Phase 16（PR #143〜#146）全体の成果サマリー

| 領域 | Phase 15 完了時（PR #142） | **Phase 16 完了時（PR #146）** | 改善幅 / `llama.cpp` Vulkan 比 |
| --- | ---: | ---: | --- |
| **実用 `serve` MTP `d=2` Text Turn 1 / Turn 2 TTFT** | `672 ms` / `204 ms` | **`204 ms` / `94 ms`** | **3.29× / 2.17× 高速**（遅延 GPU チェックポイント） |
| **実用 `serve` MTP `d=2` `768px` Vision Turn 2 TTFT** | `390 ms` | **`78 ms`** *(通常: `63 ms`)* | **5.00× 高速**（PCIe 同期転送完全ゼロ化） |
| **実用 `serve` Adaptive MTP `<think>` / Swift コード** | `58.6–68.1` / `98.8 tok/s` | **`75.2–84.0` / `113.1 tok/s`** | **思考パート減速解消 ＋ コード生成 `113 tok/s`** |
| **2× RTX 5060 Ti Prefill `pp64`** | `623.2 tok/s` (`102.7 ms`) | **`672.1 tok/s` (`95.2 ms`)** | **+7.8%（対 `llama.cpp` `86.3%`・100 ms 切り）** |
| **2× RTX 5060 Ti Prefill `pp256`** | `1,262.2 tok/s` (`202.8 ms`) | **`1,436.5 tok/s` (`178.2 ms`)** | **+13.8% 短縮** |
| **2× RTX 5060 Ti Prefill `pp2048`** | `1,980.7 tok/s` (`1,034.0 ms`) | **`2,261.6 tok/s` (`905.5 ms`)** | **+14.2%（対 `llama.cpp` `2,313.5` 比 `97.8%` 肉薄!!）** |
| **2× RTX 5060 Ti Prefill `pp4096`** | `2,018.7 tok/s` (`2,029.0 ms`) | **`2,280.6 tok/s` (`1,796.1 ms`)** | **+13.0%（対 `llama.cpp` `2,070.5` 比 `110.1%` 逆転!!）** |
| **1× RTX 5060 Ti 16 GB Prefill `pp2048`** | `976.3 tok/s` (`2,097.8 ms`) | **`1,028.6 tok/s` (`1,991.0 ms`)** | **単機 1,000 tok/s 突破・対 `llama.cpp` `3.01×`!!** |
| **12 GB 相当（`--vram-budget 11500`）`pp256` / `pp2048`** | `558.4` / `668.4 tok/s` | **`611.3` / `690.8 tok/s`** | **+9.5% / 2K 3 秒切り（`2.96 s`）** |
