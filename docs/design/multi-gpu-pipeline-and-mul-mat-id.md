# マルチ GPU 連続層分割（Pipeline Layer Split）＆ GPU 完結 `mul_mat_id` 実装設計書

本ドキュメントは、[docs/roadmap.md](../roadmap.md) の「マルチ GPU 推論の高速化（Step 1〜Step 3）」を、どの開発者・AI エージェントでも手戻りなく実装・検証できるよう、現行コードベースの型・バッファ・シェーダー構造に即して具体化した詳細設計書です。

---

## 0. 背景と到達目標

Windows 実機（RTX 5060 Ti 16 GB × 2 / 計 32 GB VRAM / GDDR7 448 GB/s）で `Qwen4-35B-A3B-UD-Q4_K_M` を計測した際、PR #46 の MoE 単独分散配置では CPU フォールバック 44,561 回をゼロにできたにもかかわらず Decode が `31.98 -> 31.42 tok/s` と横ばいになりました。

### 根本原因（現行コードのボトルネック）
1. **毎層 CPU Top-K 読戻し（1 GPU でも 41 同期/tok）**:
   - `Sources/AmatsubameModel/Qwen4SparseMoE.swift`（L384-L401）が全 40 層で毎トークン `backend.moeRouterTopK(...)` を呼び出し、Top-8 Expert ID を CPU へダウンロードして `vkQueueSubmit` + `vkWaitForFences` で完全停止している。
2. **副 GPU への MoE 単独往復（2 GPU で 78 同期/tok）**:
   - `Sources/AmatsubameModel/Qwen4Model.swift`（L88-L96）の `forwardMoE` が副 GPU 担当 19 層ごとに `primary.downloadFloat32` → `secondary.uploadFloat32` → `secondary.moeRouterTopK` → `secondary.downloadFloat32` → `primary.uploadFloat32` を実行するため、Windows WDDM での同期バブル（~150–250 µs/回）だけで **約 9〜10 ms/tok** を浪費している。

### 目標アーキテクチャ（78 同期/tok → 2 同期/tok）

```mermaid
flowchart LR
  Input["Input Token IDs"] --> Stage0["GPU 0: Embed + PLE(L1) + Layers 0..k-1 (Attn/GDN/HC/MoE + KV/SSM)"]
  Stage0 -->|"1回のみ片道転送: 4-stream HC [4*seq, H] = Decode 32 KB"| Stage1["GPU 1: Layers k..39 (Attn/GDN/HC/MoE + KV/SSM) + finalMixer + lmHead"]
  Stage1 -->|"1回のみ読戻し: Logits"| Out["Sampler / Token Output"]
```

- **Step 2（連続層分割）** で GPU 間往復を **38 往復 → 1 片道（32 KB）** へ削減。
- **Step 3（GPU 完結 `mul_mat_id`）** で各 GPU 内の毎層 Top-K 読戻しを撤廃し、GPU 0 で 1 回 submit → 32 KB 転送 → GPU 1 で 1 回 submit の **計 2 同期/tok** を達成する。

---

## 1. Step 1: GPU 別プロファイリング強化 ＆ 1 ステップ数値一致検証（PR 1 本）

### 目的
Step 2・Step 3 の前後で「何が何 ms 減ったか」を定量比較できるようにし、あわせて PR #47 で確認された「1 枚 vs 2 枚の生成内容差」がバグか CPU/GPU 丸め差かを確定させる。

### 変更対象ファイル
- `Sources/AmatsubameBackend/ComputeBackend.swift`
- `Sources/AmatsubameVulkan/VulkanDevice.swift` / `VulkanBackend.swift`
- `Sources/AmatsubameModel/Qwen4Model.swift`
- `Sources/amatsubame/AmatsubameCLI.swift`

### 実装仕様
1. **`ComputeBackend` に軽量同期カウンタ取得を追加（既定実装あり）**:
   ```swift
   public struct BackendProfileCounters: Sendable, Equatable {
     public let queueSubmits: UInt64
     public let fenceWaits: UInt64
     public let fenceWaitMs: Double
     public let hostUploadBytes: UInt64
     public let hostDownloadBytes: UInt64
   }
   // ComputeBackend プロトコル（既定実装はゼロを返す）
   func readProfileCounters() -> BackendProfileCounters
   ```
   - `VulkanDevice` の `flushPendingCommands` / `waitForSlot` / `upload` / `download` でカウンタをインクリメント（`AMATSUBAME_PROFILE=1` 時のみ `systemUptime` を計測して通常時のオーバーヘッドをゼロに保つ）。
2. **`Qwen4Model.forwardDetailed` の `AMATSUBAME_PROFILE=1` 出力を拡張**:
   - 現行ログ（`ple / hc / gdn / attn / moe / lm`）に加え、各デバイスの `submits`, `waits`, `waitMs`, `xferMs`, `uploadKB`, `downloadKB` の forward 前後差分を標準エラー出力へ出す。
3. **1 ステップ数値一致検証（CLI またはテスト）**:
   - `amatsubame bench` で `--gpus <uuid0>` と `--gpus <uuid0,uuid1>` を指定し、`AMATSUBAME_PROFILE=1` で Prefill / Decode ごとの内訳を取得。
   - CPU フォールバック 0 条件（または 1 ステップ目の logits `maxAbsError` 比較）で 1 GPU vs 2 GPU の数値一致を確認し、160 トークン生成差の原因を確定する。

### 完了条件（Step 1）
- `AMATSUBAME_PROFILE=1` 無効時に既存テスト・速度へ影響なし。
- Windows 2× RTX 5060 Ti で `submits / waits / waitMs / xferMs` が Prefill / Decode 別に出力される。

---

## 2. Step 2: 連続 Transformer 層分割（Pipeline Layer Split）＋ 全層常駐バイパス（PR 1 本）

### 目的
Attention / GatedDeltaNet / Hyper-Connection / MoE / KV・SSM 状態を連続する層グループ単位で各 GPU に丸ごと配置し、GPU 間転送を境界の **1 回（片道 32 KB）** へ削減する。また、合計 VRAM に全層が収まる構成では `OffloadManager` を完全にバイパスする。

### 変更対象ファイル
- `Sources/AmatsubameServer/GPUPlacement.swift`
- `Sources/AmatsubameModel/Qwen4Cache.swift`
- `Sources/AmatsubameModel/Qwen4Model.swift`
- `Sources/amatsubame/AmatsubameCLI.swift`
- `Tests/AmatsubameModelTests/Qwen4EndToEndTests.swift`
- `Tests/AmatsubameVulkanTests/VulkanQwen4ParityTests.swift`
- `Tests/AmatsubameServerTests/GPUPlacementTests.swift`

### 2.1 `GPUPlacement` の拡張仕様

現行の `secondaryLayers`（MoE 単独オフロード）を置き換え（または上位モードとして）、**連続層ステージ分割**を計算する。

```swift
public struct GPULayerStage: Sendable, Equatable {
  public let gpu: GPUHardwareMetrics
  public let layers: Range<Int>
  public let usesOffload: Bool
}
```

#### 分割アルゴリズム（重要ルール）
1. **候補 GPU の選出と並び順**:
   - `selected` でフィルタし、`free(gpu) = vramTotalBytes - vramUsedBytes` 降順でソート（現行踏襲）。
2. **1 層あたり総重みサイズの見積もり**:
   - `perLayerTotalBytes` = MoE エキスパート（~480 MB/層 @ Q4_K_M）+ Shared Expert + Attention/GDN + HC（~55 MB/層）≈ 約 535 MB/層。
   - **Stage 0（GPU 0）の予約量**: `embed_tokens`（GGUF 量子化時はホスト常駐で 0）+ Layer 1 PLE（Engram は RAM 常駐・`conv1d/key/value` のみ数十 MB）+ 作業バッファ＋KV/SSM 状態用に **約 2.5〜3.0 GiB** を予約。
   - **最終 Stage（GPU N-1）の予約量**: `finalMixer` + `lm_head`（~650 MB）+ MTP（任意）+ 作業バッファ＋KV/SSM 状態用に **約 3.0 GiB** を予約。
3. **単一 GPU 収容判定**:
   - `candidates.count == 1` または 1 台目の空き VRAM に全層が収まる場合は、従来どおり 1 台のみ使用（単 GPU 環境への影響ゼロ）。
4. **マルチ GPU 連続分割（合計 VRAM に全層が収まる場合 — 2× 16 GB 等）**:
   - 各 GPU の空き VRAM 予算比で連続レンジ `[0..<k0, k0..<k1, ..., k_{n-2}..<numHiddenLayers]` を割り当てる。
   - **重要制約 1**: Layer `0` と Layer `1`（PLE / Engram 層）は必ず Stage 0（GPU 0）に含める（`k0 >= 2`）。
   - **重要制約 2**: 全層が合計 VRAM に収まる場合、全ステージで `usesOffload = false` とし、`OffloadManager` を生成しない（`moeOffloadContext = nil`）。
5. **合計 VRAM を超える場合（例: 8 GB × 2 など）**:
   - 後ろの GPU に常駐できる最大連続層数を割り当て、残りの先頭側ステージのみ `usesOffload = true`（`OffloadManager` 併用）とする。

### 2.2 `Qwen4Model` のステージ実行設計

#### 構造体変更
```swift
public struct Qwen4DecoderLayer: Sendable {
  public let backend: any ComputeBackend   // この層全体（PLE/HC/Attn/MoE）を担当するバックエンド
  public let layerIndex: Int
  // ... 既存プロパティ維持（secondary は廃止し、単一 backend で層内完結）
}

public struct Qwen4Model: Sendable {
  public let config: Qwen4Config
  public let backend: any ComputeBackend        // Stage 0（embed_tokens / 先頭層）
  public let outputBackend: any ComputeBackend  // 最終ステージ（finalMixer / lmHead / mtp）
  public let layers: [Qwen4DecoderLayer]
  // ...
}
```
- **イニシャライザ（後方互換維持）**:
  ```swift
  public init(
    config: Qwen4Config,
    from store: any WeightStore,
    backend: any ComputeBackend,
    layerBackends: [Int: any ComputeBackend] = [:],
    moeOffloadContext: MoEOffloadContext? = nil
  ) throws
  ```
  - 各層 `i` の担当バックエンドは `let layerBackend = layerBackends[i] ?? backend`。
  - `layerBackend` が `backend` と同一（参照等価 / `ObjectIdentifier` 一致）かつオフロード有効時のみ `moeOffloadContext` を渡す。
  - `finalMixer`・`lmHead`・`mtp` は **`outputBackend = layerBackends[config.numHiddenLayers - 1] ?? backend`** へ配置する。
  - 既存の `secondaryMoEBackends:` パラメータを残す必要があれば非推奨ラッパーにするか、テストと `AmatsubameCLI.swift` を同時に `layerBackends:` へ移行する（後者がシンプルで推奨）。

#### `forwardDetailed` 内のステージ境界ハンドオフ
```swift
var activeBackend: any ComputeBackend = backend
var hiddenStates = try HyperConnection.expandStreams(
  embeddings: embeds, hcCount: config.hcCount, backend: activeBackend
)
defer { activeBackend.release(hiddenStates.buffer) }

for layer in layers {
  if !Self.isSameBackend(activeBackend, layer.backend) {
    let sXfer = profile ? ProcessInfo.processInfo.systemUptime : 0.0
    let transferred = try Self.transferTensor(
      hiddenStates, from: activeBackend, to: layer.backend
    )
    activeBackend.release(hiddenStates.buffer)
    hiddenStates = transferred
    activeBackend = layer.backend
    if profile { tXfer += (ProcessInfo.processInfo.systemUptime - sXfer) * 1000.0 }
  }
  // この層内の PLE / attnHC / attention / mlpHC / mlp はすべて activeBackend 上で完結！
}

// ループ終了後、activeBackend == outputBackend のため転送不要で finalMixer -> lmHead を実行！
```
- **最重要注意点（`defer` の解放先）**:
  - `hiddenStates` はループ途中で別バックエンドのバッファに差し替わるため、`defer` はクロージャ実行時点の `activeBackend` で `hiddenStates.buffer` を解放すること（`var activeBackend` をキャプチャすれば OK。初期 `backend` を直接呼ぶと解放先デバイスが食い違ってクラッシュする！）。
- **`isSameBackend` 判定**:
  - `ComputeBackend` 実装はすべて `class`（`CPUBackend`, `VulkanBackend`）なので、`ObjectIdentifier(lhs as AnyObject) == ObjectIdentifier(rhs as AnyObject)` で O(1) 判定できる（`ComputeBackend` に `AnyObject` 制約がない場合は `lhs as AnyObject` の存在チェックまたはプロトコルに `var backendIdentity: ObjectIdentifier` を追加するのが安全）。
- **境界転送サイズ（Decode `seqLen == 1`）**:
  - `hiddenStates` の形状は `[seqLen, hcCount * hiddenSize]` = `[1, 4 * 2048]` = **8,192 floats = 32 KB**。
  - 40 層で **1 回・片道 32 KB のみ** の転送となる。

### 2.3 `Qwen4Cache` のマルチバックエンド対応（最重要・バグ防止ポイント）

現行の `Sources/AmatsubameModel/Qwen4Cache.swift`（L470-L471）では `DeltaNetDeviceStateBox` と `AttentionDeviceKVBox` が **単一の `backend` しか持てない** ため、そのまま層分割すると Stage 1（GPU 1）の層が GPU 0 のバッファを使ってしまい即クラッシュする。

#### 修正設計
- `Qwen4Cache` のプロパティを「層インデックス → その層の担当バックエンドに紐づく Box」へ変更する：
  ```swift
  public struct Qwen4Cache: Sendable {
    public var kvCaches: [Int: LayerKVCache]
    public var deltaNetStates: [Int: GatedDeltaNetState]
    public var pleStates: [Int: PLEState]
    // 各層が属するバックエンド（ObjectIdentifier）ごとに 1 個の Box を生成し、
    // 層インデックスから参照する（ユニーク Box 配列も保持して clear/rollback/activeBytes で二重処理を防ぐ）。
    public let deltaNetDeviceStatesByLayer: [Int: DeltaNetDeviceStateBox]
    public let attentionDeviceKVByLayer: [Int: AttentionDeviceKVBox]
    private let uniqueDeltaNetBoxes: [DeltaNetDeviceStateBox]
    private let uniqueAttentionKVBoxes: [AttentionDeviceKVBox]
    // 互換ヘルパ（単 GPU テスト等向け）
    public func deltaNetDeviceStateBox(for layerIndex: Int) -> DeltaNetDeviceStateBox?
    public func attentionDeviceKVBox(for layerIndex: Int) -> AttentionDeviceKVBox?
  }
  ```
- **`makeCache()`（`Qwen4Model.swift`）**:
  - `for layer in layers` を回し、`layer.backend.capabilities.vramBytes > 0` のバックエンドごとに `DeltaNetDeviceStateBox(backend: layer.backend)` / `AttentionDeviceKVBox(backend: layer.backend)` を 1 つずつ生成して `byLayer[layer.layerIndex]` へ登録する。
- **`Qwen4Cache` の各メソッド更新**:
  - `syncDeviceStatesToHost()`: `deltaNetDeviceStatesByLayer[key]?.syncLayerToHost(...)`
  - `totalKVCacheBytes`: `uniqueAttentionKVBoxes.reduce(0) { $0 + $1.activeBytes }`
  - `rollback(...)`:
    - `for box in uniqueAttentionKVBoxes { box.truncateAll(to: newProcessedTokens) }`
    - `uniqueDeltaNetBoxes` 全件で `restoreAllFromSnapshot(slotIndex:)` が成功した場合のみ GPU 復元完了とし、1 つでも失敗したら全件 `clear()` + ホスト復元へフォールバック。
  - `reset()`: 全 `uniqueAttentionKVBoxes` / `uniqueDeltaNetBoxes` に `clear()`。

### 2.4 1 GPU 環境および CI で検証するテスト設計（Step 2）
1. **Tier 1（CPU デュアルバックエンド・毎 PR 必須）**:
   - `Tests/AmatsubameModelTests/Qwen4EndToEndTests.swift` に `CPUBackend()` を 2 インスタンス生成し、`layerBackends: [0: cpu0, 1: cpu0, 2: cpu1, 3: cpu1]` で Tiny Qwen4 の Prefill + 逐次 Decode + Speculative Decode（`rollback` 含む）を実行し、単一 `CPUBackend` 出力と `maxAbsError < 1e-5` を検証する。
2. **Tier 3（Vulkan デュアルインスタンス・Lavapipe CI & 1 GPU 実機両対応）**:
   - `Tests/AmatsubameVulkanTests/VulkanQwen4ParityTests.swift` で `let gpu0 = try VulkanBackend()`, `let gpu1 = try VulkanBackend()`（2 つの独立した論理デバイス）を使い、`layerBackends: [2: gpu1, 3: gpu1]` で Tiny Qwen4 の Prefill + Decode が Golden と `< 1e-4` で一致することを常時検証する。
   - `AMATSUBAME_TEST_GPU_UUIDS` 指定時は 2 台の物理 GPU UUID で同じテストを実行する。
3. **Tier 4（Windows 2× RTX 5060 Ti 実機）**:
   - `AMATSUBAME_PROFILE=1 amatsubame bench <model> --gpus all --prompt-tokens 64 --decode-tokens 64` で同期回数・転送時間・Decode tok/s を計測。

---

## 3. Step 3: GPU 完結 `mul_mat_id`（ルーター Top-K GPU 間接参照 MoE カーネル）（PR 1〜2 本）

### 目的
全エキスパートが VRAM に常駐している層（`offloadedSource == nil`、2× 16 GB 構成では全 40 層すべて！）において、**Decode（`seqLen == 1`）時の毎層 `moeRouterTopK` CPU ダウンロードを完全に廃止**する。
これにより各 GPU が担当する 20 層を **1 回のコマンドバッファ提出で一気通貫実行** でき、Windows WDDM 同期待ちを **41〜78 回/tok → 2 回/tok** へ削減する。

### 既存の資産（すでに実装済み！）
- **`Shaders/glsl/moe_topk.comp` はすでに完成している**:
  - `binding 1` の `OutPackedBuf { uint outPacked[]; }` へ `[idx_0..k-1, floatBitsToUint(weight_0..k-1)]`（`topK = 8` なら計 16 `uint` = 64 バイト）を GPU 上に書き出している。
  - 現状は `VulkanBackend.moeRouterTopK` がこの 64 バイトをわざわざ CPU にダウンロードしているだけ！

### 3.1 新規 `ComputeBackend` API（既定実装は `false` / 非対応）

```swift
// GPU 上の Top-K パック結果バッファを CPU へ戻さず完結実行できるか判定する。
// 既定実装は false（CPUBackend 等は従来のホスト経由経路を使う）。
var supportsGPUIndirectMoE: Bool { get }

// 1. 既存の moe_topk.comp をディスパッチし、GPU バッファ outPacked [seqLen * 2 * topK * UInt32] へ書くだけ（ダウンロードしない）。
func moeRouterTopKDevice(
  logits: TensorView,
  topK: Int,
  normalizeWeights: Bool,
  outPacked: DeviceBuffer
) throws

// 2. GPU 間接参照 量子化 GEMV（Decode seqLen == 1, topK エキスパート一括実行）:
//    slot = gl_WorkGroupID.z (0..<topK)
//    expertId = topkPacked[slot]
//    weightOffset = baseByteOffset + expertId * expertByteStride
//    input: [1, inFeatures]（broadcast）または [topK, inFeatures]（perSlotInput = true）
//    output: [topK, outFeatures]
func linearIndirectExperts(
  input: TensorView,
  perSlotInput: Bool,
  expertWeightBuffer: DeviceBuffer,
  baseByteOffset: Int,
  expertByteStride: Int,
  outFeatures: Int,
  inFeatures: Int,
  quantFormat: QuantFormat,
  weightDType: DType,
  topkPacked: DeviceBuffer,
  topK: Int,
  output: TensorView
) throws

// 3. GPU 間接参照 重み付き合算（Wave 4）:
//    accum[d] += sum_{k=0..<topK} expertOutputs[k * hiddenSize + d] * uintBitsToFloat(topkPacked[topK + k])
func moeReduceWeightedDevice(
  accum: TensorView,
  expertOutputs: TensorView,   // [topK, hiddenSize] 連続バッファ 1 本！
  topkPacked: DeviceBuffer,
  topK: Int
) throws
```

### 3.2 新規 GLSL Compute Shader 仕様

`Shaders/glsl/` に以下を追加し、`Shaders/compile.sh` で SPIR-V コンパイル・`spirv-val` 検証する。

#### A. `Shaders/glsl/moe_reduce_weighted_id.comp`（超軽量・最優先）
- `local_size_x = 256, local_size_y = 1, local_size_z = 1`
- Descriptors:
  - `binding 0`: `buffer AccumBuf { float accumData[]; }`（read-write）
  - `binding 1`: `readonly buffer ExpertOutsBuf { float expertOuts[]; }`（`[topK, hiddenSize]` 連続領域）
  - `binding 2`: `readonly buffer TopKPackedBuf { uint topkPacked[]; }`（`moe_topk.comp` の出力そのまま）
- PushConstants:
  ```glsl
  layout(push_constant) uniform PushConstants {
    uint topK;
    uint hiddenSize;
    uint accumOffset;
    uint topkOffset;   // 通常 0
  } pc;
  ```
- 処理:
  ```glsl
  uint d = gl_GlobalInvocationID.x;
  if (d >= pc.hiddenSize) return;
  float sum = accumData[pc.accumOffset + d];
  for (uint k = 0u; k < pc.topK; ++k) {
    float w = uintBitsToFloat(topkPacked[pc.topkOffset + pc.topK + k]);
    sum += expertOuts[k * pc.hiddenSize + d] * w;
  }
  accumData[pc.accumOffset + d] = sum;
  ```

#### B. GPU 間接参照 GEMV シェーダー群（`linear_<fmt>_id.comp`）
`Qwen4-35B-A3B-UD-Q4_K_M` の MoE 層で実際に使用される量子化形式を優先実装する：
1. **必須（実モデル `UD-Q4_K_M` の MoE 重み形式）**: `linear_q4_k_id.comp`, `linear_iq4_xs_id.comp`, `linear_q6_k_id.comp`, `linear_q5_k_id.comp`, `linear_q8_0_id.comp`, `linear_iq4_nl_id.comp`
2. **Tier 2/3 Tiny 検証用**: `linear_f32_id.comp`（Tiny Qwen4 の FP32 参照モデルで CPU vs GPU 完結パスの数値一致を毎 PR の Lavapipe CI で保証するために必須！）
3. **発展最適化（任意・第 2 弾）**: `linear_q8_0_dp4a_id.comp` / `gate_up + siluMul` 融合カーネル

#### 共通バインディング＆PushConstant 設計（既存 `linear_<fmt>.comp` からの差分を最小化）
- `local_size_x = 32, local_size_y = 4, local_size_z = 1`（既存の 4 出力列 × 32 スレッド Subgroup リダクションをそのまま流用！）
- Dispatch 次元: `groupCountX = ceil(outFeatures / 4)`, `groupCountY = 1`, **`groupCountZ = topK`（例: 8）**
- Descriptors:
  - `binding 0`: `readonly buffer InputBuf { float xData[]; }`
  - `binding 1`: `readonly buffer WeightBuf { uint wU32[]; }`（全 256 エキスパート連続格納バッファ）
  - `binding 2`: `writeonly buffer OutputBuf { float yData[]; }`（`[topK, outFeatures]`）
  - `binding 3`: `readonly buffer TopKPackedBuf { uint topkPacked[]; }`
- PushConstants:
  ```glsl
  layout(push_constant) uniform PushConstants {
    uint topK;
    uint outFeatures;
    uint inFeatures;
    uint xBaseOffset;      // float 要素オフセット
    uint xSlotStride;      // 0 (gate_up: 全スロット同一入力) または inFeatures (down: スロット別入力)
    uint wBaseByteOffset;  // ベースバイトオフセット
    uint wExpertByteStride;// 1 エキスパートあたりのバイトストライド
    uint yBaseOffset;      // float 要素オフセット
  } pc;
  ```
- エキスパートオフセット計算（`main()` 冒頭に追加するだけ）:
  ```glsl
  uint slot = gl_WorkGroupID.z;
  if (slot >= pc.topK) return;
  uint expertId = topkPacked[slot];
  uint xOffset = pc.xBaseOffset + slot * pc.xSlotStride;
  uint wByteOffset = pc.wBaseByteOffset + expertId * pc.wExpertByteStride;
  uint yOffset = pc.yBaseOffset + slot * pc.outFeatures;
  ```
- **32-bit オフセットオーバーフロー安全ガード（Swift 側）**:
  - `Qwen4-35B-A3B-UD-Q4_K_M` では 1 層 256 エキスパートの `gate_up` 総バイト数は約 288 MB（`< 4 GiB = UInt32.max`）で十分収まるが、将来的な巨大 FP32 モデル対策として `UInt64(baseByteOffset) + UInt64(numExperts) * UInt64(expertByteStride) <= UInt64(UInt32.max)` を満たす場合のみ間接経路を有効化し、超過時は既存のホスト Top-K 経路へ安全にフォールバックする。

### 3.3 `Qwen4SparseMoE.forward` への統合条件

`Sources/AmatsubameModel/Qwen4SparseMoE.swift` の `seqLen == 1` 経路において、以下の条件を **すべて** 満たす場合に GPU 完結パスを実行する（1 つでも満たさない場合は既存の Wave 並列 / オフロード経路へそのまま進む）：

1. `offloadedSource == nil`（この層の全エキスパートが VRAM 常駐）
2. `backend.supportsGPUIndirectMoE == true`
3. `seqLen == 1`
4. `gate_up`（または `gate` / `up`）および `down` がすべて同一連続バッファ＋固定ストライド（`Qwen4SparseMoE.init` で既に単一 `DeviceBuffer` にロード済み）かつ `UInt32.max` 以内かつ対応量子化形式である

#### GPU 完結パス（1 層あたり計 5〜6 ディスパッチ、CPU 同期 **0 回**）
1. `routerLogits` + Shared Expert + `accumView = sOut * sGateSig`（既存のまま）
2. `backend.moeRouterTopKDevice(logits: routerLogits, topK: kCount, normalizeWeights: normTopKProb, outPacked: topkBuf)`
3. **Wave 1（`gate_up`）**:
   - 融合レイアウト時: `linearIndirectExperts(input: hiddenStates, perSlotInput: false, ..., output: gateUpBuf[topK, 2*I])`（1 ディスパッチで全 8 エキスパート並列！）
   - 分割レイアウト時: `gateBuf[topK, I]` と `upBuf[topK, I]` を各 1 ディスパッチ
4. **Wave 2（`siluMul`）**:
   - 融合時は `siluMulInterleaved`（または `[topK, 2*I]` → `[topK, I]` の 1 ディスパッチ）、分割時は既存の `siluMul(gate: gateBuf, up: upBuf, output: actBuf)` を 1 ディスパッチ
5. **Wave 3（`down`）**:
   - `linearIndirectExperts(input: actBuf, perSlotInput: true, ..., output: expertOutsBuf[topK, H])`（1 ディスパッチで全 8 エキスパート並列！）
6. **Wave 4（合算）**:
   - `moeReduceWeightedDevice(accum: accumView, expertOutputs: expertOutsBuf, topkPacked: topkBuf, topK: kCount)`（1 ディスパッチ）

#### `Qwen4SparseMoE` の保持フィールド追加
現行 `Qwen4SparseMoE` は `expertGateUpViews: [MatrixWeightView]`（256 要素配列）のみ保持しているため、`offloadContext == nil` 時に元になった連続バッファとストライドを `ResidentStackedExperts` 構造体として合わせて保持しておく：
```swift
private struct ResidentStackedExperts: Sendable {
  let gateUpBuffer: DeviceBuffer?   // 融合時
  let gateBuffer: DeviceBuffer?     // 分割時
  let upBuffer: DeviceBuffer?       // 分割時
  let downBuffer: DeviceBuffer
  let gateUpFormat: QuantFormat
  let gateUpDType: DType
  let gateUpSliceBytes: Int
  let downFormat: QuantFormat
  let downDType: DType
  let downSliceBytes: Int
}
```

### 3.4 検証計画（Step 3）
1. **SPIR-V 整合性**: `./Shaders/compile.sh --check`（CI 自動検証）
2. **単体数値一致（Tier 3 Lavapipe & RTX 実機）**:
   - `linear_f32_id` および全量子化形式（`q4_k`, `q5_k`, `q6_k`, `q8_0`, `iq4_nl`, `iq4_xs`）の GPU 完結 MoE 出力 vs 既存ホスト Top-K Wave 並列出力の `maxAbsError < 1e-4` を検証。
   - Tiny Qwen4 の GPU 完結パス（1 GPU および 2 インスタンス連続層分割）vs PyTorch Golden の Prefill / Decode 数値一致（`< 1e-4`）。
3. **プロファイル＆実機ベンチ（Tier 4 Windows 2× RTX 5060 Ti）**:
   - `AMATSUBAME_PROFILE=1` で 1 Decode トークンあたりの `fenceWaits` が **78 回 → 2 回** へ激減していることを確認。
   - 1 枚 vs 2 枚、`llama.cpp` との Prefill / Decode / 初回トークン時間・VRAM・消費電力を再計測し、[docs/roadmap.md](../roadmap.md) の表を更新する。

---

## 4. 実装順序とチェックリスト（他エージェント引き継ぎ用）

1. **PR-A（Step 1）**: `BackendProfileCounters` + `AMATSUBAME_PROFILE=1` 拡張 → Windows 実機で現状（78 同期/tok・待機 ms）を実測記録。
2. **PR-B（Step 2）**: `GPUPlacement` 連続層分割 + `Qwen4Cache` マルチバックエンド Box 化 + `Qwen4Model` ステージ境界転送 + Tier 1/3 デュアルインスタンス数値一致テスト → Windows 2 GPU で再計測（38 往復 → 1 片道化の効果確認）。
3. **PR-C（Step 3）**: `moeRouterTopKDevice` + `moe_reduce_weighted_id.comp` + `linear_<fmt>_id.comp` 群 + `Qwen4SparseMoE` GPU 完結パス + 全フォーマット数値一致テスト → Windows 2 GPU で最終計測（78 → 2 同期/tok の効果確認）。
4. **注意（`AGENTS.md` 準拠）**:
   - 各 PR ごとにブランチを切り、コミットメッセージ末尾に `Co-authored-by:` を付与する。
   - 1 GPU 構成（RTX 4070 12 GB + オフロード）のリグレッションがないことを毎 PR で確認する。
