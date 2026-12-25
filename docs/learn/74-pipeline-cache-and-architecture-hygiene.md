# 74. パイプラインキャッシュ永続化・アーキテクチャ衛生管理（Phase 13-5 & 13-6）

## 1. 背景と目的

Phase 13 の前半（13-1〜13-4）では推論コア・KV キャッシュ・サンプリング・Vision Encoder を GPU 完結化しました。
後半の **Phase 13-5（PR #129）** および **Phase 13-6（PR #130〜#132）** では、長期運用・将来のバックエンド拡張（`MetalBackend` 等）・教材としての見通しの良さを支えるための「基盤衛生管理（Architecture Hygiene）」を実施しました。

---

## 2. Vulkan パイプラインキャッシュ永続化と `VkShaderModule` 即時破棄（Phase 13-5 / PR #129）

### 2.1 GPU・ドライバ識別子ごとの `VkPipelineCache` 永続化

Vulkan Compute Pipeline は初回起動時に SPIR-V を GPU 固有 ISA へ JIT コンパイルするため、140 本以上のシェーダーを持つエンジンではウォームアップ遅延が積み上がります。
`VulkanDevice` では `VkPhysicalDeviceProperties` から以下のキーを生成し、`~/.amatsubame/pipeline-cache/` 配下へ `VkPipelineCache` バイナリを保存・復元します。

```text
v1-<vendorID>-<deviceID>-<driverVersion>-<pipelineCacheUUID>.bin
```

- **破損耐性**: キャッシュの読み込みや `vkCreatePipelineCache` が失敗した場合は例外にせず空キャッシュへ安全にフォールバックします。
- **原子的保存**: Windows Swift 6.4 では `FileManager.replaceItemAt` が未実装のため、`Data.write(to:options:.atomic)` で複数プロセス・クラッシュ耐性を確保しつつ終了時（`deinit`）に書き戻します。

### 2.2 `VkShaderModule` の即時破棄

Vulkan 仕様上、`vkCreateComputePipelines` が完了した後の `VkShaderModule` はパイプライン実行に不要です。
生成直後に `defer { vkDestroyShaderModule(...) }` で即座に解放することで、ランタイム常駐ホストメモリ（SPIR-V 複製分）を削減しています。

### 2.3 分割 GGUF 単一指定の自動シャード解決と `bench` 診断表示

- `GGUFWeightStore.resolveSplitShardURLs(for:)` により、`model-00001-of-00004.gguf` を 1 ファイル指定するだけで全シャードを自動解決し、欠損シャードがある場合は明確なエラーを返します。
- `amatsubame bench` の `device` 行に `subgroup` / `coopmat16: on/off [MxNxK]` / `dp4a` を併記し、マルチベンダー GPU（NVIDIA / Intel Arc / AMD）でどの高速化経路が有効かを即座に診断できるようにしました。

---

## 3. モノリス分割と GLSL `#include` 共通化（Phase 13-6a & 13-6b / PR #130–#131）

### 3.1 6 つの巨大ファイルを 22 モジュールへ責務分割（PR #130）

| 分割前 | 分割後（責務単位） |
| --- | --- |
| `WebUI.swift`（6,306 行） | `WebUI.swift`（組立 24 行）+ `Styles` / `Markup` / `ScriptCore` / `ScriptChat` / `ScriptStudio`（単一バイナリ配布を維持し HTML 出力はバイト完全一致） |
| `VulkanBackend.swift`（3,705 行） | `VulkanBackend.swift` + `+Linear` / `+Attention` / `+Qwen4Ops` |
| `VulkanDevice.swift`（2,702 行） | `VulkanDevice.swift` + `+Initialization` / `+Memory` / `+CommandExecution` |
| `HTTPProtocol.swift`（2,244 行） | `HTTPProtocol.swift` + `HTTPRoutes+OpenAI.swift` + `HTTPRoutes+Studio.swift` |
| `Qwen4Model.swift`（2,213 行） | `Qwen4Model.swift` + `+Cache` / `+Forward` |
| `Qwen4SparseMoE.swift`（1,949 行） | `Qwen4SparseMoE.swift` + `+Execution` |

### 3.2 GLSL 共通ヘッダ（`Shaders/glsl/common/*.glsl`）とマニフェスト検知（PR #131）

14 本のシェーダーに重複していた低レベル復号・ビット変換ヘルパを 3 本の共通ヘッダへ抽出し、約 300 行の重複を削減しました。

- `Shaders/glsl/common/kv_cache_unpack.glsl`: FP32 / FP16 / Q8_0 KV ロード関数
- `Shaders/glsl/common/radix_float.glsl`: IEEE-754 順序保存ビット変換（`floatToOrderedUint` / `nonNegFloatBits`）
- `Shaders/glsl/common/kquant_unpack.glsl`: K-Quant バイト・スケール復号ヘルパ（`readU8` / `getScaleMinK4` 等）

`Shaders/compile.sh` の `generate_manifest()` は `Shaders/glsl/common/*.glsl` も SHA-256 ハッシュ対象に含めているため、共通ヘッダの変更漏れも CI の `--check` で自動検出されます。

---

## 4. Swift 6 `~Copyable` 所有型・2 層 `ComputeBackend`・`LockedBox`（Phase 13-6c / PR #132）

### 4.1 `OwnedBuffer` / `OwnedTensor`（`~Copyable`）と `ScratchScope`

デバイスバッファ（`DeviceBuffer`）は不透明な ID ハンドルであるため、手動 `defer { backend.release(...) }` を並べると早期リターンや例外経路で VRAM リーク・二重解放の温床になります。

- **`OwnedBuffer: ~Copyable` / `OwnedTensor: ~Copyable`**:
  - コピー不可の単独所有権をコンパイラレベルで強制し、スコープ脱出時（正常 return / throw 双方）に `deinit` が自動で `backend.release` を呼びます。
  - 所有権を外部へ渡す場合は `consuming func take()` を明示的に呼び出し、元ハンドルの解放を抑止します。
- **`withScratchScope { scratch in ... }`**:
  - 1 回のフォワードパス（例: `Qwen4VisionEncoder.encodePreprocessed`）で確保される多数の中間テンソルをまとめて追跡し、スコープ脱出時に LIFO 順で確定解放します。

### 4.2 `ComputeBackend` の 2 層プロトコル分離

2,120 行あった `ComputeBackend.swift` を以下の 3 ファイル・2 層構造へ分離しました。

```mermaid
flowchart TD
  Core["CoreComputeBackend (第 1 層: 最小 14 プリミティブ)"] --> Full["ComputeBackend (第 2 層: Qwen4 / Vision / Sampling 36 演算)"]
  Full --> Defaults["ComputeBackend+Defaults.swift (全 36 演算の参照フォールバック実装)"]
  Full --> Async["AsyncStageHandoffBackend (マルチ GPU 非同期転送)"]
  Full --> Sparse["DeviceSparseAttentionBackend (超長コンテキスト Sparse Attention)"]
```

- **第 1 層 `CoreComputeBackend`**: `allocate` / `release` / `upload` / `download` / `rmsNorm` / `linear` / `silu` / `sigmoid` / `siluMul` / `softmax` / `elementwiseAdd` / `elementwiseMul` / `embeddingLookup` / `applyPartialRoPE` の **14 プリミティブのみ**。
- **第 2 層 `ComputeBackend: CoreComputeBackend`**: Qwen4・Vision・Sampling の全 36 演算はすべて `ComputeBackend+Defaults.swift` に参照実装を持つため、将来の `MetalBackend` や第 2 モデルはまず 14 プリミティブだけを実装して `ComputeBackend` 適合を宣言すれば即座に End-to-End で動作し、プロファイル結果を見ながらホットスポット単位で GPU 最適化を足せます。

### 4.3 `LockedBox<Value>` による `@unchecked Sendable` の局所化

`AmatsubameCore` に `LockedBox<Value>` を導入し、`@unchecked Sendable` を単一の監査済み同期プリミティブへ閉じ込めました。
これにより、`APIDebugLogStore` / `AppSettingsStore` / `ResponsesStore` / `MonitorHistoryRecorder` の各サーバーステートストアが素の `Sendable` として Strict Concurrency に適合します（macOS 15+ 限定の `Synchronization.Mutex` ではなく `NSLock` をラップしているため、Linux / Windows / macOS の全 Swift 6.0+ 環境でデプロイメントターゲット制約なしに動作します）。
