# 75. Phase 14: 全体監査・実機検証で見つかった不具合修正とクロスプラットフォーム仕上げ

## 1. 背景と目的

Phase 13 完了後の全体コード・シェーダー監査および 2× RTX 5060 Ti Windows 実機（CLI / `bench` / `serve` / Studio ブラウザ）でのライブ検証により、特定条件で顕在化する推論コアの不具合・マルチ GPU 運用ギャップ・Windows 固有の表示欠損・UI バグが洗い出されました。
**Phase 14（PR #133〜#137）** ではこれらを 5 本の PR に分けて根本修正しました。

---

## 2. 推論コア正確性・境界・型安全性（Phase 14-1 / PR #133）

### 2.1 `Q8_0` KV キャッシュスナップショット切り出しバグと stale GPU KV 防止

`LayerKVSnapshot.sliced(to:)` が `storageDType == .int8`（`Q8_0`）でも FP32 相当の `4 B/elem` で切り出していたため、Radix / ディスク Prompt Cache 復元時に `restoreLayerRaw` のバイト長検査に失敗し、CPU KV フォールバック時に前セッションの GPU KV が残留・混入する恐れがありました。

- `Q8KVBlockLayout.headRowBytes(headDim:)`（Qwen4 `headDim = 256` で `272 B/head`）で正確に切り出すよう修正。
- `AttentionDeviceKVBox.clearLayer(layerIndex:)` を追加し、`restoreFromFullSnapshot` がホスト KV へフォールバックする際は該当層の GPU KV を確実にクリアするようにしました。

### 2.2 BF16 / FP16 Safetensors Norm 融合対応と `generateSpeculative` ペナルティ配線

- `WeightLoader.loadTensorAsFloat32` を導入し、小規模な `q_norm` / `k_norm`（256 要素 = 1 KB）をロード時に FP32 正規化することで、BF16/FP16 Safetensors チェックポイントでも `fusedAttnQKVSplitNormRoPE` がそのまま動作します。
- `Qwen4Model.generateSpeculative` の GPU MTP 高速経路・汎用ドラフタ経路双方に反復ペナルティを配線し、`model.generate` と完全一致させました。
- `Q8KVBlockLayout.quantizeHeadRows` の `NaN` / `±Inf` 事前クランプ、`repetitionPenalty` の `[0.01, 100.0]` 上下限検証、`LockedBox<Value: Sendable>` / `OwnedBuffer`・`OwnedTensor: Sendable` 制約強化、`ComputeBackend+Defaults.swift` の UTF-8 復元も実施しました。

---

## 3. モデルローダ・CLI・単 GPU Vision 予算統合（Phase 14-2 / PR #134）

- **`mmproj` 除外と欠損シャード即時エラー**: `GGUFWeightStore.discoverModelGGUFURLs` / `resolveSplitShardURLsStrict` / `inspectSplitShards` を導入し、ディレクトリ読み込み時に `mmproj*.gguf` が辞書順で先頭になって `general.architecture = "clip"` と誤認される問題と、欠損シャードの無言スキップを解消しました。
- **CLI 既定マルチ GPU & 単 GPU（12/16 GB）GPU Vision 有効化**:
  - `amatsubame run` / `bench` で単 GPU 明示制約がない場合は `serve` と同じく全独立 GPU を自動活用します。
  - `GPUPlacement.extraHeadBytes` および単 GPU ハイブリッド予算から `mmproj` 実サイズ + 256 MiB スクラッチを事前控除することで、12/16 GB 単 GPU 環境でも `CPUBackend` に落とさず GPU Vision Encoder を実行できるようにしました（極低 VRAM や確保失敗時のみ CPU へ安全フォールバック）。
- CLI `run` へ反復ペナルティ 3 引数を追加し、`--image` 経路のデコードループも `forwardLastTokenSampled` へ移行しました。

---

## 4. Vulkan パイプライン統合・`Q8_0` Split-K `vec4`・Wave32 制御（Phase 14-3 / PR #135）

- **`vkMergePipelineCaches` によるマルチ GPU キャッシュ統合**: 同一 GPU 2 枚（2× RTX 5060 Ti）では GPU 0（Embed/PLE/Vision）と GPU 1（LMHead/TopK/MTP）が異なるシェーダーをコンパイルします。`VulkanPipelineCache.saveToDisk()` でディスク上の既存キャッシュを一時 `VkPipelineCache` へ読み込み `vkMergePipelineCaches` で統合してから原子的書き出しを行い、さらに初回ターン完了後にも自動保存することで `Ctrl+C` 終了でも確実に永続化されます。
- **`Q8_0` Split-K Attention `vec4` 2 反復化**: `kv_cache_unpack.glsl` に `loadKQ8Vec4` / `loadVQ8Vec4` を追加し、`gqa_attention_*splitk_stage1.comp` の `Q8_0` ループを 4 反復（`vec2`）から 2 反復（`uint32` = `int8×4`）へ半減しました。2× RTX 5060 Ti クリーン Release 実測で `q8` KV `pp2048` Decode **`80.59 tok/s`**（`f16` `80.06 tok/s` 超過）・`pp4096` Decode **`78.07 tok/s`** を達成しました。
- **Vulkan 1.3 `subgroupSizeControl` による Wave32 明示固定**: `VkPhysicalDeviceSubgroupSizeControlFeatures` / `Properties` を有効化し、Wave32 前提シェーダーへ `VkPipelineShaderStageRequiredSubgroupSizeCreateInfo(requiredSubgroupSize: 32)` を指定することで、Intel Arc 等の可変 Subgroup ドライバでの SIMD16 無音誤計算を防ぎます。

---

## 5. Windows テレメトリ・パス正規化・Studio WebUI / SSE 仕上げ（Phase 14-4 & 14-5 / PR #136–#137）

- **Windows ネイティブホストテレメトリ**: Win32 API（`K32GetProcessMemoryInfo` / `GlobalMemoryStatusEx` / `GetSystemTimes`）により外部プロセス起動ゼロで Windows のプロセス RSS・物理 RAM 使用量・ホスト CPU 使用率をリアルタイム表示します。
- **パス正規化とモデル一覧重複解消**: `AppSettings.normalizePathKey` / `normalizeModelProfiles` で Windows の `\`/`/` 表記揺れを自動統合し、`AppSettingsStore.mutate` でロック内原子的更新を実現。`ModelSessionManager.scanLocalModels()` では分割シャード単一ファイル起動時に親ディレクトリカードと紐づけて重複表示を解消しました。
- **Studio WebUI / SSE 修正**:
  - 応答完了後に `activeAbort = null` を `renderAllHistoryMessages()` より先へ移し、ユーザー発言の「編集して再送信」「削除」が即座に押せるよう修正。
  - 空行を挟む loose 番号付きリスト（`1. ...\n\n2. ...`）を単一 `<ol>` で連番描画・`ol.start` 対応。
  - `stream: true` 時の SSE 200 送出前サンプリングバリデーション（HTTP 400 JSON 返却）、`Top-P` 下限 `0.01` 統一、タブ切替時のツールチップ自動消去、Developer Logs へのサンプリング・ペナルティ項目記録・表示を実装しました。
