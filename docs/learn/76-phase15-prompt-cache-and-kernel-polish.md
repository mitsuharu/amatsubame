# 76. Phase 15 (前半): テンプレート・特殊トークン厳密整合とマルチターン／Vision Prompt Cache 高速化

## 1. 背景と目的

Phase 14 完了後に実施した全体コード監査・公式 `Qwen4-35B-A3B-UD-Q4_K_M` GGUF `tokenizer.chat_template` との突合・および 2× RTX 5060 Ti 実機 Studio でのライブマルチターン検証から、実用チャット体験と Prompt Cache ヒット率に直結する 3 領域の課題が判明しました。

1. **基盤・互換性の細部（Phase 15-1 / PR #138）**: ホスト KV フォールバック時の `clearLayer` 残留、Intel Arc（Wave32 可変）と AMD RDNA（Wave64 兼 Wave32）を両立する Subgroup 制御、`VkPipelineCache` 世代管理 `dirty` 保護、`--gpus 0` 番号指定対応。
2. **公式テンプレート・特殊トークン整合と SSE エラー契約（Phase 15-2 / PR #139）**: `<tool_call>` / `</tool_call>`（ID `248058` / `248059`）や GGUF `USER_DEFINED`（`token_type == 4`）制御タグの単一トークン化、アシスタント履歴での常時 `<think>...</think>` 維持、SSE 200 送出前の完全バリデーションと途中エラーフレーム伝播。
3. **実用マルチターン & Vision Prompt Cache の高速化（Phase 15-3 / PR #140）**:
   - **BPE 再トークナイズ揺れ**: Turn 1 でモデルが 2 トークン `[198, 198]`（`\n` + `\n`）や改行＋インデントを逐次生成した際、Turn 2 で文字列から再 BPE エンコードすると貪欲マージにより `[271]`（`\n\n`）へ変化し、キャッシュ再利用が `997 → 63 tok`（TTFT `1,110 ms`）まで後退していた問題。
   - **Vision Prompt Cache の全消去**: 同解像度の別画像（同一 `<|image_pad|>` 個数）での誤ヒットを防ぐため、Vision リクエストのたびに `promptCache.invalidate()` で全セッションの Radix Tree を破棄し、Turn 2 でも毎回 27 層 ViT（`~337 ms`）と全画像トークン Prefill を再実行していた問題。
   - **スナップショット採取時の WDDM フェンス往復**: `captureHostSnapshot()` / `captureFullSnapshot()` が 30 層の GatedDeltaNet（`convHistory` + `recurrentState` = 60 本）と 10 層の KV（20〜30 本）を個別 `download` で回収しており、Windows WDDM 上で 1 ターンあたり **61〜91 回の同期フェンス待ち（`~375 ms`）** が発生していた問題。

---

## 2. 基盤安全性・テンプレート整合（Phase 15-1 & 15-2 / PR #138–#139）

### 2.1 Wave32 Subgroup 明示要求と AMD RDNA 互換ゲート（PR #138）

ハードコードされた `32` 幅シャッフルや `16×16×16` Cooperative Matrix を使う全シェーダーを `VulkanDevice.requiresSubgroupSize32(kernelName:)` で網羅し、`VulkanDevice.supportsWave32`（`minSubgroupSize <= 32 <= maxSubgroupSize` かつ `subgroupSize == 32` または `subgroupSizeControl` 有効）を満たすデバイス全体で Wave32 高速経路を解放しました。これにより、既定 `subgroupSize == 64` でも Wave32 実行をサポートする AMD RDNA GPU と、SIMD16 縮小を起こし得る Intel Arc GPU の双方で安全かつ高速に動作します。

### 2.2 `<tool_call>` 特殊トークン分離と注入防御の両立（PR #139）

Qwen4 の語彙では `<tool_call>`（`248058`）・`</tool_call>`（`248059`）は単一の制御特殊トークンですが、内側の `<function=...>` や引数 JSON 文字列はユーザー／ツール由来のデータを含みます。そこで `Qwen4ChatEncoder` では次のようにセグメントを 3 分割しました。

- `<tool_call>`: `allowSpecial = true`（単一 ID `248058`）
- `\n<function=NAME>\n<parameter=KEY>\nVAL\n</parameter>\n</function>\n`: `allowSpecial = false`（引数内に `<|im_end|>` 等が含まれても制御トークン注入を防止）
- `</tool_call>`: `allowSpecial = true`（単一 ID `248059`）

また、`BPETokenizer.loadGGUF` で `token_type == 4`（`USER_DEFINED`）の `<...>` タグも `specialTokens` へ登録し、`tiktoken.model` 単体ディレクトリでも `tokenizer_config.json` の `added_tokens_decoder` から特殊トークン表を補完するよう修正しました。

---

## 3. マルチターン BPE 再トークナイズ揺れの完全解消（Phase 15-3 / PR #140）

### 3.1 なぜ自己回帰生成 ID 列と再 BPE エンコードが乖離するのか

バイトレベル BPE トークナイザ $E: \Sigma^* \to V^*$ は貪欲マージ規則により各文字列 $s$ に対して **1 つの正規トークン列** $E(s)$ を返しますが、デコード写像 $D: V^* \to \Sigma^*$（トークン片の連結）は単射ではありません。たとえば改行 2 文字 `"\n\n"` に対して

$$
D([198, 198]) = \text{"\textbackslash n"} \mathbin{\Vert} \text{"\textbackslash n"} = \text{"\textbackslash n\textbackslash n"} = D([271]), \qquad E(\text{"\textbackslash n\textbackslash n"}) = [271] \neq [198, 198]
$$

が成り立ちます。自己回帰生成中、モデルは文脈に応じてまず単一改行 `198` を出力し、次ステップで段落空けとしてもう 1 つ `198` を出力することが頻繁にあります（コードブロック内の改行＋スペース字下げや箇条書き境界も同様）。すると Turn 1 終了時点で GPU KV / GatedDeltaNet SSM キャッシュには `[..., 198, 198, ...]` が記録されているにもかかわらず、Turn 2 で履歴文字列 $s$ を再トークナイズすると `[..., 271, ...]` となり、その位置以降の全生成トークンがキャッシュ不一致となって再 Prefill が発生していました。

### 3.2 `AssistantTurnTokenCache` と復号一致検証不変条件

`Qwen4ChatEngine` に LRU キャッシュ `AssistantTurnTokenCache` を導入し、Turn 1 が正常完了した際に `<|im_start|>assistant\n` 直後（`preGenerationBoundary`）から停止トークン直前までの実生成トークン列

$$
T_{\text{body}} = T_{\text{prompt}}[\text{preGen}\dots] \mathbin{\Vert} T_{\text{emitted}}
$$

を、`Qwen4ChatEncoder.renderAssistantTurnBodyString` が構築する期待本文文字列 $S_{\text{expected}} = \text{"<think>"} \mathbin{\Vert} r \mathbin{\Vert} \text{"</think>"} \mathbin{\Vert} c \mathbin{\Vert} \text{toolCalls}$ と照合します。

$$
D(T_{\text{body}}) = S_{\text{expected}}
$$

が厳密に成立する場合のみ $(S_{\text{expected}} \mapsto T_{\text{body}})$ を登録し、次ターン以降の `EncodeSegment.pretokenizedIds` としてそのまま注入します。この不変条件により、クライアント側でテキスト編集が行われた場合や途中打ち切りで `</think>` が閉じていない場合は自動的に通常の BPE トークナイズへフォールバックし、**意味文字列を 1 バイトも変えることなく `live_exact` ヒット率 100% と MTP ドラフタのライブ KV 引き継ぎを維持**します。

---

## 4. マルチターン Vision Prompt Cache と 128-bit 仮想画像ハッシュ（PR #140）

### 4.1 2 段 `VisionInputCache`（二重デコード回避 ＋ Turn 2 以降の ViT ゼロ化）

1. **事前検証キャッシュ**: HTTP ルーターの `validateChatRequest` でデコードした `RGBImage` と 128-bit ピクセルダイジェストを一時保持し、直後の `streamChatCompletion` での Base64 / PNG / JPEG 二重デコードを排除します（同時にマルチモーダル入力でも SSE 200 送出前に正確な `max_position_embeddings` 超過検査を実行します）。
2. **ViT 埋め込みキャッシュ**: 27 層 `Qwen4VisionEncoder` が出力した `EncodedVisionImage` を LRU 保持（最大 16 枚 / 128 MiB）します。マルチターン会話の Turn 2 以降では同一 Data URL に対して Base64 デコードも ViT GPU 実行（`768×768` で `~337 ms`）も完全にスキップします。

### 4.2 負の `Int32` 仮想画像トークン ID による誤ヒットゼロの Prompt Cache 統合

モデル本体（`embed_tokens` および Layer 1 PLE の N-gram ハッシュ）には実語彙の `<|image_pad|>`（`248056`）を渡す必要がある一方、`Qwen4PromptCache`（および `Int32` 単位でキーを直列化する `PromptCacheDiskStore`）で `<|image_pad|>` をそのまま使うと同解像度の別画像と衝突します。

そこで、画像の幅・高さ・全 RGB ピクセル列から 2 系統独立アキュムレータ + SplitMix64 で 128-bit ダイジェスト $(H_{\text{hi}}, H_{\text{lo}})$ を計算し、各 `<|image_pad|>` オフセット $k \in [0, M)$ を実語彙 ID（$\ge 0$）と絶対に交わらない負の `Int32` 範囲 $[-2147483647, -1]$ へ決定論的に写像した `cacheKeyTokens` を構築しました。

$$
\text{key}[s + k] = -\bigl((\operatorname{SplitMix64}(H_{\text{hi}} \oplus \operatorname{SplitMix64}(H_{\text{lo}} + k \cdot \phi)) \bmod (2^{31}-1)) + 1\bigr) \in [-2^{31}+1, -1]
$$

- **実フォワード列 (`promptTokens`)**: `<|image_pad|>` = `248056` のまま維持し、`suffixVisionInjections` の開始位置を `-reusedTokens` だけシフトして未処理サフィックス内の新規画像のみ埋め込み注入。
- **キャッシュ照合列 (`cacheKeyTokens`)**: `live_exact`・`checkpoint_rollback`・`radix_ram_hit`・再起動後の `disk_hit` の全 4 階層がそのまま機能し、Vision リクエスト時に他セッションのキャッシュを消去する必要がなくなりました。

---

## 5. `VulkanDevice.downloadBatch` によるスナップショット同期の一括化（PR #140）

実機 Studio 計測で Turn 2 の `live_exact` ヒット達成後も TTFT に約 `375 ms` の固定オーバーヘッドが残っていた原因を分析した結果、`preGenerationBoundary` チェックポイント採取時の `Qwen4Cache.captureHostSnapshot()` が 30 層の GatedDeltaNet 状態を 1 テンソルずつ `downloadFloat32`（計 61 回の個別 `vkQueueSubmit + vkWaitForFences`）していたことが判明しました。Windows WDDM ドライバでは 1 回のキュー提出＋フェンス待機に数 ms のカーネル遷移コストがかかるため、61 回の個別同期だけで約 `350–390 ms` を消費していました。

そこで `CoreComputeBackend` / `VulkanDevice` に `downloadBatch(_ segments: [BufferDownloadSegment])` を追加し、同一 GPU 上の全 GatedDeltaNet 状態（または全 Attention KV 層）を 64 MiB 永続ステージングバッファへ 16 バイトアラインで一括 `vkCmdCopyBuffer` 記録し、**GPU あたり 1 回の `flushBatchLocked()`（2× GPU 全体で 61 回 → 2 回）** で回収するよう最適化しました。

### 2× RTX 5060 Ti 実機 Studio クリーン計測結果（`Qwen4-35B-A3B-UD-Q4_K_M` + `mmproj-F16.gguf`, `q8` KV）

| シナリオ | Phase 15-3 前 | Phase 15-3 後（PR #140） | 改善効果 |
| --- | ---: | ---: | --- |
| **マルチターン Text（思考 + Markdown コード）Turn 2 TTFT** | `1,110 ms` *(再利用 `63 / 997` tok = `6.3%`)* | **`109.0 ms`** *(再利用 `294 / 294` tok = **`100.0%` `live_exact`**)* | **10.2× 高速化（BPE 揺れ 0 ＋ 同期 2 回化）** |
| **マルチターン Vision（`768×768` PNG）Turn 2 TTFT** | `~781 ms` *(毎回全消去・ViT 再実行)* | **`125.0 ms`** *(Turn 1 `781.0 ms`、再利用 `677 / 677` tok = **`100.0%` `live_exact`**)* | **6.25× 高速化（`-84.0%`・ViT 再実行 0）** |
| **同解像度・別画像（`blue768.png`）送信時の誤ヒット** | — *(全消去で回避)* | **`cached_tokens = 0`（誤ヒット 0・青画像を正確に認識）** | **安全性 100% 維持** |
| **Vision 実行後の別テキストセッション復帰（`radix_ram_hit`）** | キャッシュ消滅（再 Prefill） | **`235–296 ms`（`1,143 / 1,143` tok 完全復元）** | **異セッション Radix / Disk 完全共存** |
