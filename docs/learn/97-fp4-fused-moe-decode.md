# 97. Blackwell `MXFP4` / `NVFP4` Decode 融合 MoE & Prefill CoopMat（他 GPU 影響ゼロ設計）

## 1. 背景と目的

Phase 19-4（PR #162、[91-mxfp4-e2m1-and-blackwell-native-fp4.md](91-mxfp4-e2m1-and-blackwell-native-fp4.md)）で OCP Microscaling FP4 の GGML 標準 2 形式（`MXFP4`: type 39、`NVFP4`: type 40）と Blackwell `VK_EXT_shader_ocp_microscaling_types` 検出、さらに Dense 射影向け Tensor Core CoopMat（`64×64` / `64×32`）および汎用 Indirect MoE（`linear_{mx,nv}fp4_dp4a_*`）を実装しました。

しかし `Qwen4-35B-A3B` のような 256-Expert MoE モデルで実際に推論の大部分を占めるのは **Routed MoE 経路** です。Phase 19-4 時点では FP4 MoE は汎用 `dp4a` 経路のみで動作しており、既存の `Q4_K` / `Q5_K` / `Q6_K` / `IQ4_XS` / `Q2_K` / `Q3_K` / `IQ2_*` / `IQ3_*` に実装済みの以下 2 つの高速化が未接続でした：

1. **Decode（`seqLen == 1`）4-Wave 融合 MoE**:
   - 従来: `quantize_q8_1(x)` → `gate_up_id`（FP32 `act[8, 512]` 書出）→ `quantize_q8_1(act)` → `down_id`（FP32 `out[8, 2048]` 書出）→ `sigmoidScaleRows` → `moe_reduce_weighted_id`（中間 FP32 バッファ 2 本＋追加バリア 2 回）
   - 融合後: `linear_{mx,nv}fp4_moe_gate_up_q81_dp4a`（SiLU×Up をそのまま **Q8_1 直接書出**）→ `linear_{mx,nv}fp4_moe_down_reduce_dp4a`（Down + Shared Sigmoid Scale + Top-K Weighted Reduce を **1 ディスパッチ完結**）
2. **Prefill（`seqLen >= 16`）およびハイブリッドオフロード Streamed MiniBatch 向け Tensor Core CoopMat16/32**:
   - `linear_{mx,nv}fp4_moe[_gate_up]_coopmat[32]` を接続し、MoE Routed Prefill を `VK_KHR_cooperative_matrix` Tensor Core 演算へ移行。

---

## 2. 他 GPU・既存量子化経路への影響ゼロの保証

本 PR の最重要制約は「**RTX 5000 Blackwell 向けを含む FP4 対応が、既存の `Q4_K`/`Q5_K`/`Q6_K`/`IQ4_XS`/`Q8_0` や AMD RDNA 4 / Intel Arc / 旧 NVIDIA GPU に一切悪影響を与えないこと**」です。

これを構造的に保証するため、以下を徹底しました：

1. **既存シェーダーバイナリ（301 本）の変更ゼロ**:
   - 既存の 3 テンプレート（`linear_moe_gate_up_q81_dp4a.comp`、`linear_moe_down_reduce_dp4a.comp`、`linear_moe_kquant_coopmat.comp`）に `#elif defined(FORMAT_MXFP4)` / `#elif defined(FORMAT_NVFP4)` 分岐を**純粋追加**し、新規 12 本の SPIR-V（`linear_{mx,nv}fp4_moe_*.spv`、計 313 本）のみを生成。
   - `Shaders/compile.sh` 実行後の `git status` で既存 301 本の `.spv` が 1 バイトも変化していないことを確認済み。
2. **汎用 Vulkan 1.3 標準拡張のみで完結（ベンダーロックインなし）**:
   - 使用拡張は既存の K-Quant / IQ と完全同一（`GL_EXT_integer_dot_product` + `GL_KHR_shader_subgroup_arithmetic` + `GL_KHR_cooperative_matrix`）。
   - `VulkanPipelineCache.requiresSubgroupSize32(named:)` が `linear_mxfp4*` / `linear_nvfp4*` を自動網羅するため、AMD RDNA 4（Wave64 既定）でも安全に Wave32 で動作し、CoopMat 非対応 GPU では自動的に既存 `dp4a` / Baseline 経路へフォールバックします。

---

## 3. 数式とスレッド／レーンマッピング

256 要素スーパーブロック（`Q8_1` 8 ブロック相当）に対する Wave32（32 レーン）の完全無衝突・100% カバレッジ分担を次のように設計しました。

### 3.1 `MXFP4`（17 B / 32 要素 → 136 B / 256 要素）

- **Decode 融合（`gate_up_q81_dp4a` & `down_reduce_dp4a`）**:
  - `ib = laneId >> 2`（$0 \dots 7$: 32 要素ブロック番号）
  - `jWord = laneId & 3`（$0 \dots 3$: 16 B ペイロード中の 4 B ワード番号）
  - 各レーンは `e8m0ToFP32Half(readU8(gb))` と 4 バイト `qw = readU32LE(gb + 1 + 4 * jWord)` を読み、`common/fp4_unpack.glsl` の `fp4Pack4NibblesToI8x4` で下位ニブル 4 個（要素 $0 \dots 15$）・上位ニブル 4 個（要素 $16 \dots 31$）を 2 倍整数 E2M1（`int8x4`）へ展開し、`dotPacked4x8EXT`（`dp4a`）で `xQ8` と内積計算します。
  - $32 \text{ lanes} \times 8 \text{ elems} = 256 \text{ elems}$。
- **Prefill CoopMat（`linear_moe_kquant_coopmat.comp`）**:
  - `BLOCK_K = 32` 刻み（1 ステップ = ちょうど 1 個の `MXFP4` ブロック = 17 B）。
  - `wHalf = tid & 1`（`0` で要素 $0 \dots 15$ の下位ニブル、`1` で要素 $16 \dots 31$ の上位ニブル）により、同一バイトを重複デコードせず共有メモリ `sB[64][36]` へ非重複展開します。

### 3.2 `NVFP4`（36 B / 64 要素 → 144 B / 256 要素）

- **Decode 融合（`gate_up_q81_dp4a` & `down_reduce_dp4a`）**:
  - 1 スーパーブロック（256 要素）= 4 個の `NVFP4` ブロック × 4 サブブロック（各 16 要素、計 16 サブブロック）。
  - `sub16 = laneId >> 1`（$0 \dots 15$）、`jWord = laneId & 1`（$0 \dots 1$）と分割し、`blkInSB = sub16 >> 2`・`sIdx = sub16 & 3` でブロック先頭 `gb` と UE4M3 スケール `ue4m3ToFP32Half(readU8(gb + sIdx))` を特定。
  - 対応する `Q8_1` ブロックは `q8Blk = b * 8 + (sub16 >> 1)`、`halfInQ8 = (sub16 & 1) << 2`（前半 16 要素ならワード $0 \dots 3$、後半 16 要素ならワード $4 \dots 7$）となり、各レーンが 8 要素を `dotPacked4x8EXT` 2 命令で計算します（$32 \times 8 = 256$）。
- **Prefill CoopMat（`linear_moe_kquant_coopmat.comp`）**:
  - `BLOCK_K = 32` は 64 要素ブロックの前半（`sBase = 0`, サブブロック 0, 1）または後半（`sBase = 2`, サブブロック 2, 3）にちょうど一致。
  - `wHalf = tid & 1` で各サブブロック 16 要素を 2 スレッドへ担当させ、UE4M3 スケールと 8 バイトペイロードを 1 回ずつ読んで `sB` へ展開します。

### 3.3 バイト境界安全性

`MXFP4` のブロックサイズは 17 B（奇数）であり、行長・Expert ストライド・`byteOffset` が 4 B 境界に乗らないケースがあります。全 3 シェーダーでバイト単位アクセス `readU8` / `readU32LE`（`readUpU8` / `readUpU32LE`）を使うことで、任意のアライメントでも数値一致と安全性を保ちます。

---

## 4. 検証結果（RTX 5060 Ti 16 GB・Vulkan Validation Layer 有効）

- **Tier 1 / 3 数値一致検証（`Phase20FP4FusedMoETests`）**:
  - 12 本の新規シェーダーすべてが `VulkanPipelineCache.requiresSubgroupSize32(named:) == true` に該当することを確認。
  - `MXFP4`（`leadPad = 1` 非アライン含む）および `NVFP4` について、`CPUBackend` を参照に以下 4 経路の数値一致と Vulkan Validation Layer エラー 0 を確認：
    1. `linearIndirectGateUpDownQ81Decode`（Decode Q8_1 直接接続）
    2. `forwardIndirectMoEDecode`（Decode フル 4-Wave 融合: Shared + Routed + DownReduce）
    3. `forwardIndirectMoERoutedPrefill`（`seqLen = 16` CoopMat16 および `seqLen = 128` CoopMat32）
    4. `forwardStreamedMoEMiniBatch`（ハイブリッドオフロード Prefill CoopMat）
- **既存量子化経路への無影響確認**:
  - 既存 301 本の `.spv` 差分ゼロ。
  - `Qwen4-35B-A3B-UD-Q4_K_M`（2× RTX 5060 Ti Release クリーン条件）で出力 100% ビット一致および速度回帰ゼロを確認。
