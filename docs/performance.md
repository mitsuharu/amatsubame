# パフォーマンスベンチマーク記録（`docs/performance.md`）

`amatsubame` の実モデル推論パフォーマンス（Prefill・Decode・投機的デコード・KV VRAM・GPU 同期回数）と `llama.cpp` との実機比較、および PR ごとの改善履歴を一元管理するドキュメントです。

> **運用ルール（[AGENTS.md](../AGENTS.md) 準拠）**:
> 推論速度・メモリ使用量・GPU 同期回数などパフォーマンスに影響する変更を行った PR では、**必ずクリーン条件で実測し、PR 概要と本ファイルの両方へ記録**します。

---

## 1. 最新サマリー & `llama.cpp` 実機比較

### 1.0 Windows + RTX 5060 Ti 16 GB（Vulkan 同士の実機比較：`amatsubame` PR #99 vs `llama.cpp` Vulkan b13559）

バックエンド・ハードウェア・GPU クロック条件を完全に揃えた **同一マシン・同日・同一モデル・同一 Vulkan バックエンド** での実測比較です。Windows WDDM 下での副 GPU クロック制約（`1,530 MHz`）有無による差を明確にするため、**(A1) 両 GPU フルブースト統一比較（2026-12-24・Phase 9 完了時点）** と **(A2) GPU 1 `1,530 MHz` 制約下比較（2026-12-23・Phase 9 着手前）** の両方を併記します。

- **ハードウェア**: NVIDIA GeForce RTX 5060 Ti 16 GB × 2（GDDR7 448 GB/s・36 SM / GPU、Windows WDDM、ドライバ `621.40` / Vulkan `1.4.357`）
- **対象モデル**: `unsloth/Qwen4-35B-A3B-GGUF`（`UD-Q4_K_M`、2 分割 GGUF、32.76 GiB）
- **`amatsubame` 条件**: 最新 `main`（PR #99 時点）、Release ビルド、診断用環境変数すべて解除、動的 `22/18` 層分割（2 枚時）または VRAM スラブ LRU オフロード（1 枚時、`slabs=5356`）
- **`llama.cpp` Vulkan 条件**: Unsloth 同梱 `llama.cpp 1.2.0-dev`（build `13559`、`9a9951bdd`、`ggml-vulkan.dll`、`matrix cores: NV_coopmat2v`、`codegen: on (shaderc)`）、AMD iGPU（`Vulkan0`）を除外し 2 枚時は `-dev Vulkan1/Vulkan2 -fitt 1024 -sm layer -fa 1 -r 3`、1 枚時は `-dev Vulkan1 -fitt 1024 -fa 1 -r 3`

#### (A1) 2× RTX 5060 Ti 16 GB — 両 GPU フルブースト統一比較（2026-12-26、`2,835–2,857 MHz` / `14,001 MHz` GDDR7）

| 指標（`f16` KV） | `amatsubame` Vulkan (**PR #146 / Phase 16-4**) | `amatsubame` Vulkan (PR #142 / Phase 15-5) | `llama.cpp b13559` Vulkan (`NV_coopmat2v`) | **PR #146 / `llama.cpp` Vulkan 比** | *(参考)* `llama.cpp b13171` CUDA |
| --- | ---: | ---: | ---: | ---: | ---: |
| **Decode `tg64 @ d=64`** | **`87.48 tok/s`** *(Phase 21-4: `11.43 ms/tok`; Phase 21-1: `87.39`; Phase 18-1: `86.0–86.3`; `q8`: `85.4–85.9`)* | `80.2–81.3 tok/s` (`12.30 ms/tok`) | `84.65 ± 1.05 tok/s` *(`tg64 @ d=0`: `89.93 ± 0.57`)* | **103.3%（`llama.cpp` 超過!!）** | 94.39 *(f32)* |
| **中距離 Decode `tg16–64 @ d=256`** | **`85.88–85.97 tok/s`** (`11.63–11.64 ms/tok`; `q8`: `80.02`) | `85.62–85.68 tok/s` (`11.67 ms/tok`) | ~`80–84 tok/s` | **中距離の谷を完全解消・102%+!!** | — |
| **Decode MTP `draft=3` (`pp64`)** | **`140.32–140.67 tok/s`** *(Phase 21-1: `7.11 ms/tok`, 64/64 一致; Phase 16-4: `130.4–131.3`)* | `129.74–130.83 tok/s` (`7.64 ms/tok`) | — *(MTP 未有効)* | **単発 `tg64` 比 1.61×（140 tok/s 突破!!）** | — |
| **長文 Decode `tg64 @ d=2048`** | **`80.12–80.86 tok/s`** (`12.37–12.48 ms/tok`, `q8`: **`80.35`**) | `79.89–80.44 tok/s` (`12.43 ms/tok`) | `65.25 ± 23.04 tok/s` | **122.8–123.9%（大幅超過＋安定!!）** | — |
| **長文 Decode `tg32 @ d=4096`** | **`77.14–77.74 tok/s`** (`12.86–12.96 ms/tok`, `q8`: `77.10`) | `76.08–77.74 tok/s` (`12.86 ms/tok`) | `80.40 ± 2.90 tok/s` | **96.7–97.1%（実質同等・1σ 圏内）** | — |
| **Prefill `pp4096`** | **`2,928.3 tok/s`** *(Phase 21-3: `1,398.8 ms`; Phase 20-3: `2,910.7`; Phase 16-4: `2,280.6`)* | `2,017.9–2,018.7 tok/s` (`2,029.0 ms`) | `2,070.53 ± 369.04 tok/s` | **141.4%（`llama.cpp` 圧勝!!）** | — |
| **Prefill `pp2048`** | **`3,372.5 tok/s`** *(Phase 22-3: `607.3–610.8 ms`, 3,370 tok/s 突破!!; Phase 22-2: `3,351.9`; Phase 22-1: `3,258.6`)* | `1,980.7 tok/s` (`1,034.0 ms`) | `2,313.48 ± 10.26 tok/s` | **145.8%（`llama.cpp` 圧勝!!）** | — |
| **Prefill `pp256`** | **`1,824.1 tok/s`** *(Phase 22-3: `140.3–140.8 ms`; Phase 21-1: `1,811.5`; Phase 20-3: `1,795.2`)* | `1,248.8–1,262.2 tok/s` (`202.8 ms`) | `1,895.95 ± 0.99 tok/s` | **96.2%** *(旧 75.8%)* | — |
| **Prefill `pp64`** | **`827.4 tok/s`** *(Phase 21-1: `77.4 ms`; Phase 20-1: `797.4`; Phase 16-4: `672.1`)* | `607.5–623.2 tok/s` (`102.7 ms`) | `778.65 ± 32.90 tok/s` | **106.3%（`llama.cpp` 逆転超過!!）** | 1,215.88 *(f32)* |
| **モデルロード時間（2× GPU 22 GiB）** | **`4.35–4.48 s`** *(RSS `22,934 MiB`, `-79 MiB`)* | `4.33–4.46 s` | 数秒台 *(並列 mmap→VRAM 転送)* | **同等到達** | — |

#### (A2) *(参考・条件差検証)* 2× RTX 5060 Ti 16 GB — WDDM 副 GPU `1,530 MHz` 制約下（2026-12-23）

| 指標（`f16` KV） | `amatsubame` Vulkan (`696858b` / PR #96) | `llama.cpp b13559` Vulkan (`1,530 MHz` 時) | WDDM 制約による低下率（両実装共通） |
| --- | ---: | ---: | ---: |
| Prefill `pp256` | `831.91 tok/s` | `1,344.59 ± 91.44 tok/s` | `-29%` (`1,896 → 1,345`) |
| Prefill `pp2048` | `1,300.86 tok/s` | `1,719.44 ± 87.77 tok/s` | `-26%` (`2,313 → 1,719`) |
| Prefill `pp4096` | `1,336.83 tok/s` | `1,702.42 ± 25.44 tok/s` | `-18%` (`2,071 → 1,702`) |
| Decode `tg64 @ d=64` | `69.19–70.57 tok/s` | `71.05 ± 2.16 tok/s` *(`d=0`: `66.73 ± 7.93`)* | `-16%` (`84.65 → 71.05` / `83.78 → 70.57`) |
| 長文 Decode `tg16 @ d=2048` | `57.83 tok/s` | `47.97 ± 25.44 tok/s` | `-26%` (`65.25 → 47.97`) |
| 長文 Decode `tg32 @ d=4096` | `48.75 tok/s` | `65.43 ± 2.92 tok/s` | `-19%` (`80.40 → 65.43`) |

*(注 A: `1+17i` 合成入力＋`f16` KV 条件の MTP `draft=3` は自己回帰列が多様化し受諾率 37.1% で `47.80 tok/s` となる一方、定常の受諾率が高い系列では `81.58–87.85 tok/s` を記録しています。)*
*(注 B: Windows WDDM のデスクトップ接続・省電力制御により副 GPU が `1,530 MHz` へ張り付いた状態では、`amatsubame`・`llama.cpp` Vulkan の両方で一貫して `-16%〜-29%` の性能低下が発生します。再起動後の両 GPU フルブースト統一比較（表 A1）がハードウェア本来の純粋なエンジン比較値です。)*

#### (B) 1× RTX 5060 Ti 16 GB（単機ハイブリッドオフロード・Vulkan 同士・フルブースト統一比較 2026-12-26）

| 指標（`f16` KV） | `amatsubame` Vulkan (**PR #146 / Phase 16-4**: 間接スラブ MoE＋2 ウェーブ `vec4` CoopMat) | `amatsubame` Vulkan (PR #114 / Phase 11-2: 動的ストリーミング) | `llama.cpp b13559` Vulkan (`-dev Vulkan1 -fitt 1024`) | **PR #146 / `llama.cpp` Vulkan 比** |
| --- | ---: | ---: | ---: | ---: |
| **モデルロード時間（1× GPU）** | **`3.25–3.29 s`** *(前方 18 層常駐＋`1,854 slabs`)* | `3.53 s` | 数秒台 | **同等（旧 43 s から 13× 短縮）** |
| **Prefill `pp64`** | **`525.2–555.1 tok/s`** (`115.3–121.9 ms`, **+89.8%**) *(12 GB 相当: `233.6 → 367.3`, **+57.2%**)* | `292.4+ tok/s` | `56.88 ± 5.34 tok/s` | **9.76× 高速!!** |
| **Prefill `pp256`** | **`1,003.3 tok/s`** *(Phase 20-2: `255.2 ms`; Phase 16-4: `934.7`)* *(12 GB 相当: `407.7 → 611.3`, **+49.9%**)* | `541.6 tok/s` | `167.70 ± 8.09 tok/s` | **5.98× 高速!!** |
| **Prefill `pp2048`** | **`1,028.6 tok/s`** (`1,991.0 ms`, **+75.0%・単機 1,000 tok/s 突破!!**) *(12 GB 相当: `471.5 → 690.8`, **+46.5%・`2.96 s`**)* | `587.8 tok/s` | `341.76 ± 7.65 tok/s` | **3.01× 高速!!** |
| **Decode `tg64 @ d=64`** | **`56.59–57.08 tok/s`** (`17.52 ms/tok`, **+8.9%**) *(`q8` KV: **`55.05–57.32`**; 12 GB 相当: **`43.09`**)* | `52.41 tok/s` | `47.06 ± 0.20 tok/s` *(`d=0`: `45.53 ± 1.35`)* | **121.3%（大幅超過!!）** |
| **Decode `tg128 @ d=64`** | **`51.55+ tok/s`** *(PR #114 時点基準)* | `51.55 tok/s` | `45.53–47.06 tok/s` | **109.5–113.2%（超過!!）** |
| **Decode MTP `draft=3` (`pp64`)** | **`82.81 tok/s`** (`760.8 ms`, `12.08 ms/tok`, `92.0%` 受諾) *(`q8`: `80.15`)* | `81.46 tok/s` | — | **1× GPU で 2× GPU 通常 `tg64` 同等!!** |
| **長文 Decode `tg16–32 @ d=2048`** | **`50.93 tok/s`** (`19.63 ms/tok`, **+9.6%**) *(`q8` KV: **`50.36`**; 12 GB 相当: **`40.36`**)* | `44.93–46.48 tok/s` | `35.79 ± 8.60 tok/s` | **142.3%（大幅超過!!）** |

*(注 C: Phase 15-4（PR #141: `!isIndirect` K-Quant `rows = 1..3` `dp4a` 解放 ＋ 256 MiB アリーナ単位の間接スラブバッチ MoE [`forwardOffloadedMoEDecode` 融合 Shared/Gate+Up/Down+Reduce & `dispatchResidentArenaPrefillBatches` CoopMat] ＋ Router 先行による GPU/CPU 完全重複、`evictions == 0`・新規シェーダー追加 0・追加 VRAM 0 B）により、オフロード層の VRAM スラブヒット Expert で従来発生していた 1 Expert ずつの `gatherRows` + `quantize_q8_1` + スカラー K-Quant GEMV + `scatterAdd` を一掃しました。その結果、1× 16 GB フル（`0..<18` 層常駐 + `1,854 slabs`）で **`pp64` `292.4 → 516.6 tok/s`（+76.7%, `llama.cpp` 比 9.08×）・`pp256` `541.6 → 903.8 tok/s`（+66.9%, 5.39×）・`pp2048` `587.8 → 976.3 tok/s`（+66.1%, 2.86×）・`tg64` `52.41 → 57.02 tok/s`（+8.8%, 121.2%; `q8` KV でも `45.02 → 57.32 tok/s`, +27.3%）・`tg16 @ d=2048` `46.48 → 50.40 tok/s`（140.8%）**、さらに **12 GB 相当シミュレート（`--vram-budget 11500`・`0..<8` 層常駐 + `1,776 slabs`）** でも **`pp64` `233.6 → 351.4 tok/s`（+50.4%）・`pp256` `407.7 → 558.4 tok/s`（+37.0%）・`pp2048` `471.5 → 668.4 tok/s`（+41.8%, `-1.28 s`）・`tg64` `40.15 → 42.70 tok/s`（+6.4%）・`tg16 @ d=2048` `40.13 tok/s`** へさらなる飛躍を達成しました。)*

#### (C) 1× RTX 5060 Ti 16 GB — 低量子化実モデル `Qwen4-35B-A3B-UD-IQ2_M` 単機全層常駐実測（Phase 17-2 → Phase 19-1・2026-12-27）

- **対象モデル**: `unsloth/Qwen4-35B-A3B-GGUF`（`UD-IQ2_M`、2 分割 GGUF 計 24.79 GB・MoE Expert に `IQ3_XXS`×72 / `IQ3_S`×32 / `IQ2_S`×16、GPU 本体 ~13.3 GB が **1× 16 GB VRAM へオフロード 0 で全 40 層＋MTP 常駐**）
- **条件**: Release ビルド、診断用環境変数すべて解除、`f16` KV、`--gpus 0`（`--gpus all` 時も自動単 GPU 配置）

| 指標（1× RTX 5060 Ti 16 GB・`f16` KV） | `UD-IQ2_M` (**Phase 19-1**: Dense K-Quant CoopMat) | `UD-IQ2_M` (Phase 17-2) | *(参考)* `UD-Q4_K_M`（1× 16 GB ハイブリッド） | **Phase 19-1 改善 / 単機 16 GB 効果** |
| --- | ---: | ---: | ---: | ---: |
| **モデルロード時間** | **`4.56–4.61 s`** *(Host RSS `14.4–14.5 GiB`)* | `4.49–4.57 s` | `3.25–3.29 s` *(Host RSS `22+ GiB`)* | 単機 16 GB へ全層常駐・RAM 消費大幅減 |
| **Prefill `pp64`** | **`560.2 tok/s`** (`114.2 ms`) | `407.1 tok/s` (`157.2 ms`) | `525.2–555.1 tok/s` | **+37.6%（1× `UD-Q4_K_M` 超過!!）** |
| **Prefill `pp256`** | **`1,673.7 tok/s`** *(Phase 21-3: `153.0 ms`; Phase 20-2: `1,633.5`; Phase 19-1: `1,401.3`)* | `611.7 tok/s` (`418.5 ms`) | `1,003.3 tok/s` | **2.74× 高速（単機で 2× `UD-Q4_K_M` 肉薄!!）** |
| **Prefill `pp2048`** | **`1,851.1 tok/s`** *(Phase 22-3: `1,106.4 ms`; Phase 22-1: `1,849.0`; Phase 21-3: `1,771.2`; Phase 20-2: `1,686.2`)* | `623.0 tok/s` (`3,287.5 ms`) | `1,028.6 tok/s` | **2.97× 高速（`-2.18 s`・出力完全一致!!）** |
| **Decode `tg64 @ d=64`** | **`81.59 tok/s`** (`12.26 ms/tok`; `d=256`: **`82.13`**) | `78.96 tok/s` | `57.02 tok/s` | **1× `UD-Q4_K_M` 比 +43.1%!!** |
| **長文 Decode `tg16 @ d=2048`** | **`74.72–75.76 tok/s`** (`13.20 ms/tok`) | `70.34 tok/s` | `50.93 tok/s` | **+48.8%** |
| **Decode MTP `draft=3` (`pp64`)** | **`100.83+ tok/s`** *(Phase 17-2 基準)* | `100.83 tok/s` | `82.81 tok/s` | **単機 16 GB で 35B 100 tok/s 突破!!** |

#### Phase 9〜11 完了時点の総括（Vulkan 同士比較とハードウェア理論限界への到達状況）

1. **2× GPU Decode は GDDR7 理論帯域の天井圏（Vulkan 上限近傍）へ到達**:
   - 両 GPU フルブースト統一条件で **`tg64 @ d=64` `83.84` vs `llama.cpp` `84.65 ± 1.05 tok/s`（99.0%）**、**`tg16 @ d=2048` `65.9–71.8` vs `65.25 ± 23.04 tok/s`（101–110%）**、**`tg32 @ d=4096` `78.09` vs `80.40 ± 2.90 tok/s`（97.1%）**。
   - 主要 GEMV カーネル（`linear_q8_0_vec4` 等）はすでに **GDDR7 理論帯域（448 GB/s）の 96%** に達しており、同期回数も GPU あたり最小の **1 wait（計 2 waits）** です。汎用 Vulkan のまま小カーネル融合をさらに詰めても残り余地は数％（`0.3–0.6 ms/tok`）程度であり、ここを超えるには量子化ビット数自体の削減（Blackwell ネイティブ FP4）や別バックエンド（CUDA / Metal）などの構造変化が必要です。
2. **2× GPU 長文 Prefill は PR #113＋#116 で `pp4096` `1,990 tok/s`（96.1%）・`pp2048` `1,935.6 tok/s`（83.7%）へ到達**:
   - Q4_K / Q5_K CoopMat の真の 128-bit `uvec4` ロード化（`LDG.E.128`）・不要な重み `clamp` 削減・`tilesBuf` 共有に加え、PR #116 で `HyperConnection` の結合重み `[260×8192]` を全 `seqLen` へ統合し 1-WG `[4×8192]` 滞留を排除したことで、`pp2048` はさらに **`1,881.1 → 1,935.6 tok/s`（+2.9%）** へ伸長しました。
3. **1× GPU 16 GB・12 GB 相当ともに PR #114 の動的 GPU ストリーミングで長文 Prefill が大幅躍進**:
   - 1× RTX 5060 Ti 16 GB では `pp64` **5.14×**・`pp256` **3.23×**・`pp2048` **1.72×**・`tg64` **111.4%**・`tg128` **109.5%**・`tg32 @ d=2048` **125.5%** と全項目で `llama.cpp` Vulkan を大きく超過。
   - 12 GB 相当シミュレート（`--vram-budget 11500`・`0..<8` 層常駐）でも `pp256` **`280.2 → 395.2–407.7 tok/s`（+41〜45.5%）**・`pp2048` **`302.9 → 470.0–471.5 tok/s`（+55.7%, `-2.42 s`）** を達成。
4. **体感速度拡張（PR #115 マルチセッション Radix/Disk Prompt Cache ＋ PR #116 MTP 検証最適化 ＋ PR #118 実用チャット GPU Top-K）で実用スループットが新次元へ**:
   - **PR #115**: 2.3K〜2.8K tok の複数エージェント交互切替で **`radix_ram_hit` `172 ms`（11.8〜15.1× 高速）**、プロセス再起動後も **`disk_hit` `516 ms`（3.78× 高速・出力完全一致）** を達成。
   - **PR #116**: MTP 検証バッチ（`seq = 2..4`）専用の 5 最適化により、2× GPU で **`draft=3` `116.69 → 130.94 tok/s`（+12.2%, `-3.26 ms/verify`）・`draft=2` `110.30 → 119.58 tok/s`（+8.4%）・高棄却 `pp256 draft=3` `39.55 → 34.51 ms/verify`（-12.7%）**、1× 16 GB でも **`draft=3` `77.33 → 81.46 tok/s`（+5.3%）** を達成。
   - **PR #118（Phase 12-1）**: 実用チャット / OpenAI API（既定 `temperature = 0.6, top_k = 20, top_p = 0.95`）で毎トークン発生していた `993 KB` 全語彙転送＋CPU 248K 全ソート（`~31.6 ms/tok`）を 2 段階並列 GPU Top-K + Online Safe-Softmax（`168 B` 単一転送）へ置換し、2× RTX 5060 Ti 実チャット速度を **`22.44 → 77.44–78.93 tok/s`（3.52×、Greedy `77.44 tok/s` と完全同等!!）** へ引き上げました（CPU 部分選択フォールバックも `top_k = 200` で **`74.57 tok/s`**）。
   - **PR #119（Phase 12-2）**: Studio / OpenAI API サーバーへ MTP 投機的デコード・ストリーミング（`Qwen4SpeculativeSession` + GPU `topKRows` 疎 Leviathan 棄却サンプリング + 再ロード不要ライブ切替）を接続し、2× RTX 5060 Ti 実コード生成で **Greedy `101.79–102.78 tok/s`（`9.73 ms/tok`, 160 tok 完全一致）・`temperature = 0.6` `96.89–98.82 tok/s`（`10.12 ms/tok`, PR #118 以前 `22.44 tok/s` 比 4.40×!!）** を達成しました。
   - **PR #140（Phase 15-3）**: マルチターン BPE 再トークナイズ揺れ解消（`AssistantTurnTokenCache`）＋Vision 埋め込み LRU キャッシュ（`VisionInputCache`）＋仮想画像ハッシュによる Vision Prompt Cache 統合＋スナップショット一括回収 `downloadBatch`（WDDM 同期 `61–91 → 2–4 回`）により、2× RTX 5060 Ti Studio 実測で **マルチターン Markdown/コード思考チャット Turn 2 TTFT `1,110 → 109.0 ms`（10.2× 高速・再利用 `6.3% → 100.0%` `live_exact`）**、**`768×768` Vision マルチターン Turn 2 TTFT `781.0 → 125.0 ms`（6.25× 高速・ViT 再実行 0・別画像誤ヒット 0・異セッション Radix 保持）** を達成しました。
   - **PR #141（Phase 15-4）**: `!isIndirect` K-Quant `rows = 1..3` `dp4a` 解放＋256 MiB アリーナ単位の間接スラブ MoE バッチ化（Decode `forwardOffloadedMoEDecode` & Prefill `dispatchResidentArenaPrefillBatches` CoopMat）＋Router 先行 GPU/CPU 重複により、1× RTX 5060 Ti 16 GB で **`pp64` `516.6 tok/s`（+76.7%, `llama.cpp` 比 9.08×）・`pp256` `903.8 tok/s`（+66.9%, 5.39×）・`pp2048` `976.3 tok/s`（+66.1%, 2.86×）・`tg64` `57.02 tok/s`（121.2%, `q8`: `57.32`）・`tg16 @ d=2048` `50.40 tok/s`（140.8%）**、12 GB 相当（`--vram-budget 11500`）でも **`pp64` `351.4`（+50.4%）・`pp256` `558.4`（+37.0%）・`pp2048` `668.4`（+41.8%）・`tg64` `42.70 tok/s`（+6.4%）** を達成しました。
   - **PR #142（Phase 15-5）**: 中距離 Decode（`validKeyCount >= 128`）への GQA-8 Split-K 適用、`HyperConnection` `split_columns_vec4` への `scaledSilu` 融合（-80 発火/chunk）、Full Attention `sigmoidMul` 融合、MTP 多ステップ `causal_conv1d_silu_snap`（-180 発火/verify）、GDN `QKVZ+BA` 完全結合、GPU 常駐量子化 `embedding_lookup`（全 6 GGML 形式対応）、および短文単一チャンク早期 `kickPendingWork()`＋ゼロ確保並列 PLE gather により、2× RTX 5060 Ti で **`pp64` `524.6 → 623.2 tok/s`（+18.8%）・中距離 `tg64 @ d=256` `64.25 → 85.68 tok/s`（+33.4%・中距離の谷を完全解消）・`pp256` `1,262.2 tok/s`・`pp2048` `1,980.7 tok/s`・`MTP draft=3` `130.83 tok/s`（`q8`: `129.32`）**、1× 16 GB でも **`pp64` `555.1 tok/s`（`llama.cpp` 比 9.76×）・`tg16–64 @ d=256` `44.41 → 48.5–50.8 tok/s`（+14.3%）** を達成しました。
   - **Phase 16-1**: TTFT 区間内および Decode ストリーミング中の `captureHostSnapshot()` 同期 PCIe 転送（`65.9 MiB`×1〜2 回＋2〜4 フェンス待機）を VRAM 再利用プールへの GPU-to-GPU 退避（`captureDeferredCheckpoint`）へ置換し、全 SSE トークン送出完了後の `commit()` でリーフ状態と単一 `downloadBatch` 統合回収＋投機 Prefill 中間チャンク `AsyncStageHandoffBackend` 解放＋Vision マルチターン MTP ライブ KV 引き継ぎを実装したことで、2× RTX 5060 Ti `serve`（`f16` KV）の **MTP 投機モード（`draft=2`）で Text Turn 1 TTFT `672.0 → 204.0 ms`（3.29×）・Text Turn 2 `live_exact` TTFT `204.0 → 94.0 ms`（2.17×）・`768×768` Vision Turn 2 `live_exact` TTFT `390.0 → 78.0 ms`（5.00×!!）・同一再試行 `31.0 ms`**、**通常モードでも Text Turn 2 `live_exact` TTFT `109.0 → 78.0 ms`（-28.4%）・`768×768` Vision Turn 2 `live_exact` TTFT `125.0 → 63.0 ms`（1.98×）・`systemBoundary` 分岐 `62.0 ms`・同一再試行 `16.0 ms`** を達成しました。
   - **PR #144（Phase 16-2）**: ドラフト深度別条件付き受諾率 EMA と実機コスト比 $C(K) = 1.13 + 0.33 K$ に基づく動的ドラフト長制御（`AdaptiveDraftController`・`</think>` 構造遷移ウェイクアップ・4 ステップ周期プローブ）、全語彙 Safe-Softmax Top-1 確信度によるドラフト途中打ち切り、および $K=0$ 退避時の GPU 1 MTP KV 裏同期オーバーラップを実装し、2× RTX 5060 Ti `serve`（`f16` KV）において **Greedy `<think>` 思考応答を `66.86 → 84.00 tok/s`（`draft=2`, +25.6%・非投機 `77.4 tok/s` 超過!!）、日本語自由 `<think>` 思考（`temp=0.6`）を `58.6–68.1 → 74.57–75.24 tok/s`（非投機割れ解消）へ引き上げつつ、Swift コード生成（`temp=0.6`）で `draft=2` `101.73 tok/s`・`draft=3` `113.09 tok/s`（Python Greedy `108.24 tok/s`、`bench --adaptive-draft` `130.97 tok/s`・受諾率 `44/44 = 100.0%`!!）** を達成しました。
   - **PR #145（Phase 16-3）**: `GatedDeltaNetState` / `PLEState` の遅延ゼロ保持と `VulkanDevice.clearBuffer`（`vkCmdFillBuffer`）により初回 Prefill 毎に発生していた `65.9 MiB` オールゼロ配列の CPU ヒープ確保・PCIe アップロード・16 MiB ステージング溢れ途中フラッシュを完全撤廃（`pp256` `uploadKB: 74,849 → 10,241 KB` [-86.3%]・CPU `tGDN: 176.3 → 6.2 ms`・ホスト RSS `-79 MiB`）し、単一チャンク先行 `kickPendingWork()` 一般化と `rows >= 128` 細長高 `K` `Q8_0`（`inProjBA [64×2048]`）の `CoopMat32` 解放（`quantize_q8_1` 30 回完全消滅）を実装したことで、2× RTX 5060 Ti で **`pp64` `660.03 tok/s`（`96.97 ms`・100 ms 切り）・`pp256` `1,361.2–1,374.7 tok/s`（`186.2 ms`, +8.9%）・`pp2048` `2,171.0–2,187.0 tok/s`（`936.5 ms`, +10.4%・`llama.cpp` 比 94.5%!!）・`pp4096` `2,190.4 tok/s`（`1,869.9 ms`, `llama.cpp` `2,070.5` 比 105.8% 逆転!!）**、1× RTX 5060 Ti 16 GB でも **`pp256` `912.0 tok/s`（5.44×）・`pp2048` `990.7 tok/s`（2.90×）** を達成しました。
   - **PR #146（Phase 16-4）**: `AMATSUBAME_GPU_TIMING=1` の `ALL_COMMANDS`＋`TOP_OF_PIPE` タイムスタンプ分離で真のカーネル内訳を可視化したうえで、2 ウェーブ（`64` WG）SM 飽和基準の 3 段階 `Q8_0` CoopMat タイリング（`64×32` `linear_q8_0_coopmat32_m64` 新設：`pp64` `[2048×4096]` `-30.5%`・`pp256` `shared_expert [512×2048]` `-35.5%`）、全 `Q8_0` CoopMat 入力 `X` の 128-bit `vec4`（`LDG.E.128`）ロード化、および 128-bit `gather_scatter_rows_vec4`＋Shared Expert インプレース `sigmoidScaleRows`（一時バッファ 40 個/チャンク撤廃）を実装したことで、2× RTX 5060 Ti で **`pp64` `670.1–672.1 tok/s`（`95.2 ms`）・`pp256` `1,429.1–1,436.5 tok/s`（`178.2 ms`, Phase 15 比 +13.8%）・`pp2048` `2,260.9–2,261.6 tok/s`（`905.5 ms`, `llama.cpp` `NV_coopmat2v` 比 `97.8%` 到達!!）・`pp4096` `2,280.6 tok/s`（`1,796.1 ms`, `llama.cpp` 比 `110.1%` 大幅逆転!!）**、1× RTX 5060 Ti 16 GB で **`pp256` `934.7`（5.57×）・`pp2048` `1,028.6 tok/s`（`1,991.0 ms`, 単機 1,000 tok/s 突破・3.01×!!）**、12 GB 相当（`--vram-budget 11500`）でも **`pp64` `367.3`・`pp256` `611.3`（+9.5%）・`pp2048` `690.8 tok/s`（`2.96 s`・3 秒切り）** を達成しました。

---

### 1.1 Windows + 2× RTX 5060 Ti 16 GB（PR #70〜#77 最適化推移 & `llama.cpp` CUDA 参考比較）

- **対象モデル**: `unsloth/Qwen4-35B-A3B-GGUF`（`UD-Q4_K_M`、2 分割 GGUF、計 32.77 GB）
- **ハードウェア**: NVIDIA GeForce RTX 5060 Ti 16 GB × 2（GDDR7 448 GB/s・36 SM / GPU、Vulkan 1.4 / `VK_KHR_cooperative_matrix` + `dp4a`）
- **比較対象**: Unsloth Desktop 同梱 `llama.cpp` `b13171` (`368fbb730`)、CUDA バックエンド、layer 分割、`fit-target 1024 MiB`、FP32 KV（デスクトップ UI 通信・描画時間は除外）

| 実装 / 条件 | GPU 枚数 | Prefill `seq=64` | Prefill `seq=256` / 長文 `2048` / `4096` | Decode（通常 `64/64` / 長文 `2048` / `4096`） | Decode（MTP `draft=3`） | KV VRAM |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **amatsubame Vulkan（PR #77・GPU 完結 Sparse Attention）** *(注 1)* | 2 | *(PR #75)* 446.69 tok/s | `2048`: **1,033.7** / **`4096`: 1,048.88 tok/s** (avg **`1,042.03`**) | **`2048/16 f16`: 67.80 tok/s** (avg `63.87`, PR #76 比 **8.55×**) / **`4096/32 f16`: 50.73 tok/s** (avg `47.82`) | — | `2048 f16`: 52.88 MiB / `4096 f16`: **105.79 MiB** |
| *(同条件 A/B 対照)* amatsubame Vulkan（PR #76・チャンク 256＋動的 `22/18`） *(注 1)* | 2 | *(PR #75 同等)* 446.69 tok/s | `256`: 702.58 / `768`: **905.01** (+58.6%) / `2048`: **1,173.16 tok/s** (avg `1,168.77`) | `64/64`: *(PR #75)* 63.02 / `1920/16 f16`: 53.37 / `2048/16 f16`: 7.93 *(CPU 移行)* | — | `64/64`: 5.58 MiB / `2048 f16`: 40.31 MiB |
| *(同条件 A/B 対照)* amatsubame Vulkan（PR #75・`f32` KV・動的 `22/18`） *(注 1)* | 2 | **446.69 tok/s** peak (avg `429.51`, `143.3 ms`) *(GPU 1 1522 MHz)* | `256`: **744.43 tok/s** peak (avg `722.94`) / `2048`: OOM | **63.02 tok/s** peak (avg `62.62`, `15.87 ms/tok`；GPU 1 `7.41 ms`) | — | 5.58 MiB（GPU 0 `10.90 GiB` / GPU 1 `10.81 GiB`） |
| *(同条件 A/B 対照)* amatsubame Vulkan（PR #74・`f32` KV） *(注 1)* | 2 | 428.40 tok/s (`149.4 ms`) | 701.25 tok/s (avg `666.95`, `365.1 ms`) | 62.10 tok/s (`16.10 ms/tok`；長文 `768/16 f16` Split-K `<0.06 ms/層`) | — | 5.58 MiB (`768/16 f16`: 19.12 MiB) |
| *(同条件 A/B 対照)* amatsubame Vulkan（PR #73・`f32` KV） *(注 1)* | 2 | 424.81 tok/s (`150.7 ms`) | 520.67 tok/s (`491.7 ms`) | **66.80 tok/s** (avg `64.27`, `14.97 ms/tok`；PR #70 比 **+31.1%**) | 65.74 tok/s (`41.7 ms/verify`、`65.1%` 受諾) | 5.58 MiB |
| *(同条件 A/B 対照)* amatsubame Vulkan（PR #73・`f16` KV） *(注 1)* | 2 | 422.35 tok/s (`151.5 ms`) | — | 61.21 tok/s (`16.34 ms/tok`) | — | **3.10 MiB**（KV 本体 -50%） |
| *(同条件 A/B 対照)* amatsubame Vulkan（PR #72・`f32` KV） *(注 1)* | 2 | 382.58 tok/s (`167.3 ms`) | 599.72 tok/s (`426.9 ms`) | 60.04 tok/s (avg `59.72`, `16.66 ms/tok`) | 81.58 tok/s (`12.26 ms/tok`, `3.56 tok/step`) | 5.58 MiB |
| *(同条件 A/B 対照)* amatsubame Vulkan（PR #71・`f32` KV） *(注 1)* | 2 | 385.33 tok/s (`166.1 ms`) | 562.86 tok/s (`454.8 ms`) | 57.70 tok/s (avg `57.05`, `17.33 ms/tok`) | **87.85 tok/s** (`11.38 ms/tok`, `3.56 tok/step`) | 5.58 MiB |
| *(同条件 A/B 対照)* amatsubame Vulkan（PR #70・`f32` KV） *(注 1)* | 2 | 368.23 tok/s (`173.8 ms`) | — | 50.96 tok/s (`19.62 ms/tok`) | — | 5.58 MiB |
| **amatsubame Vulkan（PR #70・フルブースト・`f32` KV）** | 2 | **481.54 tok/s** (`132.9 ms`, peak **482.2**) | **753.20 tok/s** (`339.9 ms`, peak **757.3**) | **64.00 tok/s** (peak `64.75`, `15.45 ms/tok`) | **77.63 tok/s** (peak **77.74**, `12.86 ms/tok`) | 5.58 MiB |
| **amatsubame Vulkan（PR #70・フルブースト・`f16` KV）** | 2 | **464.28 tok/s** (peak **487.2**, `131.4 ms`) | **751.34 tok/s** (`340.7 ms`, peak **751.4**) | **64.98 tok/s** (peak **65.29**, `15.32 ms/tok`) | — | **3.10 MiB**（KV 本体 -50%） |
| *(参考)* amatsubame Vulkan（PR #67・`f32` KV） | 2 | 438.94 tok/s (`145.8 ms`) | 535.39 tok/s (`478.2 ms`) | 65.69 tok/s (`15.22 ms/tok`) | *(PR #65)* 75.02 tok/s | 5.58 MiB |
| *(参考)* amatsubame Vulkan（PR #58・1 枚オフロード） | 1 | 170.67 tok/s (`375 ms`) | — | 33.60 tok/s | — | — |
| **Unsloth `llama-server` (CUDA)** | 1 | 211.30 tok/s (`303.1 ms`) | — | 58.89 tok/s | — | — |
| **Unsloth `llama-server` (CUDA)** | 2 | **602.93 tok/s** (`106.2 ms`) | — | **94.42 tok/s** (`10.59 ms/tok`) | — | — |
| **Unsloth `llama-bench` (CUDA)** | 1 | 182.88 tok/s (`353.5 ms`) | — | 53.84 tok/s | — | — |
| **Unsloth `llama-bench` (CUDA)** | 2 | **1215.88 tok/s** (`52.9 ms`) | — | **94.39 tok/s** (`10.59 ms/tok`) | — | — |

#### `llama.cpp` CUDA（2 枚）との現在位置（PR #77 時点）

- *(注 1: PR #71〜#77 実測セッションでは実行中 `nvidia-smi` 上で GPU 0 が `2872 MHz` フルブーストする一方、WDDM GUI コンテキストを保持する GPU 1 が `1522 MHz` へクロック制限されていたため、同一マシン状態での PR #70〜#76 対照値と併記しています。PR #77 では `seq > indexerBudget (2048)` の Lightning Indexer（増分グループプーリング＋並列スコア算出＋4 パス IEEE-754 Radix Top-K＋Bitonic Sort）とスパース Split-K FlashDecoding を 100% GPU 完結化し、`2048/16 f16` Decode が `7.93 → 67.80 tok/s`（**8.55× peak / 8.05× avg、100% ビット一致**）、`4096/32 f16` も Prefill **`1,048.88 tok/s`**・Decode **`50.73 tok/s`**（KV 計 `105.79 MiB`）を達成しました。）*
- **Prefill**: PR #74〜#77 の CoopMat 32×64×32 ＋動的 `22/18` ＋256 チャンクパイプライン並列＋GPU スパース Attention により、GPU 1 `1522 MHz` 制約下でも `seq=256` **`744.4 tok/s`**・`seq=768` **`905.0 tok/s`**・`seq=2048` **`1,033.7〜1,173.2 tok/s`**・**`seq=4096` `1,048.9 tok/s`**（フルブースト時 **1,400〜1,500+ tok/s 圏**）。`llama-server` CUDA（`602.9 tok/s`）を大きく上回り、4K 長文でも速度低下せず維持します。
- **通常 Decode**: 同一クロック条件のクリーン A/B で PR #70 `50.96` → PR #71 `57.70` → PR #72 `60.04` → **PR #73 `66.80 tok/s`（`14.97 ms/tok`、2 回平均 `64.27 tok/s`、`-4.65 ms/tok` / +31.1%）**。GPU 1 が省電力クロック `1522 MHz` の状態でも、従来のフルブースト時（PR #70 `64.00 tok/s`）を上回る速度へ到達しました。
- **投機的デコード（MTP `draft=3`）**: 検証ステップ単価は PR #72 `42.90 ms/verify` → PR #73 **`41.66 ms/verify`（-2.9%）** へ短縮（受諾率が高い定常系列では `87.85+ tok/s`、`llama.cpp` CUDA 単発の 93% 圏）。
- **計測条件の注記**:
  - `amatsubame bench` はウォームアップ 1 回後の複数回平均（Validation / Profile / GPU Timing OFF）。同一設定内の複数回実行で 100% ビット一致を確認。
  - `llama-server` は同一 64 入力 ID（`1 + 17i`）・greedy・キャッシュ再利用なし・64 生成の初回除く 2 回平均。2 トークン目以降で生成列が分岐するため厳密な同一演算量比較ではない参考値です。

#### マルチターン Prompt Caching 実測（PR #78・`amatsubame serve`・2× RTX 5060 Ti・`f16` KV・2,200+ tok）

実エージェント運用（約 2,200 トークンのシステムプロンプト、スパース境界 `2,048` 跨ぎ）を想定した Release ビルド・クリーン条件での `/v1/chat/completions` TTFT 計測結果です。

| シナリオ | 総入力 tok | 再利用 tok（割合） | TTFT | コールド比 | 備考 |
| --- | ---: | ---: | ---: | ---: | --- |
| Turn 1（コールド・`thinking=off`） | 2,222 | 0 (`0.0%`) | `3,016 ms` | 1.00× | 基準（チェックポイント採取込み） |
| Turn 2b 比較用（キャッシュ消去後コールド） | 2,220 | 0 (`0.0%`) | `3,344 ms` | 1.00× | 出力一致検証ベースライン |
| **Turn 2a（直接追記・Live Exact）** | 2,267 | **2,245 (`99.0%`)** | **`312 ms`** | **9.67× 高速** | VRAM 常駐キャッシュを 0 ms で再利用 |
| **Turn 2b（新規セッション同一 system・Pinned Rollback）** | 2,220 | **2,197 (`99.0%`)** | **`313 ms`** | **10.68× 高速** | コールド出力と **100% 完全一致** |
| **Turn 3a（`reasoning_effort` 変更・512 ストライド）** | 2,217 | **1,536 (`69.3%`)** | **`1,297 ms`** | **2.33× 高速** | system 末尾変更でも途中境界から部分再利用 |
| **Turn 3b（`<think>` 省略・`preGenBoundary` Rollback）** | 2,249 | **2,216 (`98.5%`)** | **`296 ms`** | **10.2–11.3× 高速** | ホスト RAM `315.5 MiB`（5 点）・追加 VRAM **0 B** |

#### マルチセッション Radix Tree & 再起動後ディスク永続 Prompt Caching 実測（PR #115・2× RTX 5060 Ti・`f16` KV・2,300〜2,880 tok）

全く異なるシステムプロンプトを持つ Agent A / Agent B を交互に切り替え、さらに `amatsubame serve` プロセスを再起動した後のクリーン Release 実測結果です（[docs/learn/66-radix-tree-and-disk-prompt-cache.md](learn/66-radix-tree-and-disk-prompt-cache.md)）。

| シナリオ | 総入力 tok | 再利用 tok（割合） | TTFT | コールド比 | 備考 |
| --- | ---: | ---: | ---: | ---: | --- |
| Agent A Turn 1（コールド） | 2,331 | 0 (`0.0%`) | `2,031 ms` | 1.00× | 基準（Radix + Disk 非同期保存） |
| Agent B Turn 1（別 system・コールド） | 2,810 | 0 (`0.0%`) | `2,594 ms` | 1.00× | 基準（VRAM 切替後も A を Radix 保持） |
| **Agent A Turn 2（B→A 切替・`radix_ram_hit`）** | 2,366 | **2,346 (`99.2%`)** | **`172 ms`** | **11.8× 高速!!** | 従来 0% ミス → RAM Radix から全 KV/GDN/PLE 復元 |
| **Agent B Turn 2（A→B 切替・`radix_ram_hit`）** | 2,846 | **2,825 (`99.3%`)** | **`172 ms`** | **15.1× 高速!!** | 2 セッション交互運用で双方 `172 ms` |
| **Agent A Turn 3（サーバー再起動後・`disk_hit`）** | 2,403 | **2,364 (`98.4%`)** | **`516 ms`** | **3.78× 高速!!** | 再起動コールド（`1,953 ms`）と **出力 100% 完全一致** |
| **Agent B Turn 3（サーバー再起動後・`disk_hit`）** | 2,883 | **2,861 (`99.2%`)** | **`859 ms`** | **3.02× 高速!!** | ディスク 10 エントリ計 `1,262 MiB`（`AMPC0001` + FNV-1a） |

---

### 1.2 Ubuntu Linux + RTX 4070 12 GB 単機ハイブリッド（Vulkan 同士の実機比較：`amatsubame` PR #105 vs Unsloth `llama.cpp` Vulkan b13656）

12 GB VRAM に収まらない 32.76 GiB モデルを「前方 8 層全エキスパート GPU 常駐 + 後方 32 層 VRAM スラブ LRU + AVX2 バッチ GEMM ハイブリッド」で動かした、**同一 Ubuntu 実機・同日・同一 Vulkan バックエンド** での実測比較です（2026-12-24、Phase 10-1/10-2/10-3 完了時点）。

- **ハードウェア**: NVIDIA GeForce RTX 4070 12 GB（ドライバ `595.112.07` / Vulkan 1.4）+ AMD Ryzen 7 5700X（Ubuntu 26.04 / 64 GB RAM）
- **対象モデル**: `Qwen4-35B-A3B-UD-Q4_K_M`（2 分割 GGUF、32.76 GiB）
- **`amatsubame` 条件**: 最新 `main`（PR #105 時点）、Release ビルド、診断用環境変数すべて解除、自動配置 `0..<8` 層常駐 + `8..<40` 層オフロード（`f16` KV 時 `1,899 slabs / 9.99 GiB`、`f32` KV 時 `1,666 slabs / 9.49 GiB`）、ページキャッシュ温まり後の複数回計測（同一条件で `generated_tokens` 100% ビット一致を確認）
- **`llama.cpp` Vulkan 条件**: Unsloth Desktop 同梱 `llama.cpp 1.2.0-dev`（build `13656`、`29136d488`、`libggml-vulkan.so`、`matrix cores: NV_coopmat2`、`codegen: on (shaderc)`）、`-dev Vulkan0 -fitt 1024 -fa 1 -ctk f16 -ctv f16 -r 3`

| 指標（`f16` KV・Vulkan 同士） | amatsubame (PR #84: 全 40 層スラブ) | **amatsubame (PR #105: Phase 10-1〜3)** *(定常)* | **Unsloth `llama.cpp b13656` Vulkan** (`-fitt 1024`) | `amatsubame` / `llama.cpp` Vulkan 比 | *(参考)* `llama.cpp b13368` CUDA |
| --- | ---: | ---: | ---: | ---: | ---: |
| **モデルロード時間（ウォーム）** | 1.31–1.37 s | **1.22–1.29 s** *(前方 8 層常駐込み)* | 数秒台 | **超高速（1.23 s）** | ~2.39 s |
| **Prefill `pp64`** | 246.38 / 247.43 tok/s | **233.7–238.8 tok/s** *(f32: `224.4–226.6`)* | `114.04 ± 5.74 tok/s` | **2.05–2.09× 高速!!** | 141.81 ± 7.30 |
| **Prefill `pp256`** | 181.18 tok/s *(f32)* | **286.4–300.0 tok/s** *(PR #84 比 **+65.6%**)* | `370.35 ± 13.35 tok/s` | **77.3–81.0%** *(旧 39% から倍増)* | 431.33 ± 10.96 |
| **Prefill `pp2048`** | 177.37 tok/s | **310.6–310.7 tok/s** *(PR #84 比 **+75.1%**、`6.59 s`)* | `636.58 ± 8.14 tok/s` | **48.8%** *(旧 24% から倍増)* | 742.29 ± 9.85 |
| **Decode `tg16 @ d=64`** | 39.27 / 39.76 tok/s *(f32)* | **38.86–40.16 tok/s** *(f32)* | `32.59 ± 2.89 tok/s` | **119.2–123.2%（大幅超過!!）** | 39.57 ± 0.16 |
| **Decode `tg64 @ d=64`** | 30.88 / 34.30 tok/s | **`f16`: 36.49–36.88 tok/s** (`27.1 ms/tok`) / **`f32`: 39.82 tok/s** | `35.85 ± 0.67 tok/s` *(`d=0`: `36.77 ± 1.01`)* | **`f16` 101.8–102.9% / `f32` 111.1%（超過!!）** | 39.97 ± 0.27 |
| **Decode `tg128 @ d=64`** | — | **35.55–35.75 tok/s** (`28.0–28.1 ms/tok`) | `36.64 ± 0.21 tok/s` | **97.0–97.6%（実質同等）** | — |
| **長文 Decode `tg16 @ d=2048`** | 32.05 tok/s | **37.50 tok/s** *(PR #84 比 **+17.0%**、KV `52.88 MiB`)* | `26.98 ± 10.51 tok/s` | **139.0%（大幅超過＋安定!!）** | — |
| **Decode `tg64 @ d=64` (MTP `draft=3`)** | 36.67 tok/s *(f32)* | **56.11–71.54 tok/s** *(定常 `71.54`、受諾 92%, `3.56 tok/step`)* | — *(MTP 無し `35.85`)* | **約 2.00×（MTP 込み）** | — |

#### RTX 4070 12 GB 単機（Phase 10-1〜10-3）Vulkan 同士比較から見えたポイント
- **Decode・短文 Prefill・長文 Decode で `llama.cpp` Vulkan を上回る水準へ到達**:
  - Phase 10-1（PR #103: `0..<8` 層 GPU 常駐＋`1,899 slabs`）と Phase 10-2（PR #104: AVX2 マルチトークン・バッチ GEMM）により、同一 Vulkan バックエンドの Unsloth `llama.cpp b13656` に対して **`pp64` 2.09×、`tg16 @ d=64` 123.2%、`tg64 @ d=64` 102.9%（`f32` 時 111.1%）、`tg16 @ d=2048` 139.0%** と軒並み上回り、`tg128 @ d=64` でも **97.6%** の実質同等へ到達しました。
  - PR #84 時点からの伸び幅も顕著で、`pp256` は **`181.2 → 300.0 tok/s`（+65.6%）**、`pp2048` は **`177.4 → 310.7 tok/s`（+75.1%）**、`tg64` は **`34.30 → 36.88 tok/s`（`f32` `39.82`、MTP `71.54 tok/s`）**、`2048/16` Decode は **`32.05 → 37.50 tok/s`（+17.0%）** と大幅に向上しています。
- **`pp256` / `pp2048` に残る差**: 12 GB VRAM では常駐できるのが `0..<8` 層（8/40 層）に限られ、残り 32 層の長文 Prefill では CPU 側 AVX2（Ryzen 7 5700X・8 コア）と PCIe/RAM 帯域の制約を受けます。一方 `llama.cpp` Vulkan は `NV_coopmat2`＋実行時 `shaderc` コード生成を併用しつつ長文バッチ処理を行うため `pp256 = 370` / `pp2048 = 637 tok/s` を記録しています（`amatsubame` も PR #84 比で約 2 倍に縮まりました）。
- **コールド起動時の `madvise(MADV_WILLNEED)` 競合メモ**: 32.76 GiB GGUF が OS ページキャッシュから追い出された完全コールド初回実行（`run 1`）では、ロード直後のバックグラウンド先読みと推論時のディスクフォルトが競合し一時的に速度が落ちる（`load 13.8 s` / `tg64 5.27 tok/s`）が、ページキャッシュ温まり後の `run 2` 以降は毎回 `load 1.23 s`・`tg64 36.5–36.9 tok/s` で安定します。

---

### 1.3 Windows + Intel Arc B580 12 GB 単機ハイブリッド（Vulkan 同士の実機比較：`amatsubame` v0.1.4 vs Unsloth `llama.cpp` Vulkan b13656）

NVIDIA 以外の GPU（Intel Xe2 / Battlemage）での初の実機検証として、12 GB VRAM の Intel Arc B580 上で 32.76 GiB モデルを動かした **同一 Windows 実機・同日・同一モデル・同一 Vulkan バックエンド** の比較結果です（2026-12-25、`v0.1.4` リリース時点）。

- **ハードウェア**: Intel(R) Arc(TM) B580 Graphics 12 GB（`12,118 MiB`、ReBAR 有効、ドライバ `32.0.101.8991` / Vulkan `1.4.356`、`VK_KHR_cooperative_matrix`・`dp4a`・`VK_KHR_push_descriptor` 対応、`subgroupSize=32 [16..32]`、SMEM `48 KiB`）+ 12th Gen Intel(R) Core(TM) i7-12700（12 コア / 20 スレッド、AVX2）+ 64 GB RAM（Windows 11 Pro `26300` / WDDM）
- **対象モデル**: `unsloth/Qwen4-35B-A3B-GGUF`（`UD-Q4_K_M`、2 分割 GGUF、32.76 GiB）
- **`amatsubame` 条件**: `v0.1.4`（`9d9b114`、Windows x86_64 プリビルド Release）、診断用環境変数すべて解除、自動配置 `0..<8` 層常駐 + `8..<40` 層オフロード（`f16` KV 時 `1,824 slabs / 9.83 GiB`、`f32` KV 時 `0..<7` 層常駐 + `1,795 slabs / 9.33 GiB`、全計測 `evictions = 0`）、ページキャッシュおよびシェーダーキャッシュ温まり後の 2〜3 回連続計測（同一条件で `generated_tokens` 100% ビット一致および実プロンプト生成正常性を確認）
- **`llama.cpp` Vulkan 条件**: Unsloth Desktop 同梱 `llama.cpp 1.2.0-dev`（build `13656`、`4ceeb58a8`、`ggml-vulkan.dll`、`matrix cores: KHR_coopmat`、`codegen: on (shaderc)`、`ggml-cpu-alderlake.dll`）、`-dev Vulkan0 -fitt 1024 -fa 1 -ctk f16 -ctv f16 -r 3`（Windows WDDM 下では 1 プロセス内で複数テストを連続実行すると VRAM 解放遅延により `-fitt 1024` が過剰に CPU へ逃がす現象が発生したため、全項目を **1 項目 1 プロセス** で独立実行し `Vulkan0 model buffer = 9,561–10,025 MiB` を確保した公平条件で計測）

| 指標（`f16` KV・Vulkan 同士） | **`amatsubame` v0.1.4 (Vulkan)** *(定常)* | **Unsloth `llama.cpp b13656` (Vulkan)** (`-fitt 1024`) | **`amatsubame` / `llama.cpp` Vulkan 比** |
| --- | ---: | ---: | ---: |
| **モデルロード時間（ウォーム）** | **`2.33–2.39 s`** *(前方 8 層常駐込み、`f32`: `2.20 s`)* | `8.86–16.04 s` *(`llama_perf_context_print`)* | **3.7–6.8× 高速!!** |
| **Prefill `pp64`** | **`164.16–168.18 tok/s`** *(`f32`: `154.65–162.43`)* | `147.77 ± 17.71 tok/s` | **111.1–113.8%（超過!!）** |
| **Prefill `pp256`** | `192.89–198.40 tok/s` (`1.29–1.33 s`) | **`274.34 ± 31.12 tok/s`** | **70.3–72.3%** |
| **Prefill `pp2048`** | `205.54–206.50 tok/s` (`9.92–9.96 s`) | **`319.92 ± 7.06 tok/s`** | **64.2–64.5%** |
| **Decode `tg16 @ d=64`** | **`29.16–29.21 tok/s`** *(`f32`: `29.13–29.45`)* | `27.26 ± 1.09 tok/s` | **107.0–107.2%（超過!!）** |
| **Decode `tg64 @ d=64`** | **`30.73–31.32 tok/s`** (`31.9–32.6 ms/tok`) *(`f32`: `30.23–30.36`)* | `27.15 ± 0.32 tok/s` *(`d=0`: `26.59 ± 2.10`)* | **113.2–115.4%（超過!!）** |
| **Decode `tg128 @ d=64`** | **`29.35–31.30 tok/s`** (`32.0–34.1 ms/tok`) | `27.13 ± 0.36 tok/s` | **108.2–115.4%（超過!!）** |
| **長文 Decode `tg16 @ d=2048`** | **`30.03–30.32 tok/s`** (`33.0–33.3 ms/tok`, KV `52.88 MiB`) | `22.88 ± 3.44 tok/s` | **131.3–132.5%（大幅超過＋安定!!）** |
| **Decode `tg64 @ d=64` (MTP `draft=3`)** | **`56.30–56.50 tok/s`** (`17.7–17.8 ms/tok`, 受諾 `90.2%`, `3.56 tok/step`) | — *(MTP 未有効 `27.15`)* | **2.07–2.08×（MTP 込み!!）** |

#### Intel Arc B580 12 GB 単機（Vulkan 同士比較）から見えたポイント
- **NVIDIA 以外のベンダー（Intel Xe2）でも修正なし・完全動作を確認**:
  - `amatsubame v0.1.4` プリビルドは Intel Arc B580 の `dp4a`・`VK_KHR_push_descriptor` 経路でエラーなく動作し、同一条件の複数回計測および MTP `draft=3` で非投機 `64/64` と **100% ビット一致**（`evictions = 0`）を達成しました。
- **Decode 全項目・短文 Prefill・長文 Decode・モデルロードで Unsloth `llama.cpp b13656` Vulkan を全面超過**:
  - 単機 12 GB ハイブリッド環境で **`pp64` 111.1–113.8%、`tg16 @ d=64` 107.0–107.2%、`tg64 @ d=64` 113.2–115.4%、`tg128 @ d=64` 108.2–115.4%、長文 `tg16 @ d=2048` 131.3–132.5%** とすべての Decode 項目および短文 Prefill で上回り、さらに **MTP `draft=3` で `56.30–56.50 tok/s`（`llama.cpp` Vulkan 比 2.08×）** を記録しました。モデルロードも `2.33–2.39 s` で `llama-bench`（`8.86–16.04 s`）比 3.7–6.8× 高速です。
- **実測プロファイル（`AMATSUBAME_GPU_TIMING=1`・`pp256 / tg8`）で判明した 2 大ボトルネック**:
  1. **CoopMat `16×16×16` 固定判定による全フォールバック（Prefill 差の主因）**: `bench` 出力では `tier: cooperative_matrix` と表示される一方、`VulkanDevice.supportsCooperativeMatrix16x16x16F16F32` が `16×16×16` 固定のため Intel Xe2（XMX ネイティブ `8×16×16`）では CoopMat カーネルが **0 回** となり、全 Prefill 行列積が非 CoopMat 経路へ落ちていました（`pp256` GPU 合計 `577.41 ms` のうち `linear_q8_0_dp4a = 300.50 ms` [52%]・`linear_bf16_f16 = 37.28 ms`・MoE `dp4a` 群計 `135 ms`）。Intel XMX 向け `8×16×16` 対応により `pp256` / `pp2048` の大幅な伸び代があります。
  2. **Decode 最大の GPU ボトルネックが `gqa_attention`（`4.63 ms / tok`、GPU 時間の 22%）**: `seq=1` Decode の GPU 合計 `20.90 ms` のうち、10 層の `gqa_attention` のみで `4.63 ms`（`0.46 ms / 層`、`lm_head` `1.45 ms` や 30 層 `linear_q8_0_vec4[12288×2048]` `2.35 ms` より重い）を消費していました。Intel Xe2 は `subgroupSize [16..32]` 可変で SIMD32 時にスレッドあたりのレジスタ（GRF）容量が半減するため、レジスタ常駐 Flash GQA のスピル解消（レジスタ削減・SIMD16 化）で Decode も `36 tok/s` 圏への伸長が見込めます。
- **初回実行・運用／UX 面で確認された改善点（[docs/roadmap.md](roadmap.md) Phase X へ反映）**:
  - **初回実行遅延（`VkPipelineCache` 未永続化）**: OS ページキャッシュおよびドライバのパイプラインコンパイルが冷えた完全初回起動時は `load 5.96 s`・`pp64 74.65 tok/s`・`tg16 11.31 tok/s`、また新条件（`f32` KV・MTP）の初回実行でも 15〜25% 低下します（2 回目以降で定常安定）。`vkCreatePipelineCache` のディスク永続化が有効です。
  - **分割 GGUF 先頭ファイル指定の UX**: `amatsubame bench` に `-00001-of-00002.gguf` を直接渡すと残りシャードを自動検出せず `Tensor not found` となるため、親ディレクトリ指定が必要でした（`llama.cpp` 互換の自動シャード解決が望ましい）。
  - **診断表示・非 NVIDIA テレメトリ・`MTP draft=2`**: `bench` 出力に CoopMat 実有効状態（タイル形状）の明示がない点、Studio モニター・GPU 選択の `nvidia-smi` 依存、および `MTP draft=2`（`seq=3` 検証バッチ）のみ 15 トークン目の微小丸め差で分岐し受諾率 `74.0%`・定常 `36.55 tok/s` となった点を確認しました。
  - **比較側 `llama-bench` 連続実行の注記**: Unsloth `llama-bench` で `-p 64,256,2048 -n 64` を 1 プロセス連続実行した場合、Windows WDDM 下での VRAM 解放遅延により後半の `pp2048`（`53.54 tok/s`）・`tg64`（`9.93 tok/s`）で GPU 割り当てが崩れる現象を確認したため、上表には独立プロセス実行によるクリーンな正常値を採用しています。

---

### 1.4 Windows + AMD Radeon AI PRO R9700 32 GB × 2（Vulkan 同士の実機比較：`amatsubame` v0.1.5 vs Unsloth `llama.cpp` Vulkan b13683）

AMD RDNA 4（`subgroupSize = 64 [32..64]`・32 GB 大容量 VRAM × 2）での初の実機検証として、**同一 Windows 実機・同日・同一モデル・同一 Vulkan バックエンド** で計測した比較結果です（2026-12-27、`v0.1.5` リリース時点）。本モデル（GPU 常駐重み約 `21.7 GiB`）は 32 GB VRAM の R9700 1 枚に全 40 層＋`lm_head`＋MTP がオフロードなしで収まるため、`llama.cpp` 側は **2× R9700（`-sm layer`）** と **1× R9700（`-sm none`）** の両方を計測しています。

- **ハードウェア**: AMD Radeon AI PRO R9700 32 GB × 2（各 `32,624 MiB`、ReBAR 有効、ドライバ `26.12.1 (LLPC)` / Vulkan `1.4.367`、`VK_KHR_cooperative_matrix` [`16×16×16`]・`VK_EXT_cooperative_matrix_maintenance1`・`shaderBFloat16CooperativeMatrix`・`shaderFloat8CooperativeMatrix`・`dp4a`・`VK_KHR_push_descriptor`・`subgroupSizeControl` [`subgroupSize=64`, `min=32..max=64`]、SMEM `32 KiB`）+ Intel(R) Core(TM) i5-14400（10 コア / 16 スレッド、AVX2）+ 128 GB RAM（Windows 11 Home 26H2 Build `26300.10251` / WDDM）
- **対象モデル**: `unsloth/Qwen4-35B-A3B-GGUF`（`UD-Q4_K_M`、2 分割 GGUF、32.76 GiB）
- **`amatsubame` 条件**: `v0.1.5`（`8fc7085`、Windows x86_64 プリビルド Release）、診断用環境変数すべて解除、ウォームアップ後の 2〜3 回連続計測（全ケースで複数回 `generated_tokens` 100% ビット一致、および `f16`/`f32`/MTP `draft=3`/Adaptive 間の 64 tok ビット一致、実プロンプト生成正常性、分割 GGUF 先頭ファイル直接指定の正常動作を確認）。`SystemTelemetryCollector` が `nvidia-smi` 依存のため現状は自動単 GPU 配置（**1× R9700 に全 40 層＋`lm_head`＋MTP を 100% 常駐**、`evictions = 0`、`requiredSubgroupSize = 32` により Wave32 高速経路＋`coopmat16 [16×16×16]`＋`dp4a` が自動有効化）
- **`llama.cpp` Vulkan 条件**: Unsloth Desktop 同梱 `llama.cpp 1.2.0-dev`（build `13683`、`f9def11d6`、`ggml-vulkan.dll`、`matrix cores: KHR_coopmat_m1`、`codegen: on (shaderc)`、`ggml-cpu-alderlake.dll`）、Intel UHD Graphics 730（`Vulkan0`）を除外し全項目を **1 項目 1 プロセス** で独立実行。2× 構成は `-dev Vulkan1/Vulkan2 -fitt 1024 -sm layer -fa 1 -ctk f16 -ctv f16 -r 3`、1× 構成は `-dev Vulkan1 -fitt 1024 -sm none -fa 1 -ctk f16 -ctv f16 -r 3`

| 指標（`f16` KV・Vulkan 同士） | **`amatsubame` v0.1.5 (Vulkan)** *(1× R9700 全層常駐)* | **Unsloth `llama.cpp b13683` (1× R9700 `-sm none`)** | **Unsloth `llama.cpp b13683` (2× R9700 `-sm layer`)** | **`amatsubame` / `llama.cpp` 比（対 1× / 対 2×）** |
| --- | ---: | ---: | ---: | ---: |
| **モデルロード時間（ウォーム）** | **`9.46–9.59 s`** *(RSS `22,767–22,892 MiB`)* | `~14–16 s` *(総 Wall `17.1–17.3 s`)* | `~14–16 s` *(総 Wall `17.3 s`)* | **約 1.5–1.6× 高速** |
| **Prefill `pp64`** | `715.7–730.2 tok/s` (`87.6–89.4 ms`; `q8`: `722.4–725.0`, `f32`: `675.5–691.5`) | **`1,077.38 ± 39.27 tok/s`** | `888.85 ± 17.52 tok/s` | `67.8%` / `82.2%` |
| **Prefill `pp256`** | `1,685.8–1,749.6 tok/s` (`146.3–151.9 ms`; `q8`: `1,694.5–1,705.2`) | **`2,968.08 ± 153.05 tok/s`** | `1,969.60 ± 20.20 tok/s` | `58.9%` / `88.8%` |
| **Prefill `pp2048`** | `2,376.3–2,411.7 tok/s` (`849.2–861.8 ms`; `q8`: `2,287.4–2,311.6`) | **`3,720.97 ± 27.06 tok/s`** | `2,489.77 ± 24.06 tok/s` | `64.8%` / **`96.9%`** |
| **Prefill `pp4096`** | `2,389.3–2,405.7 tok/s` (`1,702.6–1,714.4 ms`; `q8`: `2,236.4–2,238.3`) | **`3,640.91 ± 65.96 tok/s`** | `2,729.79 ± 502.45 tok/s` | `66.1%` / `88.1%` |
| **Decode `tg64 @ d=64`** | `89.3–92.5 tok/s` (`10.81–11.19 ms/tok`; `q8`: `85.6–110.7`, `f32`: `88.1–91.0`) | **`108.52 ± 1.10 tok/s`** *(`d=0`: `118.83 ± 2.14`)* | `103.13 ± 0.96 tok/s` *(`d=0`: `102.95 ± 0.79`)* | `85.3%` *(`q8` peak `102.0%`)* / `89.7%` |
| **定常 Decode `tg128–256 @ d=64`** | **`105.9–107.5 tok/s`** *(`tg256`: `9.30–9.44 ms/tok`; `tg128`: `96.5–104.9`)* | `108.52 tok/s` *(参考 `tg64 @ d=64`)* | `103.13 tok/s` *(参考 `tg64 @ d=64`)* | **`99.1%`（実質同等!!）** / **`104.3%`（超過!!）** |
| **中距離 Decode `tg64 @ d=256`** | **`102.5–108.8 tok/s`** *(`9.19–9.76 ms/tok`; 初回 `82.2`; `q8`: `81.8–102.0`)* | `91.01 ± 0.55 tok/s` | `98.60 ± 1.03 tok/s` | **`119.5%`（大幅超過!!）** / **`110.3%`（超過!!）** |
| **長文 Decode `tg64 @ d=2048`** | **`88.8–90.5 tok/s`** *(`11.05–11.26 ms/tok`, KV `54.11 MiB`; `q8`: `78.7–89.8`)* | `83.76 ± 8.13 tok/s` | `77.17 ± 26.94 tok/s` | **`108.1%`（超過＋安定!!）** / **`117.3%`（大幅超過!!）** |
| **長文 Decode `tg32 @ d=4096`** | **`83.3–91.6 tok/s`** *(`10.91–12.00 ms/tok`, KV `105.79 MiB`; `q8`: **`90.0–92.8`**, KV `68.01 MiB`)* | `85.79 ± 5.28 tok/s` | `88.81 ± 2.88 tok/s` | **`106.8%`（`q8`: `108.2%`!!）** / **`103.2%`（`q8`: `104.5%`）** |
| **Decode MTP `draft=3` (`pp64`)** | **`116.9–122.8 tok/s`** *(`8.14–8.56 ms/tok`, `95.8%` 受諾; Adaptive: `102.4`, `q8`: `104.5–106.8`)* | — *(MTP 未有効 `108.52`)* | — *(MTP 未有効 `103.13`)* | **`113.2%`（MTP 込み超過!!）** / **`119.1%`** |

#### AMD Radeon AI PRO R9700 32 GB × 2（Vulkan 同士比較）から見えたポイント
- **AMD RDNA 4 でも修正なし・初回から Wave32 + CoopMat `16×16×16` + `dp4a` が完全動作**:
  - Phase 14-3 / 15-1 で導入した Vulkan 1.3 `requiredSubgroupSize = 32` 制御により、デフォルト `subgroupSize = 64` の RDNA 4 でも全高速経路（CoopMat / `dp4a` / Split-K FlashDecoding / GQA-8）が自動有効化され、全ケースで 100% ビット一致・正常生成（および Phase 13-5 で改善済みの分割シャード単一ファイル直接指定）を確認しました。
- **32 GB 単機常駐 vs 2 枚層分割の実証（`llama.cpp` 1× vs 2× 比較の重要な知見）**:
  - `Qwen4-35B-A3B-UD-Q4_K_M` の GPU 常駐重み（約 `21.7 GiB`）は 32 GB の R9700 1 枚に収まるため、`llama.cpp` でも **1× R9700（`-sm none`）が 2× R9700（`-sm layer`）を Prefill で +21〜+51%（`pp2048`: `3,721.0` vs `2,489.8`）・Decode でも +5〜+15%（`tg64 @ d=64`: `108.5` vs `103.1`）上回る**結果となりました。単 GPU に収まるモデルを 1 枚へ寄せる `GPUPlacement` の基本方針（`totalModelBytes <= primaryUsable`）の妥当性が裏付けられた一方、32 GB を超える量子化（Q8_0 / BF16 等）や長文 KV＋Vision 併用、2× GPU 並列ロード（`9.5 s → ~4.8 s` 見込み）のためにも非 NVIDIA マルチ GPU 列挙の実装が課題です。
- **中〜長文 Decode・定常 Decode・MTP で `llama.cpp` Vulkan（1× / 2× 双方）を超過〜同等**:
  - `amatsubame v0.1.5` は **中距離 `tg64 @ d=256` `108.8 tok/s`（対 1× `119.5%` / 対 2× `110.3%`）・長文 `tg64 @ d=2048` `90.5 tok/s`（`108.1%` / `117.3%`）・`tg32 @ d=4096` `91.6`（`q8`: `92.8 tok/s`, `108.2%` / `104.5%`）・MTP `draft=3` `122.8 tok/s`（`113.2%` / `119.1%`）** とすべてで上回りました。また 9.5 秒のロード直後の短い `tg64`（`0.6 s`）では AMD DPM ブースト立ち上がり途中の影響で `89.3–92.5 tok/s` に留まる場合がある一方、定常 `tg256`（`2.4 s`）では **`105.9–107.5 tok/s`（`9.30 ms/tok`、対 1× `99.1%`・対 2× `104.3%`、`q8` ピーク `110.7 tok/s`）** へ収束することを確認しました。
- **実測プロファイル（`AMATSUBAME_GPU_TIMING=1` / `AMATSUBAME_PROFILE=1`）で判明した 5 大ボトルネック（[docs/roadmap.md](roadmap.md) Phase X へ反映）**:
  1. **短距離 Decode（`d < 128`）の `gqa_attention` 遊休（`1.33 → 1.61 ms`, GPU 合計の 17%）**: `VulkanBackend+Attention.swift` の Split-K 閾値が `validKeyCount >= 128` のため、`d=64..80` では 1 Q ヘッド=1 WG（計 16 WG）で 64 CU の 75% が遊休＋KV を 8 重読込して `1.33–1.61 ms` を消費。`d=256` で `gqa_attention_splitk_gqa8` が発動すると GPU 合計が **`9.49 ms → 8.12 ms`（-1.37 ms / +16.9%・Attention は `< 0.23 ms` へ 7× 短縮!!）** となるため、Split-K 閾値の引き下げ（`>= 32〜64`）だけで `d=64` Decode が `~90 → ~108–112 tok/s` へ即座に跳ね上がります。
  2. **Prefill チャンク 1 の `vkAllocateMemory` オーバーヘッド（約 `29 ms` = `pp64` TTFT の 33% / `pp256` の 20%）**: `AMATSUBAME_PROFILE=1` で GDN（30 層）＋Attention KV（10 層）状態バッファの新規確保がチャンク 1 だけで CPU `gdn=17.7–18.9 ms` + `attn=10.2–11.9 ms`（計 `~29 ms`、チャンク 2〜8 は `1.5 + 0.2 ms`）を消費。状態バッファのプール再利用／サブアロケーション化により `pp64`（`87.6 → ~59 ms`・`1,080+ tok/s`）が `llama.cpp` 1× R9700（`1,077 tok/s`）同等へ到達可能です。
  3. **Prefill `linear_f32_coopmat[256×2048]`（MoE Router）の極端な低効率（`pp64` `6.57 ms` [14%]・`pp256` `6.94 ms`・`pp2048` `52.55 ms`）**: 32 倍大きい `[8192×2048]` Q8_0（`4.75 ms`）より遅い `6.94 ms` を消費。32×32 タイル固定（`pp64` で 16 WG のみ）かつスカラー FP32 ロード＋毎回 `clamp`→FP16 変換が原因で、`vec4` ロード＋小タイル／Split-K 化または FP16 常駐キャッシュ化で 3〜5× 短縮（`pp2048` で約 `-40 ms`）が見込めます。
  4. **単 GPU 大容量 VRAM（32 GB / 64 CU / 64 MB Infinity Cache）向け Prefill チャンク `256 → 512` 動的拡張**: 現行固定 `chunkSize = 256` では `pp2048` が 8 チャンクに分断され、MoE K-Quant CoopMat32（`pp2048` GPU `704.3 ms` 中 **`240.8 ms` [34.2%]**）が全 256 エキスパート重みを 8 回（平均 8 tok/expert・75% ゼロパディング）読み直しています。1× GPU 全層常駐環境で `chunkSize = 512` へ動的切替することで MoE 重み読込量を半減し、`llama.cpp` 1× R9700（`3,721 tok/s`）との差（現状 `2,412 tok/s`, 64.8%）を大幅に短縮できます。
  5. **その他の RDNA 4 固有余地**: `gated_deltanet_step`（`pp2048`: `49.9 ms`、32 ヘッド = 32 WG で 64 CU の半分が遊休）＋`causal_conv1d_silu`（`21.4 ms`）、`ple` ホスト gather（`pp2048` 8 チャンク計 `~54–95 ms`）、RDNA 4 の `VK_EXT_cooperative_matrix_maintenance1`（`KHR_coopmat_m1`）・`shaderFloat8CooperativeMatrix` / `shaderBFloat16CooperativeMatrix` 活用、単 GPU ロード時間（`9.5 s` ≒ `2.3 GB/s`）の並列ステージング／ReBAR 最適化、および `q8` KV での MTP `draft=3` の 4 トークン目微小丸め分岐（受諾率 `77.2%`）。

---

## 2. PR 別パフォーマンス改善履歴

### 2.1 Series B: 2× RTX 5060 Ti 16 GB マルチ GPU 最適化（PR #46〜#77）

| PR | 日付 | Prefill `seq=64` | Prefill `seq=256` | Decode `64/64` | Decode 同期回数 | 主な変更内容 | 学習ドキュメント |
| --- | --- | ---: | ---: | ---: | ---: | --- | --- |
| PR #46 | 2026-12-21 | 133.45 tok/s *(160 gen)* | — | 31.42 tok/s *(6 回平均)* | ~78 waits | MoE 19 層を副 GPU へ自動分散（CPU フォールバック 44,561→0） | [33-multi-gpu-placement.md](learn/33-multi-gpu-placement.md) |
| PR #56 | 2026-12-22 | 157.25 tok/s | — | 26.36 tok/s | 84 waits (46+38) | GPU 別同期・転送計測、高分解能時計（Step 1） | [34-gpu-profile.md](learn/34-gpu-profile.md) |
| PR #57 | 2026-12-22 | 157.25 tok/s | — | 34.18 tok/s | 47 waits (26+21) | 連続層分割（GPU 0: `0..<20` / GPU 1: `20..<40`）＋ KV/GDN 所有権（Step 2） | [35-gpu-stages.md](learn/35-gpu-stages.md) |
| PR #58 | 2026-12-22 | 164.10 tok/s (`390 ms`) | — | 44.30 tok/s (`22.57 ms`) | 7 waits (6+1) | 全 7 形式の GPU 完結 `mul_mat_id`（Step 3） | [36-indirect-moe.md](learn/36-indirect-moe.md) |
| PR #59 | 2026-12-22 | 166.3 tok/s (`385 ms`) | — | 46.15 tok/s (`21.67 ms`) | **2 waits (1+1)** | `expandStreams`・Layer 1 PLE の GPU 完結化 | — |
| PR #60 | 2026-12-22 | 179.7 tok/s (`356 ms`) | — | 46.09 tok/s (`21.70 ms`) | 2 waits (1+1) | 全 5 形式 `dp4a` + 融合 Gate/Up/SiLU + GPU タイムスタンプ計測 | [37-dp4a-and-fused-moe.md](learn/37-dp4a-and-fused-moe.md) |
| PR #61 | 2026-12-22 | 220.44 tok/s (`290.3 ms`) | — | 59.19 tok/s (定常 `63.5`) | 2 waits (1+1) | GDN128 レジスタ化・融合 4 カーネル・`VK_KHR_push_descriptor`・`kickPendingWork()` | [38-vulkan-overhead-and-kernel-fusion.md](learn/38-vulkan-overhead-and-kernel-fusion.md) |
| PR #63 | 2026-12-22 | 257.77 tok/s (`248.3 ms`) | 253.11 tok/s (`1011.4 ms`) | 59.55 tok/s (`16.79 ms`) | 2 waits (1+1) | Prefill/Multi-Token 一括間接 MoE・`Q8_0` shuffle・バッチ内 `.storage` 再利用 | [39-batched-indirect-moe-and-scratch-reuse.md](learn/39-batched-indirect-moe-and-scratch-reuse.md) |
| PR #64 | 2026-12-22 | 343.84 tok/s (`186.1 ms`) | 354.74 tok/s (`721.7 ms`) | 59.76 tok/s (`16.73 ms`) | 2 waits (1+1) | `moe_group_tiles` 4 行エキスパートグルーピングタイリング（全 5 形式・決定論化） | [40-grouped-moe-4row-tiling.md](learn/40-grouped-moe-4row-tiling.md) |
| PR #65 | 2026-12-22 | 344.78 tok/s (`185.6 ms`) | — | 59.63 / **Spec `75.02`** | 2 waits (1+1) | マルチ GPU MTP GPU 完結・`argmax_rows`・PLE GPU スナップショット・GDN ゼロコピー | [41-multi-gpu-mtp-speculative-optimization.md](learn/41-multi-gpu-mtp-speculative-optimization.md) |
| PR #66 | 2026-12-22 | 431.17 tok/s (`148.4 ms`) | 514.65 tok/s (`497.4 ms`) | 59.80 tok/s (peak `60.00`) | 2 waits (1+1) | `VK_KHR_cooperative_matrix` 64×64×32 Q8_0/BF16 Prefill GEMM + SM 占有率ゲート | [42-coopmat-q80-bf16-prefill-gemm.md](learn/42-coopmat-q80-bf16-prefill-gemm.md) |
| PR #67 | 2026-12-22 | 438.94 (`f16`: 443.78) | 535.39 (peak 538.25) | 65.69 (`f16` peak 65.99) | 2 waits (1+1) | Subgroup レジスタ常駐 Flash GQA（3.32×）・GPU FP16 KV・FIFO プール＆MoE 4 射影並列化 | [43-subgroup-gqa-fp16-kv-and-barrier-overlap.md](learn/43-subgroup-gqa-fp16-kv-and-barrier-overlap.md) |
| PR #70 | 2026-12-22 | **481.54** (`f16` peak **487.18**) | **753.20** (peak **757.27**) | 64.00 (`f16`: **65.29** / Spec `77.74`) | 2 waits (1+1) | `VK_KHR_cooperative_matrix` 16×64×32 グループ化 MoE K-Quant（`Q4_K`/`Q5_K`/`Q6_K`/`IQ4_XS`・二重 `sB` 融合・レジスタ LUT）・Blackwell Transfer→Compute バリア修正 | [44-coopmat-grouped-moe-kquant-prefill.md](learn/44-coopmat-grouped-moe-kquant-prefill.md) |
| PR #71 | 2026-12-23 | 385.33 *(GPU 1 1522 MHz)* | 562.86 *(GPU 1 1522 MHz)* | 57.70 *(同条件 PR #70 `50.96` 比 +13.2%)* / **Spec `87.85`** (`11.38 ms/tok`) | 2 waits (1+1) | 融合 HC `Up+SigmoidMulMean`（81 バッファ/バリア撤廃）・`vec4` 128-bit & 2-col/warp `Q8_0`・2 段並列 GPU `argmaxRows`＋`forwardLastTokenGreedy`（`970 KB → 4 B`）・ゼロ確保 push-descriptor 記録 | [45-vulkan-decode-hc-fusion-and-q80-optimization.md](learn/45-vulkan-decode-hc-fusion-and-q80-optimization.md) |
| PR #72 | 2026-12-23 | 382.58 *(GPU 1 1522 MHz)* | 599.72 *(GPU 1 1522 MHz)* | 60.04 (avg `59.72`、`16.66 ms/tok`；同条件 PR #71 比 +4.7% avg) | 2 waits (1+1)・GPU 1 `submits=1` | MoE 直接 `Q8_1` 出力 `gate_up_q81_dp4a`（16 ワープ × 2 列）・5 ウェーブ並列 Decode MoE（160 バリア削減）・`AsyncStageHandoffBackend`・`IQ4_XS` レジスタ LUT | [46-vulkan-decode-moe-q81-and-async-stage-handoff.md](learn/46-vulkan-decode-moe-q81-and-async-stage-handoff.md) |
| PR #73 | 2026-12-23 | 424.81 *(GPU 1 1522 MHz・+11.0%)* | 520.67 *(GPU 1 1522 MHz)* | **66.80** (avg **`64.27`**、`14.97 ms/tok`；同条件 PR #72 比 **+11.3% peak / +7.6% avg**、PR #70 比 **+31.1% / -4.65 ms/tok**) | 2 waits (1+1)・GPU 1 `submits=1` | 4 ワープ並列×2 列先発行 `hc_up_sigmoid_mul_mean_q8_0_4warp`＋`scaledSilu` 融合（-81 ディスパッチ）・79 箇所 `hc_stream_inject_rmsnorm` 融合（-79 `rmsnorm`）・2 列 `linear_q8_0_vec1_2col_vec4`（`[260×8192]` -20〜28%）・256 スレッド Subgroup `rmsnorm` | [47-vulkan-decode-non-moe-fusion.md](learn/47-vulkan-decode-non-moe-fusion.md) |
| PR #74 | 2026-12-23 | 428.40 *(GPU 1 1522 MHz)* | 701.25 (avg `666.95`、`365.1 ms`；同条件 PR #73 比 +34.7% peak / +28.1% avg) | 62.10 (`768/16 f16` Split-K 有効: `49.04`) | 2 waits (1+1)・GPU 1 `submits=1` | CoopMat 32×64×32 グループ化 MoE K-Quant（`moe_group_tiles_32` + `*_coopmat32` 全 4 形式・重みレジスタ再利用）・2 段階 Split-K FlashDecoding（`validKeyCount >= 512`・FP32/FP16 KV・Wave32 ゲート） | [48-vulkan-coopmat32-and-splitk-flashdecoding.md](learn/48-vulkan-coopmat32-and-splitk-flashdecoding.md) |
| PR #75 | 2026-12-23 | **446.69** peak (avg `429.51`、`143.3 ms`) | **744.43** peak (avg **`722.94`**、`343.9 ms`；PR #74 比 +8.4% avg) | **63.02** peak (avg `62.62`、`15.87 ms/tok`；GPU 1 `7.41 ms`) | 2 waits (1+1)・GPU 1 `submits=1` | `Qwen4MemoryProfile`＋動的マルチ GPU 層ロードバランス（`20/20 → 22/18`・GPU 0 `10.90 GiB` / GPU 1 `10.81 GiB`・末尾 `lm_head`+`MTP` 考慮・異種/3 枚/iGPU 除外対応） | [49-multi-gpu-dynamic-layer-balancing.md](learn/49-multi-gpu-dynamic-layer-balancing.md) |
| PR #76 | 2026-12-23 | *(PR #75 同等)* | `256`: 702.58 / `768`: **905.01** (+58.6%) / `2048`: **1,173.16** (avg `1,168.77`, OOM 解消) | `1920/16 f16`: 53.37 / `2048/16`: 7.93 | チャンク毎 `kickPendingWork` パイプライン並列 | 長文チャンク Prefill（`chunkSize = 256`・中間チャンク `skipOutputHead`＋マルチ GPU パイプライン重複・O(1) ピーク VRAM・MTP チャンクウォームアップ） | [50-chunked-prefill-and-multi-gpu-pipeline.md](learn/50-chunked-prefill-and-multi-gpu-pipeline.md) |
| **PR #77** | 2026-12-23 | *(PR #75 同等)* | `2048`: 1,033.7 / **`4096`: 1,048.88** (avg **`1,042.03`**) | **`2048/16 f16`: 67.80** (avg `63.87`, **8.55×**) / **`4096/32 f16`: 50.73** (avg `47.82`) | **2 waits (1+1)・長文でも同期増ゼロ** | `DeviceSparseAttentionBackend`＋GPU 完結 Lightning Indexer（増分プーリング＋並列スコア＋4 パス IEEE-754 Radix Top-K＋Bitonic Sort）＋スパース Split-K FlashDecoding（FP32/FP16 KV） | [51-gpu-long-context-sparse-attention.md](learn/51-gpu-long-context-sparse-attention.md) |
| **PR #95（Phase 9-1）** | 2026-12-24 | *(推論経路不変)* | *(推論経路不変)* | **モデルロード `54.72 s → 4.65–6.32 s`（最大 11.7×）**・ヒープ RAM **-32 GiB** | 2× GPU 並列ストリーミング DMA | Win32 真の `MapViewOfFile`（`Data.mappedIfSafe` 32 GiB 全量ヒープコピー解消）・64 MiB 永続ダブルバッファリング転送・マルチ GPU 並列層ロード | [56-win32-mmap-and-parallel-vram-upload.md](learn/56-win32-mmap-and-parallel-vram-upload.md) |
| **PR #96（Phase 9-2）** | 2026-12-24 | 441.48 tok/s (`145.0 ms`) *(フルブースト: `487.7`)* | `256`: **831.91** *(FB: `1,019.3`)* / `2048`: **1,300.86** *(FB: `1,376.4`)* / **`4096`: 1,336.83** *(FB: `1,409.6`)* | **69.19–70.57 tok/s** *(FB: `81.9 tok/s`)* | 2 waits (1+1) | FP32 / Q8_0 32×32 CoopMat（占有率ゲート付き）・1-Warp `rmsnorm_warp`・vec4 `rmsnorm`/`hc_stream_inject_rmsnorm`/`elementwise`・3 KiB `moe_group_tiles_32`（256 vs 512 実測検証） | [57-vulkan-prefill-coopmat32-and-vec4-kernels.md](learn/57-vulkan-prefill-coopmat32-and-vec4-kernels.md) |
| **PR #97（Phase 9-3）** | 2026-12-24 | **507.2–550.3 tok/s** *(フルブースト、PR #96 `487.7` 比 +4〜13%)* | `256`: 1,011.2 / `2048`: 1,325–1,340 / **`4096`: 1,521.1 avg (peak 1,533.1、PR #96 `1,409.6` 比 +7.9〜8.8%)** | **82.10 tok/s** (`12.18 ms/tok`) / `d2048`: **71.78** / `d4096`: **57.5–60.1** | 2 waits (1+1)・Sync/GPU-AV 0 エラー | GQA 8-Head 共有 SMEM タイリング Prefill Attention（`TILE_KV=16`・`uvec4` 128-bit・ローカルメモリスピルゼロ：`gqa_attention_sparse` `426.9 → 168.5 ms` **2.53×**・`gqa_attention` `170.7 → ~60 ms` **~2.8×**）＋真の 128-bit `vec4[]` SSBO 化（RMSNorm・HC Inject・Elementwise）＋Blackwell CoopMat2 / `BN=128` 実測検証 | [58-gqa8-shared-smem-attention-and-vec4-ssbo.md](learn/58-gqa8-shared-smem-attention-and-vec4-ssbo.md) |
| **PR #98（Phase 9-4）** | 2026-12-24 | 482.4–493.0 tok/s *(フルブースト)* | **`256`: 1,206.8 (+19.3%) / `2048`: 1,707.7 (+28.4%) / `4096`: 1,745.7–1,766.5 tok/s (+16.1%、`2,318.8 ms`)** | **`tg64`: 82.12–82.24 tok/s (`12.16 ms/tok`) / `d4096`: 75.86–76.45 tok/s (`13.08 ms/tok`, +27.2%)** | 2 waits (1+1)・Sync Validation 0 エラー・Decode `rawFree=0` | `indexer_score_groups_vec4`（128-bit 1-warp/group）・Subgroup `indexer_select_groups`（45→15 バリア）・GQA-8 共有 SMEM Split-K（Dense/Sparse）・永続スクラッチ再利用・マルチ GPU 非同期チャンク Prefill ハンドオフ・3 層バッファプール（`.state` 除外＋Tiny/Medium/Large 分離）＆再利用バッファ `COMPUTE->TRANSFER` バリア修正 | [59-vulkan-sparse-decode-gqa8-splitk-and-async-prefill.md](learn/59-vulkan-sparse-decode-gqa8-splitk-and-async-prefill.md) |
| **PR #99（Phase 9-5）** | 2026-12-24 | 510.8 tok/s *(フルブースト)* | `4096`: **1,730.8–1,775.0 tok/s** (`2,307.5 ms`) | **`tg64`: 83.70–83.78 tok/s (`11.94 ms/tok`, +1.9%) / `d4096`: 76.10–77.94 tok/s (`12.83 ms/tok`, +2.0%)** | 2 waits (1+1)・-160 ディスパッチ・-40 バリア/tok | Shared Expert 融合 `linear_q8_0_gate_up_silu_vec4`（40 層計 `0.18 ms`, 3.1×・Wave 2 `sharedDownProj` 並列化）＋MoE 融合 `linear_<fmt>_moe_down_reduce_dp4a`（全 4 形式・2 列同時先発行・`sigmoidScaleRows`+`moe_reduce_weighted_id`+64 KiB 往復撤廃・4 ウェーブ化） | [60-vulkan-decode-moe-down-reduce-and-shared-gate-up-fusion.md](learn/60-vulkan-decode-moe-down-reduce-and-shared-gate-up-fusion.md) |
| **PR #113（Phase 11-1）** | 2026-12-25 | **523.4 tok/s** (`122.3 ms`, +2.5%) | `256`: **1,232.3** / `2048`: **1,892.8–1,895.4 (+11.0%)** / **`4096`: 1,982.9–1,990.2 tok/s (+12.1%, 対 `llama.cpp` 96.1%)** | **`tg64`: 83.84 tok/s (`11.93 ms/tok`) / `d4096`: 78.09 tok/s (`12.80 ms/tok`, 97.1%)** | 2 waits (1+1)・-40 `moe_group_tiles`/chunk | `Q4_K`/`Q5_K` MoE CoopMat の真の 128-bit `uvec4` ロード化（`LDG.E.128`）・重みデクォンタイズ `clamp` 削減・`forwardIndirectMoERoutedPrefill` による `tilesBuf` 共有（Blackwell SMEM 二重バッファ・直接 `coopMatStore` は実測不採用） | [64-prefill-coopmat-uvec4-and-tile-sharing.md](learn/64-prefill-coopmat-uvec4-and-tile-sharing.md) |
| **PR #115（Phase 11-3）** | 2026-12-25 | *(2.3K–2.8K tok 切替 TTFT)* **`radix_ram_hit`: `172 ms` (11.8–15.1×)** | *(再起動後)* **`disk_hit`: `516 ms` (3.78×, 出力完全一致)** | *(通常推論経路不変)* | 4 階層キャッシュ（RAM / Disk） | マルチセッション圧縮 Radix Tree＋ディスク永続 Prompt Caching（`Qwen4FullPrefixSnapshot`・`PromptCacheDiskStore` `~/.amatsubame/prompt-cache/`・FNV-1a 検証・非同期永続化） | [66-radix-tree-and-disk-prompt-cache.md](learn/66-radix-tree-and-disk-prompt-cache.md) |
| **PR #116（Phase 11-4）** | 2026-12-25 | 514.0 tok/s (`124.5 ms`) | `256`: 1,179.7 (+1.9%) / **`2048`: 1,935.6 tok/s (`1,058.1 ms`, +2.9%)** | **MTP `draft=3`: `130.94 tok/s` (`26.73 ms/verify`, +12.2%) / `draft=2`: `119.58 tok/s` (+8.4%) / `pp256 draft=3`: `34.51 ms/verify` (-12.7%) / 1× 16 GB `draft=3`: `81.46 tok/s` (+5.3%)** | 2 waits (1+1)・-180 GDN 発火・-376 `quantize_q8_1`・-40 `moe_group_tiles`/verify | `HyperConnection` `[260×8192]` 結合＋`split_columns` 全 `seqLen` 統合（1-WG `[4×8192]` 滞留 `-3.65 ms` 解消）・`linear_q8_0_vec1_2col_vec4_r4`・`linear_q8_0` `subgroupShuffle`＋`rows=2..7` `dp4a` 回避・1 ディスパッチ多ステップ `gated_deltanet_step_snap`＋O(1) ロールバック・`kv_cache_append_vec4`・`seq=2..15` `tilesBuf` 共有 | [67-mtp-verify-batch-optimization.md](learn/67-mtp-verify-batch-optimization.md) |
| **PR #118（Phase 12-1）** | 2026-12-25 | *(実用 `serve` `temp=0.6` TTFT)* **`16–32 ms` (キャッシュヒット) / `203 ms` (コールド)** | *(bench 回帰なし)* | **実用 `serve`（`temp=0.6, top_k=20, top_p=0.95`）: `22.44 → 77.44–78.93 tok/s`（`12.67–12.91 ms/tok`、3.52×・Greedy `77.44 tok/s` 完全同等!!） / `top_k=0`: `70.09` / `top_k=200` CPU 部分選択: `74.57 tok/s`** | **転送 `993 KB → 168 B`（1/5,912）・2 waits 維持** | 2 段階並列 GPU Top-K + Online Safe-Softmax（`topk_rows_stage1`/`stage2`・IEEE-754 順序保存 4 パス Radix Top-K・単一パック転送）・`top_k == 0` `coversFilterBounds` 自動高速経路・CPU $O(V)$ 部分選択化・`Qwen4Model.forwardLastTokenSampled`・`InferenceEngine` 統合 | [68-gpu-topk-sampling.md](learn/68-gpu-topk-sampling.md) |
| **PR #119（Phase 12-2）** | 2026-12-25 | *(ライブ切替・再ロード不要・Prompt Cache 連携)* | *(bench MTP `d=3`: `130.69 tok/s` 回帰なし)* | **実用 `serve` コード生成 MTP `d=2/3`: Greedy `100.76–102.78 tok/s` (`9.73 ms/tok`, +52.6%・160 tok 完全一致) / `temp=0.6` `96.89–98.82 tok/s` (`10.12 ms/tok`, +26.2%・Phase 12 前比 4.40×!!)** | **疎 Leviathan 転送 `6.95 MB → 1.18 KB` / step** | `Qwen4MTPModule` GPU `topKRows` 化・`SpeculativeVerifier.verifySparse`（密分布版ビット完全一致）・`Qwen4SpeculativeSession`（マルチターン live MTP KV 引継・途中停止 O(1) 巻き戻し）・`Qwen4ChatEngine` / `serve --speculative` / Studio ライブ切替接続 | [69-server-mtp-speculative-streaming.md](learn/69-server-mtp-speculative-streaming.md) |
| **PR #124（Phase 13-1）** | 2026-12-25 | **524.6 tok/s** (`122.0 ms`) | **`256`: 1,247.2–1,247.9 (`205.1 ms`) / `2048`: 1,948.4–1,951.8 (`1,049.3 ms`) / `4096`: 2,046.1–2,057.4 tok/s (`1,990.8 ms`, +3.4%・対 `llama.cpp` 99.4%!!)**；**1× 16 GB**: `pp256` **555.1** (3.31×) / `pp2048` **588.7** | **`tg64`: 82.06 tok/s / MTP `d=3`: 127.34–129.16 tok/s (`7.74 ms/tok`, GPU `seq=4` `26.73 → 25.10 ms` [-6.1%]) / 1× 16 GB MTP `d=3`: 81.73 tok/s** | **2 waits (1+1)・-55 Attn ディスパッチ・-22 `positions` DMA・追加 VRAM 0 B** | `WeightLoader.tryLoadConcatenatedMatrices`（追加 VRAM 0 B 結合）・`SparseAttention` `[9216×2048]` 結合＋`attn_qkv_split_norm_rope`（`subgroupAdd`＋`shared` キャッシュ 1 ディスパッチ統合）・`GDN` `inProjBAFused` 全 `seqLen`＋`inProjQKVZFused` `seqLen <= 16` 融合（A/B 実測で Prefill コピー回避）・128-bit `split_columns_vec4` | [70-fused-gdn-attn-projections-and-rope.md](learn/70-fused-gdn-attn-projections-and-rope.md) |
| **PR #125（Phase 13-2）** | 2026-12-25 | **525.2–527.2 tok/s** *(`q8` KV)* | **`q8` KV `pp2048`: 1,878.8 / `pp4096`: 1,974.6–1,976.1 tok/s**（**KV VRAM `105.79 → 68.01 MiB`** [-35.7% 全体 / **-46.9% KV 本体** / 旧バグ FP32 比 -63.5%]） | **`q8` KV: `tg64`: 82.10 tok/s (`12.18 ms`, `f16` 同等) / `d4096 tg32`: 75.84 tok/s (`f16` `73.37` 比 +3.4%!! 32 tok 一致) / `MTP d=3`: 128.42 tok/s / 1× 16 GB `d2048 tg16`: 45.10 tok/s (`f16` 比 +2.1%!!)** | **2 waits (1+1)・GQA-8 SMEM `16 → 8.7 KiB`・KV `LDG.E.128` 47% 削減** | `--kv-precision q8` のサイレント FP32 確保バグ修正・16B アライン単一バッファ `Q8KVBlockLayout`（272 B/head）・`kv_cache_append_q8`・GQA/Split-K/Sparse 全 8 Attention カーネル Q8_0 展開・短文 8 要素/レーンコアレス最適化・`PromptCacheDiskStore` `.int8` 永続化 | [71-gpu-q8-kv-cache.md](learn/71-gpu-q8-kv-cache.md) |
| **PR #126（Phase 13-3）** | 2026-12-25 | *(実用 `serve` `MTP d=2`)* `16–32 ms` *(Prompt Cache Hit)* | *(bench 既定経路不変・オーバーヘッド 0)* | **実用 `serve` `MTP d=2` (`temp=0.7`, 160 tok): `penalty=OFF` `90.86 tok/s` → `presence=1.5` `95.10 tok/s` / 3 種全有効 `88.48 tok/s`（GPU Top-K / MTP 経路無劣化!!）** | **疎ペア $8U$ B 転送のみ・全語彙 DL 0・MTP バッチ 1 ディスパッチ厳密整合** | `apply_logit_penalties.comp`（$O(U)$ 疎ペア＋MTP 行別ドラフト加算）・`Sampler`/`Qwen4Model`/`Qwen4MTP`/`Qwen4SpeculativeSession` 接続・OpenAI Chat/Responses API・`AppSettings` 後方互換・Studio UI 3 項目＋非思考プリセット `presence_penalty=1.5` | [72-gpu-repetition-penalties.md](learn/72-gpu-repetition-penalties.md) |
| **PR #128（Phase 13-4）** | 2026-12-25 | **マルチモーダル E2E TTFT（Release `serve`・ViT+LLM 合算）: `512px` `297.0 ms` / `768px` `468–469 ms`!!** | **実機 `mmproj-F16.gguf`（27 層 ViT）単体: `512px` `99.0 ms` / `768px` `336.8 ms` / `1024px` `772.9 ms` / `1536px` `3,343.1 ms`**（CPU `128px` `80.7s` 比 ~400×+・`cosSim=0.999997`） | *(画像付き生成 `serve`)* `60.6–82.7 tok/s`（テキスト推論経路無劣化） | **Vision PCIe 往復 `111 回 → 1 回`・3 ブロック毎 `kickPendingWork()` で 1536px でも WDDM TDR 0** | `layernorm_bias` / `bias_gelu_add` / `vision_rope_2d` / `vision_bidirectional_attn` + Tensor Core 版 `vision_bidirectional_attn_coopmat`（FlashAttn-2）・`linear_f16_coopmat` 4-warp `64×64×32` 刷新（`784 → 86 ms`, 9.1×）・`Qwen4VisionEncoder` 100% デバイス常駐化 | [73-gpu-vision-encoder.md](learn/73-gpu-vision-encoder.md) |
| **PR #135（Phase 14-3）** | 2026-12-25 | *(CLI 既定自動 2× GPU・`load_ms` `4.16–4.25 s`)* | **`q8` KV `pp2048`: 1,869.6 tok/s / `pp4096`: 1,980.4 tok/s**（`f16` `pp2048`: `1,890.8 tok/s`；KV VRAM `54.11 → 34.78 MiB`） | **`q8` KV `d2048 tg64`: 80.59 tok/s (`12.41 ms/tok`、`f16` `80.06` 超過!!) / `d4096 tg64`: 78.07 tok/s (`12.81 ms/tok`)** | **2× GPU `vkMergePipelineCaches` 統合永続化・Wave32 `requiredSubgroupSize=32`・Split-K Q8 `vec4` 2 反復化** | `VulkanPipelineCache` の `vkMergePipelineCaches` による同一マルチ GPU 間マージ保存・初回ターン後自動永続化・古い `.tmp` 掃除、`loadKQ8Vec4`/`loadVQ8Vec4`（`gqa_attention_*splitk_stage1` 2 反復化）、Vulkan 1.3 `subgroupSizeControl` による Wave32 明示固定 | [75-phase14-stability-and-cross-platform-polish.md](learn/75-phase14-stability-and-cross-platform-polish.md) |
| **PR #140（Phase 15-3）** | 2026-12-26 | **Studio マルチターン Text Turn 2 TTFT: `1,110 → 109.0 ms`（10.2× 高速・`294/294` tok `100%` `live_exact`）** | **Studio `768×768` Vision Turn 2 TTFT: `781.0 → 125.0 ms`（6.25× 高速・`677/677` tok `100%` `live_exact`・ViT 再実行 0）** | *(Vision 後の異セッション Text 復帰)* **`radix_ram_hit` `235–296 ms`（`1,143/1,143` tok 再利用）** | **スナップショット同期 `61–91 → 2–4 waits`（`downloadBatch` 64 MiB 一括ステージング回収）** | `AssistantTurnTokenCache`（生成トークン ID 列記憶による BPE 再トークナイズ揺れ完全解消）・長文 Decode ストライドチェックポイント・`VisionInputCache`＋128-bit 負 `Int32` 仮想画像ハッシュ `cacheKeyTokens`（`promptCache.invalidate()` 撤廃・別画像誤ヒット 0）・`VulkanDevice.downloadBatch` | [76-phase15-prompt-cache-and-kernel-polish.md](learn/76-phase15-prompt-cache-and-kernel-polish.md) |
| **PR #141（Phase 15-4）** | 2026-12-26 | **1× 16 GB `pp64`: `501.0–516.6 tok/s` (+76.7%, `llama.cpp` 比 9.08×)** | **1× 16 GB `pp256`: `903.8` (+66.9%, 5.39×) / `pp2048`: `976.3 tok/s` (+66.1%, 2.86×)** | **1× 16 GB `tg64`: `57.02` (`q8`: `57.32`, 121.2%) / `d2048 tg16`: `50.40` (140.8%) / `MTP d=3`: `82.81`；2× GPU `MTP d=3`: `128.60 tok/s`** | **オフロード層の `gather`/`quantize_q8_1`/`scatter` 一掃・Router 先行で Shared+Slab を CPU AVX2 と完全重複** | `!isIndirect` K-Quant `rows = 1..3` `dp4a` 解放（`outFeatures >= 512`）・256 MiB アリーナ単位の間接スラブバッチ MoE（Decode `forwardOffloadedMoEDecode` & Prefill `dispatchResidentArenaPrefillBatches` CoopMat）・オフロード層 Router 先行ディスパッチ | [77-single-gpu-slab-moe-and-kquant-dp4a.md](learn/77-single-gpu-slab-moe-and-kquant-dp4a.md) |
| **PR #142（Phase 15-5）** | 2026-12-26 | **2× GPU `pp64`: `607.5–623.2 tok/s` (`102.7 ms`, +18.8%)；1× 16 GB `pp64`: `555.1 tok/s` (9.76×)** | **2× GPU `pp256`: `1,262.2` / `pp2048`: `1,980.7` / `pp4096`: `2,018.7 tok/s`** | **2× GPU 中距離 `d256 tg64`: `64.25 → 85.68 tok/s` (`11.67 ms`, +33.4%!!) / `d2048 tg64`: `80.44` / `MTP d=3`: `130.83` (`q8`: `129.32`)；1× 16 GB `d256`: `50.77 tok/s` (+14.3%)** | **-80 `scaledSilu`・-180 MTP `Conv1D`・-10 `sigmoid` 発火・GPU 常駐量子化 `embed_tokens` でホスト展開/PCIe ゼロ** | 中距離（`d >= 128`）GQA-8 Split-K・`split_columns_vec4` `scaledSilu` 融合・`sigmoidMul` 融合・MTP `causal_conv1d_silu_snap`・GDN `QKVZ+BA` 結合・全 6 形式 GPU `quantizedEmbeddingLookup`・短文早期 `kick`＋並列ゼロ確保 PLE gather | [78-prefill-mtp-and-attention-fusions.md](learn/78-prefill-mtp-and-attention-fusions.md) |
| **PR #143（Phase 16-1）** | 2026-12-26 | **MTP 投機 `d=2` `serve` TTFT: Text Turn 1 `672 → 204 ms` (3.29×) / Turn 2 `live_exact` `204 → 94 ms` (2.17×) / 分岐 `78 ms` / 再試行 `31 ms`** | **通常 `serve` TTFT: Text Turn 2 `109 → 78 ms` (-28.4%) / 分岐 `62 ms` / 再試行 `16 ms`；`768px` Vision Turn 2: 通常 `125 → 63 ms` (1.98×)・MTP `390 → 78 ms` (5.00×!!)** | **実用 `serve` `f16` KV: 通常 `76.4–77.4 tok/s`・MTP `d=2` `82.7–99.4 tok/s`（`commit()` 除外で純粋 Decode 計測化）** | **TTFT 区間内の `downloadBatch`（`65.9 MiB`×1–2）完全ゼロ化・全 SSE 送出後にリーフ状態と単一バッチ統合回収** | `DeltaNetDeviceStateBox`/`PLEDeviceStateBox` 再利用プール付き `captureDeferredCheckpoint`（`pruneDeferredCheckpoints` で MTP 棄却ロールバック整合）・`captureFullSnapshotAndDeferredCheckpoints`・投機 Prefill 中間チャンク `AsyncStageHandoffBackend` 解放・Vision マルチターン MTP ライブ KV 引き継ぎ | [79-deferred-device-checkpoints-ttft.md](learn/79-deferred-device-checkpoints-ttft.md) |
| **PR #144（Phase 16-2）** | 2026-12-26 | *(固定 `bench` `d=3` `131.26 tok/s` 無劣化維持)* | **`bench --adaptive-draft d=3`: `130.97 tok/s`（`44/44 = 100.0%` 受諾・無駄棄却 0・ビット一致）** | **実用 `serve` Adaptive MTP: Greedy `<think>` `66.86 → 84.00 tok/s` (+25.6%) / 日本語 `<think>` `temp=0.6` `58.6–68.1 → 74.6–75.2 tok/s` / Swift コード `temp=0.6` `d=2`: `101.73`・`d=3`: `113.09 tok/s`（Python Greedy `108.24 tok/s`）** | **$K=0$ 時は GPU 1 MTP KV 同期（`~0.35 ms`）を GPU 0 前半層裏へ先行投入して `0 ms` 隠蔽** | `AdaptiveDraftController`（深度別条件付き受諾率 EMA・$E(K)/(1.13+0.33K)$ 最大化・4 ステップ周期プローブ・`</think>` 即時ウェイクアップ）・全語彙 Safe-Softmax Top-1 確信度によるドラフト早期打ち切り・CLI `--adaptive-draft` | [80-adaptive-mtp-draft-length.md](learn/80-adaptive-mtp-draft-length.md) |
| **PR #145（Phase 16-3）** | 2026-12-26 | **2× GPU `pp64`: `660.03 tok/s` peak (`96.97 ms`, +5.9%・100 ms 切り)** | **2× GPU `pp256`: `1,361.2–1,374.7` (+8.9%) / `pp2048`: `2,171.0–2,187.0` (+10.4%, `llama.cpp` 比 94.5%!!) / `pp4096`: `2,190.4 tok/s` (`1,869.9 ms`, 105.8% 逆転!!)；1× 16 GB `pp256`: `912.0` / `pp2048`: `990.7 tok/s`** | **2× GPU `tg64`: `80.55` / `d256`: `84.31`；1× 16 GB `tg64`: `57.08 tok/s`（回帰ゼロ）** | **初回 Prefill `uploadKB`: `74,849 → 10,241 KB` (-86.3%)・GPU 1 `submits=1, waits=1`・`quantize_q8_1` 30→0 回・RSS `-79 MiB`** | `GatedDeltaNetState`/`PLEState` 遅延ゼロ保持・`ComputeBackend.clearBuffer`/`vkCmdFillBuffer`（65.9 MiB ゼロ PCIe 転送＆16 MiB ステージング溢れ停止撤廃）・単一チャンク先行 `kickPendingWork()`・`rows >= 128` 細長高 `K` `Q8_0` `CoopMat32` 解放 | [81-zero-upload-state-init-and-prefill-pipeline.md](learn/81-zero-upload-state-init-and-prefill-pipeline.md) |
| **PR #146（Phase 16-4）** | 2026-12-26 | **2× GPU `pp64`: `670.1–672.1 tok/s` (`95.2 ms`, 対 `llama.cpp` 86.3%)** | **2× GPU `pp256`: `1,429.1–1,436.5` (`178.2 ms`, Phase 15 比 +13.8%) / `pp2048`: `2,260.9–2,261.6` (`905.5 ms`, 対 `llama.cpp` 97.8%!!) / `pp4096`: `2,280.6 tok/s` (`1,796.1 ms`, 110.1% 大幅逆転!!)；1× 16 GB `pp256`: `934.7` (5.57×) / `pp2048`: `1,028.6 tok/s` (3.01×!!)** | **2× GPU `d256 tg64`: `85.90` / `d2048`: `80.28` / `MTP d=3 adaptive`: `130.37`；1× 16 GB `d2048`: `50.93 tok/s` (142.3%)** | **-40 一時バッファ/chunk・全 `Q8_0` CoopMat `LDG.E.128` 化・2 ウェーブ（64 WG）飽和で `pp256` GPU 合計 `-9.7 ms`/chunk** | `64×32` `linear_q8_0_coopmat32_m64`（2 ウェーブ 64 WG 閾値）・全 `Q8_0` CoopMat 入力 `vec4` ロード化・`gather_scatter_rows_vec4`＋Shared Expert インプレース `sigmoidScaleRows`・`AMATSUBAME_GPU_TIMING=1` `ALL_COMMANDS`+`TOP_OF_PIPE` 分離 | [82-coopmat-64x32-vec4-rowscale-and-occupancy.md](learn/82-coopmat-64x32-vec4-rowscale-and-occupancy.md) |
| **PR #155（Phase 18-1）** | 2026-12-27 | **2× GPU `linear_f32_coopmat[256×2048]`: `2.16 ms → < 0.7 ms`（約 3× 短縮・Top 12 消滅）** | **2× GPU `pp256`: `1,406–1,414`（GPU 合計 `-1.81 ms`） / `pp2048`: `2,248–2,262 tok/s` (`905.3 ms`)** | **2× GPU `d=64 tg64`: `77.22 → 86.00–86.33 tok/s` (`11.58–11.63 ms/tok`, +11.8%・`llama.cpp` 超過!!) / `q8`: `85.35–85.92` / `d=256`: `85.27–85.69 tok/s`** | **短距離 `gqa_attention` `0.86 → < 0.25 ms`・Router 64〜128 WG 飽和＋決定論的 Split-K** | 短距離 Decode（`validKeyCount >= 32`）への GQA-8 Split-K 閾値引き下げ（`TILE_KV=16` 整合分割数・FP16/Q8_0 両対応）＋`linear_f32_coopmat` `64×32` タイル（32-lane 128B コアレス維持・`matB` 2× 再利用）・Z 軸 Split-K・決定論的 `reduce_splitk_f32`・直接 `coopMatStore` | [86-short-range-splitk-and-f32-router-coopmat.md](learn/86-short-range-splitk-and-f32-router-coopmat.md) |
| **PR #156（Phase 18-2）** | 2026-12-27 | **2× GPU `pp64`: `119.6–123.1 → 106.9–112.8 ms`（`-12.8 ms`, +12.0%）** | **2× GPU `pp256`: `178.9 ms` (`1,430.9 tok/s`) / `pp2048`: `905.3 → 888.7 ms`（`2,304.6 tok/s`, `-16.6 ms`・対 `llama.cpp` 99.6%!!）** | **2× GPU `d=64 tg64`: `86.28 tok/s` (`11.59 ms/tok`) / `d=2048 tg16`: `77.36 tok/s`** | **初回 Prefill `.state` `vkAllocateMemory`: 90+ 回 → 1〜2 回（再利用時 0 回）・`gdn=1.3 ms / attn=0.3 ms`** | `.state` 専用 VRAM スラブ・サブアロケータ（`StateArenaFreeList` Best-Fit＋隣接結合・64 MiB スラブ）＋完全一致状態バッファプール（KV 倍増時自動フラッシュ＆結合・二重 `vkMapMemory` 回避） | [87-state-buffer-pooling-and-suballocation.md](learn/87-state-buffer-pooling-and-suballocation.md) |
| **Phase 19-1（PR #159）** | 2026-12-27 | **1× GPU `UD-IQ2_M` `pp64`: `407.1 → 560.2 tok/s`（+37.6%）** | **1× GPU `UD-IQ2_M` `pp256`: `611.7 → 1,401.3 tok/s`（2.29×!!） / `pp2048`: `623.0 → 1,472.1 tok/s`（`1,391.2 ms`, 2.36×!!・出力完全一致）**；2× `UD-Q4_K_M` 回帰 0（`pp2048`: `2,299.8`） | **1× GPU `UD-IQ2_M` `tg64`: `81.59` (`d=256`: `82.13`) / `d=2048`: `75.76 tok/s`** | **Dense K-Quant の `quantize_q8_1` 撤廃・`uvec4`/`vec4` `LDG.E.128` 128-bit ロード** | 非 MoE Dense `Q4_K` / `Q5_K` / `Q6_K` 向け `64×64` & `64×32` Tensor Core CoopMat GEMM（`linear_kquant_coopmat.comp`・2 ウェーブ占有率ゲート） | [88-dense-kquant-coopmat-gemm.md](learn/88-dense-kquant-coopmat-gemm.md) |
| **Phase 20-1（PR #165）** | 2026-12-27 | **2× GPU `pp64`: `110.5 → 80.26 ms` (`797.4 tok/s`, +37.7%・`llama.cpp` 102.4% 逆転!!)** | **2× GPU `pp256`: `179.8 → 166.6 ms` (`1,536.9 tok/s`, +8.0%) / `pp2048`: `892.9 → 847.2 ms` (`2,417.3 tok/s`, +5.4%・`llama.cpp` 104.5% 逆転!!)**；**1× 16 GB `pp256`: `957.9 tok/s` (5.71×)** | **2× GPU `tg64`: `84.1–85.3 tok/s`（Decode 経路不変）** | **`[260×8192]` `15.42 → 7.07 ms`（2.18× 短縮）・`pp64` `quantize_q8_1` 110→0 回・直接 `coopMatStore`** | `linear_q8_0_coopmat32`（`32×32` & `64×32`）への Z 軸 Split-K（2/4/8 分割＋`reduce_splitk_f32`）＆4 要素アライン直接 `coopMatStore` 導入（汎用 `VK_KHR_cooperative_matrix`） | [94-q80-coopmat-splitk.md](learn/94-q80-coopmat-splitk.md) |
| **Phase 20-2（PR #166）** | 2026-12-27 | *(100% ビット一致・`UD-IQ2_M` `pp256`: **`1,633.5`**, +16.6%)* | **2× GPU `pp256`: `166.6 → 151.1 ms` (`1,694.5 tok/s`, +10.3%) / `pp2048`: `847.2 → 744.0 ms` (`2,752.6 tok/s`, +13.9%・`llama.cpp` 比 119.0%!!) / `pp4096`: `1,639.3 ms` (`2,498.6 tok/s`, 120.7%!!)**；**1× 16 GB `pp256`: `1,003.3` (5.98×)**；**1× `UD-IQ2_M` `pp2048`: `1,686.2 tok/s` (+14.5%)** | **2× GPU `tg64`: `85.10 tok/s`（Decode 経路不変）** | **GPU 0 `pp256` 合計 `94.9 → 79.1 ms`・`iq4_xs` `-25.4%`・`q5_k down` `-28.1〜32.2%`** | `linear_moe_kquant_coopmat.comp` 全 11 形式の入力 `X` 128-bit `vec4` ロード化（4→1 命令）＋`IQ4_XS` 64-bit `uvec2` 非重複ロード（4→1 ロード）＆共有メモリ `sIQ4Lut[16]` 化 | [95-moe-coopmat-vec4-and-iq4xs.md](learn/95-moe-coopmat-vec4-and-iq4xs.md) |
| **Phase 20-3（PR #167）** | 2026-12-27 | *(100% ビット一致・`pp64`: `96.1 ms`)* | **2× GPU `pp256`: `151.1 → 142.6 ms` (`1,795.2 tok/s`, +5.9%・`llama.cpp` 比 94.7%!!) / `pp2048`: `744.0 → 702.3 ms` (`2,916.2 tok/s`, +5.9%・126.1%!!) / `pp4096`: `1,639.3 → 1,407.2 ms` (`2,910.7 tok/s`, +16.5%・140.6%!!)** | **2× GPU `tg64`: `84.4 tok/s` / `d2048`: `78.3` / `d4096`: `77.0 tok/s`（100% 一致）** | **`causal_conv1d_silu` Top 12 消滅（グローバル読込 8→1 回）・`gated_deltanet_step` barrier 6→2.75 回/tok** | `causal_conv1d_silu.comp` の `kernelSize=4, histLen=3` 明示レジスタ・スライディングウィンドウ化（通常＋MTP スナップショット両対応）＋`gated_deltanet_step.comp` の 4 トークン先読み L2 正規化・共有 `decay/beta`・二重バッファ化 | [96-gated-deltanet-prefill-optimization.md](learn/96-gated-deltanet-prefill-optimization.md) |
| **Phase 20-4（PR #168）** | 2026-12-27 | *(既存 301 `.spv` 変更 0・`UD-Q4_K_M` 回帰 0)* | **FP4 MoE Prefill CoopMat16/32 & Streamed MiniBatch 接続（新規 12 SPIR-V、計 313 本）** | **FP4 Decode 4-Wave 融合 MoE（`gate_up_q81_dp4a`＋`down_reduce_dp4a`）・既存経路回帰 0** | **Decode FP32 中間バッファ 2 本＋バリア 2 回撤廃・非 Blackwell / 既存量子化影響 0** | `MXFP4`（type 39）/ `NVFP4`（type 40）向け Decode 融合 MoE（Q8_1 直接出力＆Down+Shared+Reduce 1 発完結）＋Prefill CoopMat16/32（RTX 5060 Ti Validation Layer 有効で全経路数値一致確認） | [97-fp4-fused-moe-decode.md](learn/97-fp4-fused-moe-decode.md) |
| **Phase 21-1（PR #170）** | 2026-12-28 | **2× GPU `pp64`: `77.35 ms` (`827.4 tok/s`, `llama.cpp` 106.3%!!)** | **2× GPU `pp256`: `141.3 ms` (`1,811.5 tok/s`, 95.5%) / `pp2048`: `700.4 ms` (`2,924.0 tok/s`, 126.4%)** | **2× GPU `tg64`: `87.35–87.39 tok/s` (`11.44 ms/tok`, +1.63 tok/s・103.2%!!) / `MTP d=3`: `140.32–140.67 tok/s` (`7.11 ms/tok`, +9.7 tok/s・140 tok/s 突破!!)** | **`moe_topk` Top 12 消滅（`0.51 → < 0.08 ms`・barrier 90→0 回/層）・`linear_f32_vec4_dual` `0.56 → 0.39 ms`（-40 ディスパッチ/tok）** | Wave32 1 ワープ・バリア 0 `moe_topk_warp.comp` ＋ 4 ワープ/列 128-bit `linear_f32_vec4.comp`（MTP 4 行重み共有）＋ Decode Wave 1 `routerGate + sharedExpertGate` 融合 `linear_f32_vec4_dual` | [98-fast-moe-router-and-warp-topk.md](learn/98-fast-moe-router-and-warp-topk.md) |
| **Phase 21-2/3（PR #171）** | 2026-12-28 | **1× `UD-IQ2_M` `pp256`: `1,633.5 → 1,673.7 tok/s` (+2.5%)** | **1× `UD-IQ2_M` `pp2048`: `1,686.2 → 1,771.2 tok/s` (`1,156.3 ms`, +5.0%・`-58 ms`!!)**；**2× `UD-Q4_K_M` `pp4096`: `1,398.75 ms` (`2,928.3 tok/s`, 1.40 s 切り・141.4%!!)** | *(Phase 21-2 A/B 実測で既存 `Q8_0` 256-thread / `hc_up` 2-col / `kickOffset=4` の最適性を実証・Decode 回帰 0)* | **`pp256` GPU 合計 `-3.25 ms`（GPU 0 `78.08→77.07 ms`・GPU 1 `64.32→62.08 ms`）・`moe_group_tiles_16` SMEM `15→3 KiB`・空タイル WG 0** | MoE Prefill CoopMat の `vkCmdDispatchIndirect` 化（`tiles[1..6]` ゼロ追加バッファ＋選択的 `DRAW_INDIRECT_BIT` バリア）＋`moe_group_tiles_16` 直接スキャッタ化（2,048 スロット上限撤廃）＋Phase 21-2 Decode A/B 実証記録 | [99-moe-coopmat-indirect-dispatch-and-decode-ab.md](learn/99-moe-coopmat-indirect-dispatch-and-decode-ab.md) |
| **Phase 21-4（PR #172）** | 2026-12-28 | **2× GPU `pp256`: `141.54 ms` (`1,808.7 tok/s`, 95.4%)** | **2× GPU `pp2048`: `704.6 → 653.05 ms` (`3,136.1 tok/s`, +7.9%・3,100 tok/s 突破・`llama.cpp` 比 135.6%!!) / `pp4096`: `1,409.7 ms` (`2,905.6 tok/s`, 140.3%!!)** | **2× GPU `tg64`: `87.48 tok/s` (`11.43 ms/tok`, 過去最高・103.3%!!) / `MTP d=3`: `139.1–140.7 tok/s`（64/64 一致）** | **GPU 0/1 Prefill 不均衡 `24.1% → 1.8%`（`77.07/62.08 → 70.42/69.15 ms`）・`hc_stream_inject` WG/バリア/`blockOut` 読込 1/4 化** | 同クラスマルチ GPU の Prefill 計算量均等配置（`22/18 → 20/20`・VRAM 上限厳守＆異種 GPU 従来維持）＋Prefill 専用 4 ストリーム融合 `hc_stream_inject_rmsnorm_vec4_ms4` | [100-prefill-pipeline-balance-and-hc-inject.md](learn/100-prefill-pipeline-balance-and-hc-inject.md) |
| **Phase 22-1（PR #173）** | 2026-12-28 | **Dense Attention（`pp2560`, 40 回）: `41.40 → 15.09 ms` / GPU（`2.74×` 高速化!!）** | **2× `UD-Q4_K_M` `pp2048`: `653.1 → 628.49 ms` (`3,258.6 tok/s`, +3.9%・`llama.cpp` 比 140.9%!!)**；**1× `UD-IQ2_M` `pp2048`: `1,156.3 → 1,107.6 ms` (`1,849.0 tok/s`, +4.4%!!)** | *(短文 `pp64` / `pp256`・Decode 経路は不変、回帰 0)* | **総 SMEM `25.6 KiB < 32 KiB`・スピル 0・32 キーあたり 3 バリア・Sparse Attention `21.6 → 18.8 ms`** | Split-D 4-Warp `VK_KHR_cooperative_matrix` FlashAttention-2（`gqa_attention_gqa8_coopmat.comp`・Dense/Sparse × FP16/Q8_0 全 4 変種・`totalKVLen > 256` ゲート） | [101-coopmat-flash-attention-prefill.md](learn/101-coopmat-flash-attention-prefill.md) |
| **Phase 22-2（PR #174）** | 2026-12-28 | **2× `pp256` GPU 合計: `-2.45 ms`（GPU 0 `69.36 ms`・GPU 1 `67.76 ms`）** | **2× `UD-Q4_K_M` `pp2048`: `628.5 → 610.99 ms` (`3,351.9 tok/s`, 3,350 tok/s 突破・`llama.cpp` 比 144.9%!!)** | *(Decode 経路不変・出力 100% ビット一致)* | **`[4096×2048]` -12.0%・`[9216×2048]` -12.5%・`[260×8192] sk4` -9.1%・`barrier()` 半減・分岐発散 0** | `linear_q8_0_coopmat` / `linear_q8_0_coopmat32` の `BK=64`（2 ブロック一括）＋`wBlk = tid >> 6` 分岐発散 0＋4 スレッド/行コアレス＋直接 `coopMatStore` 化 | [102-q80-coopmat64-direct-store-and-bk64.md](learn/102-q80-coopmat64-direct-store-and-bk64.md) |
| **Phase 22-3（本 PR）** | 2026-12-28 | **2× `UD-Q4_K_M` `pp256`: `140.34–140.81 ms` (`1,818.0–1,824.1 tok/s`, `llama.cpp` 比 `96.2%`!!)** | **2× `UD-Q4_K_M` `pp2048`: `607.27–610.84 ms` (`3,352.8–3,372.5 tok/s`, 145.8%!!)**；**1× `UD-IQ2_M` `pp2048`: `1,106.40 ms` (`1,851.1 tok/s`)** | *(Decode 経路不変・出力 100% ビット一致)* | **`Q6_K Down` `~42.5 → 33.98 ms`（-20.0%・~395 GB/s）・`IQ4_XS` `92.75 → 89.10 ms`（-3.9%）・GPU 1 合計 `-8.4 ms`** | `linear_moe_kquant_coopmat` の `Q6_K` 専用 `BK=64`＋`read4U32LE` 5 ワード連読＋`qh` 4× 再利用、`IQ4_XS` `subgroupShuffle` LUT（ゼロ SMEM `iq4LutVal` フォールバック）＋連続 `STS`、`Q4_K`/`Q5_K` `BK=32` 維持 `subPair` `cachedQv` レジスタ再利用＋不要 `sA` `clamp` 撤廃 | [103-moe-coopmat32-iq4xs-q6k-optimization.md](learn/103-moe-coopmat32-iq4xs-q6k-optimization.md) |

### 2.2 Series A: RTX 4070 12 GB 単機ハイブリッド最適化（PR #25〜#105）

| PR | 日付 | Prefill (`pp64` / `pp256` / `pp2048`) | Decode (`tg16`) | Decode (`tg64` / `tg128` / `2048`) | 主な変更内容 | 学習ドキュメント |
| --- | --- | ---: | ---: | ---: | --- | --- |
| PR #25 | 2026-12-20 | 1.62 tok/s *(16 tok)* | 0.37 tok/s | — | 実モデル `Qwen4-35B-A3B` GGUF 完全 E2E 初動作（`IQ4_XS`・分割 GGUF） | [24-real-gguf-qwen4-e2e.md](learn/24-real-gguf-qwen4-e2e.md) |
| PR #26 | 2026-12-20 | 15.26 tok/s | 14.00–14.64 tok/s | 13.14 tok/s | 非 MoE 常駐化・256 MiB VRAM アリーナ（スラブ 2048→3639）・バッチ記録 | [25-vulkan-inference-optimization.md](learn/25-vulkan-inference-optimization.md) |
| PR #27 | 2026-12-20 | 21.23–21.67 tok/s | 20.14 tok/s | 19.34 tok/s | 4×4 タイル Subgroup シェーダー・GPU 常駐 KV/SSM・Prefill MoE GPU 完結 | [26-vulkan-subgroup-and-gpu-kv-optimization.md](learn/26-vulkan-subgroup-and-gpu-kv-optimization.md) |
| PR #28 | 2026-12-20 | 67.55 tok/s | 27.09 tok/s | 23.80 tok/s | バッチ転送一本化・GPU Top-K・Wave MoE・実モデル MTP 結合 | [27-batched-upload-gpu-topk-and-real-mtp.md](learn/27-batched-upload-gpu-topk-and-real-mtp.md) |
| PR #29 | 2026-12-20 | 121.25 tok/s | 33.06 tok/s | 29.95 tok/s | AVX2 `Q8_K` ハイブリッド MoE・`HOST_CACHED`・ペア展開 `Q8_0`・HC 融合 | [28-avx2-hybrid-moe-and-gpu-cpu-overlap.md](learn/28-avx2-hybrid-moe-and-gpu-cpu-overlap.md) |
| PR #30 | 2026-12-20 | 152.79 tok/s | 37.11–38.50 (`45.0` peak) | 29.26 tok/s | ハードウェア `dp4a`・結合射影ゼロコピー・レジスタ列 GDN・MoE Wave 4 融合 | [29-dp4a-fused-projections-and-gpu-occupancy.md](learn/29-dp4a-fused-projections-and-gpu-occupancy.md) |
| PR #84 | 2026-12-23 | 248.65 / 252.56 *(`pp256`: 181.2 / `pp2048`: 177.4)* | 39.27 / 39.76 tok/s | 30.70 / 32.77 (`f16`: 34.30 / MTP: 36.67 / `2048/16`: 32.05) | PR #56〜#77 の非 MoE 融合・CoopMat `Q8_0`・FP16 KV・チャンク Prefill・GPU スパース Attention の単機 RTX 4070 実機反映確認 | — |
| PR #105（Ubuntu RTX 4070） | 2026-12-24 | `pp64`: 233.7–238.8 / `pp256`: 300.0 (+65.6%) / `pp2048`: 310.7 (+75.1%) | 38.86–40.16 tok/s | `tg64 f16`: 36.88 (`f32`: 39.82 / MTP: 71.54) / `tg128`: 35.75 / `2048/16`: 37.50 (+17.0%) | Phase 10-1〜3（`0..<8` 層常駐 + `1,899 slabs`・AVX2 マルチトークン・バッチ GEMM・`madvise` 先読み）実測＆Unsloth `llama.cpp b13656` Vulkan 公平比較 | — |
| **PR #114（Phase 11-2・12 GB 相当 / 16 GB 単機）** | 2026-12-25 | **12 GB 相当**: `pp64`: **233.6** (+7.5%) / `pp128`: **318.2** (+23.2%) / `pp256`: **395.2–407.7** (+41〜45.5%) / **`pp2048`: 470.0–471.5 (+55.7%)**；**16 GB 単機**: `pp256`: **541.6** (+25.0%, 3.23×) / **`pp2048`: 587.8 (+26.3%, 1.72×)** | — | **12 GB 相当**: `tg64`: **40.15** / `tg32 @ d=2048`: **38.70**（回帰なし・`evictions=0`） | 高集中コールド Expert（`>= max(16, 3/16 * seqLen)`）動的 GPU ストリーミング（`forwardStreamedMoEMiniBatch`・`uploadContiguousSegments` 単一転送・`moe_reduce_weighted_id` ゼロ重みスキップ・CPU AVX2 並列重複） | [65-dynamic-gpu-streaming-moe-prefill.md](learn/65-dynamic-gpu-streaming-moe-prefill.md) |
| **PR #141（Phase 15-4・12 GB 相当 / 16 GB 単機）** | 2026-12-26 | **12 GB 相当**: `pp64`: **`351.4` (+50.4%)** / `pp256`: **`558.4` (+37.0%)** / **`pp2048`: `668.4` (+41.8%, `-1.28 s`)**；**16 GB 単機**: `pp64`: **`516.6` (+76.7%, 9.08×)** / `pp256`: **`903.8` (+66.9%, 5.39×)** / **`pp2048`: `976.3` (+66.1%, 2.86×)** | **16 GB 単機** `256/16`: **`44.4–46.2`** | **12 GB 相当**: `tg64`: **`42.70` (+6.4%)** / `2048/16`: **`40.13`**；**16 GB 単機**: `tg64`: **`57.02` (`q8`: `57.32`, 121.2%)** / `MTP d=3`: **`82.81`** / `2048/16`: **`50.40` (140.8%)** | `!isIndirect` K-Quant `rows = 1..3` `dp4a` 解放・256 MiB アリーナ単位の間接スラブバッチ MoE（`forwardOffloadedMoEDecode` & `dispatchResidentArenaPrefillBatches` CoopMat）・Router 先行 GPU/CPU 重複（`evictions=0`） | [77-single-gpu-slab-moe-and-kquant-dp4a.md](learn/77-single-gpu-slab-moe-and-kquant-dp4a.md) |
| **PR #146（Phase 16-4・12 GB 相当 / 16 GB 単機）** | 2026-12-26 | **12 GB 相当**: `pp64`: **`367.3` (+4.5%)** / `pp256`: **`611.3` (+9.5%)** / **`pp2048`: `690.8` (+3.3%, `2.96 s`・3 秒切り)**；**16 GB 単機**: `pp256`: **`934.7` (5.57×)** / **`pp2048`: `1,028.6` (`1.99 s`, 単機 1,000 tok/s 突破・3.01×!!)** | **12 GB 相当** `256/16`: **`42.88`** / **16 GB** `256/16`: **`48.98`** | **12 GB 相当**: `tg64`: **`43.09`** / `2048/16`: **`40.36`**；**16 GB 単機**: `tg64`: **`56.59–57.08`** / `2048/16`: **`50.93` (142.3%)** | `vkCmdFillBuffer` ゼロ初期化（PR #145）＋2 ウェーブ `64×32` & `vec4` `Q8_0` CoopMat＋`gather_scatter_rows_vec4` インプレース `sigmoidScaleRows`（`evictions=0`） | [82-coopmat-64x32-vec4-rowscale-and-occupancy.md](learn/82-coopmat-64x32-vec4-rowscale-and-occupancy.md) |

---

## 3. 最新ボトルネック内訳（PR #75 時点・`AMATSUBAME_GPU_TIMING=1`）

### Decode 1 トークン（PR #75 動的 `22/18` 分割・GPU 0 フルブースト `2872 MHz`：`5.65–5.71 ms` [`0..<22` 層, `10.90 GiB`] / GPU 1 クリーンステップ：`7.41–7.49 ms` [`22..<40` 層 + `lm_head`, `10.81 GiB`]；GPU 合計 `13.20 → 13.08 ms`・GPU 1 負担 `-0.57 ms`・GPU 1 空き VRAM `+1.01 GiB`）

- **GPU 0（`0..<20` 層、合計 `5.20–5.22 ms`）の主要内訳**:
  1. `linear_q8_0_vec4[12288×2048]`（15 回）: **`0.93 ms`**（GDDR7 理論帯域の 96%）
  2. MoE 量子化間接 GEMV（計 40 回、`quantize_q8_1` 0 回）: **`1.52 ms`**（`linear_q5_k_dp4a_id` `0.78 ms` + `linear_q4_k_moe_gate_up_q81_dp4a` `0.43 ms` + `linear_iq4_xs_moe_gate_up_q81_dp4a` `0.31 ms`）
  3. `hc_up_sigmoid_mul_mean_q8_0_4warp[8192×256]`（40 回、`scaledSilu` 融合）: **`0.73 ms`**（PR #72 `1.04 ms` から **-29.8%**）
  4. `linear_q8_0_vec1_2col_vec4[260×8192]`（40 回）: **`0.43–0.45 ms`**（PR #72 `0.55 ms` から **-20%**）
  5. `linear_q8_0_vec1_2col_vec4[512×2048]`（50 回）: **`0.33 ms`**
  6. `hc_stream_inject_rmsnorm`（38 回、38 回 `rmsnorm`＋バリア撤廃）: **`0.31 ms`**、残り `rmsnorm`（35 回）: **`< 0.08 ms`**、`elementwise_unary`（60→20 回）: **`0.09 ms`**、`gated_deltanet_step`（15 回）: `0.14 ms`
- **GPU 1（`20..<40` 層 + `lm_head`、クリーンステップ合計 `7.98–8.01 ms`、`submits=1 waits=1`）の主要内訳**:
  - `lm_head[248320×2048]`: `1.39 ms`、`linear_q8_0_vec4[12288×2048]`（15 回）: `1.04 ms`、`hc_up_sigmoid_mul_mean_q8_0_4warp[8192×256]`（41 回）: **`0.95 ms`**（PR #72 `1.40 ms` から **-32.1%**）、MoE 4 形式合計 `2.26 ms`、`linear_q8_0_vec1_2col_vec4[260×8192]`（40 回）: **`0.54 ms`**（PR #72 `0.75 ms` から **-28.0%**）、`hc_stream_inject_rmsnorm`（40 回）: `0.34–0.41 ms`、2 段並列 `argmaxRows`（`downloadKB = 0.004 KB`）

### Prefill `seq=256`（PR #146 両 GPU フルブースト・タイムスタンプ分離修正後：GPU 0 `95.22 ms` / GPU 1 `73.41 ms`、クリーン壁時計 `178.22 ms` [`1,436.45 tok/s`]・`pp2048` パイプライン重複時 `113.2 ms/chunk` [`2,261.63 tok/s`]）

1. **MoE 32×64×32 CoopMat K-Quant（`q4_k`/`q5_k`/`q6_k`/`iq4_xs`）**:
   - **GPU 0（`0..<22` 層）合計 `49.90 ms`**: `q4_k` gate_up 14 層 `18.54 ms` + `iq4_xs` gate_up 8 層 `17.05 ms` + `q5_k` down 22 層 `14.31 ms`
   - **GPU 1（`22..<40` 層）合計 `34.13 ms`**: `q4_k` gate_up 10 層 `11.50 ms` + `q5_k` gate_up 8 層 `10.32 ms` + `q6_k` down 8 層 `6.33 ms` + `q5_k` down 10 層 `5.98 ms`
2. **非 MoE `Q8_0` CoopMat（`64×64` + 2 ウェーブ `64×32` + `32×32`・全経路 128-bit `vec4` 入力・`quantize_q8_1` 0 回）**:
   - **GPU 0 合計 `29.28 ms`**: `coopmat32[260×8192]` `8.39 ms` + `coopmat[8192×2048]` `6.25 ms` + `coopmat[2048×4096]` `4.22 ms` + `coopmat[4096×2048]` `3.61 ms` + `coopmat32_m64[512×2048]` **`2.65 ms`**（旧 `4.16 ms` から `-36%`）+ `coopmat[9216×2048]` `2.16 ms` + `coopmat[8192×256]` `2.00 ms`
   - **GPU 1 合計 `24.87 ms`**: `coopmat32[260×8192]` `7.06 ms` + `coopmat[8192×2048]` `4.90 ms` + `coopmat[2048×4096]` `3.59 ms` + `coopmat[4096×2048]` `2.85 ms` + `coopmat32_m64[512×2048]` **`2.37 ms`**（旧 `3.62 ms` から `-35%`）+ `coopmat[9216×2048]` `2.22 ms` + `coopmat[8192×256]` `1.87 ms`
3. **`GatedDeltaNet` 再帰＋`Conv1D`**: GPU 0 `3.95 + 2.29 = 6.24 ms` / GPU 1 `3.12 + 1.85 = 4.97 ms`（`vkCmdFillBuffer` 化により初回 `uploadKB` は `74,849 → 2,049 KB`、GPU 1 `submits=1, waits=1`）

---

## 4. 標準ベンチマーク計測手順と更新ルール

### 4.1 クリーン計測の必須条件

1. 必ず **Release ビルド**（`swift build -c release`）で計測する。
2. 計測前に診断用環境変数（**特に `AMATSUBAME_VULKAN_VALIDATION`、`AMATSUBAME_PROFILE`、`AMATSUBAME_GPU_TIMING`**）を必ず解除する。Validation Layer が有効だと CPU コマンド記録が 4 倍以上遅くなるため、クリーンベンチ値へ混入させないこと。
3. 同一条件で **2〜3 回連続計測** し、平均値・ピーク値・`generated_tokens` のビット一致を確認する。

```powershell
# Windows (2x RTX 5060 Ti) 標準計測コマンド例
Remove-Item Env:AMATSUBAME_VULKAN_VALIDATION, Env:AMATSUBAME_PROFILE, Env:AMATSUBAME_GPU_TIMING -ErrorAction SilentlyContinue
$exe = ".\.build\out\Products\Release-windows-x86_64\amatsubame.exe"
$model = "<path-to-Qwen4-35B-A3B-UD-Q4_K_M-dir>"

# 通常 64/64 (f32 / f16 KV)
& $exe bench $model --backend vulkan --gpus all --prompt-tokens 64 --decode-tokens 64
& $exe bench $model --backend vulkan --gpus all --prompt-tokens 64 --decode-tokens 64 --kv-precision f16

# 長文 Prefill 256/8
& $exe bench $model --backend vulkan --gpus all --prompt-tokens 256 --decode-tokens 8

# MTP 投機的デコード (draft=3)
& $exe bench $model --backend vulkan --gpus all --prompt-tokens 64 --decode-tokens 64 --speculative --draft-tokens 3
```

### 4.2 PR 作成時の更新チェックリスト

パフォーマンスに影響する PR（シェーダー最適化・ディスパッチ経路変更・メモリ/同期改善・キャッシュ圧縮など）では、同一 PR 内で以下を更新します。

- [ ] **セクション 1（最新サマリー）**: 最新 `main` 行の数値と `llama.cpp` 比較を最新値へ更新する。
- [ ] **セクション 2（PR 別改善履歴）**: 該当シリーズ表へ 1 行追記し、PR 番号・日付・実測値・主な変更内容・`docs/learn/` リンクを残す。
- [ ] **セクション 3（最新ボトルネック内訳）**: `AMATSUBAME_GPU_TIMING=1` の主要内訳が大きく変化した場合は更新する。
- [ ] **計測環境が異なる場合**（別 GPU・別モデル・別量子化など）: 既存表の数値を上書きせず、環境ごとのセクションを追加して条件差を明記する。
