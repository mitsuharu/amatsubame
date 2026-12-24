# 64. Prefill CoopMat 128-bit `uvec4` ロード・`tilesBuf` 共有と Blackwell SM120 占有率検証

Phase 11-1（PR #113）では、2× RTX 5060 Ti 環境で `llama.cpp` Vulkan と最も差が残っていた長文 Prefill（`pp2048` / `pp4096`）をターゲットに、**Blackwell SM120 実機での厳密な A/B 計測**を通じて効く最適化と逆効果になる手法を切り分け、`pp4096` を **`1,775 → 1,990 tok/s`（+12.1%、`llama.cpp` Vulkan `NV_coopmat2v` 比 96.1%）**、`pp2048` を **`1,708 → 1,895 tok/s`（+11.0%）** へ引き上げました。

---

## 1. 採用した最適化（すべて実測で純増・ビット一致を確認）

### 1.1 `Q4_K` / `Q5_K` MoE CoopMat の真の 128-bit `uvec4` ロード化（`LDG.E.128`）
- `Q4_K` のスーパーブロック長は **144 バイト（= 9 × 16 B）**、`Q5_K` は **176 バイト（= 11 × 16 B）** であり、GGUF の 32 バイト整列下ではスーパーブロックヘッダ（`dm + scales`）、`Q5_K` の上位ビット `qh`、および各サブブロックの `qs`（4 ワード = 16 B）の**すべてが 16 バイト境界に揃っています**。
- `Shaders/glsl/linear_moe_kquant_coopmat.comp` で `FORMAT_Q4_K` / `FORMAT_Q5_K` 用の SSBO を `uvec4 wU32x4[]` として宣言することで、1 サブブロックあたりの重み読込命令を `4 × LDG.E.32` から **`1 × LDG.E.128`** へ 1/4 に削減しました（非 16 B 整列オフセット時は `coopMatMoEKQuantBaseName` で安全に `dp4a` 経路へフォールバック）。

### 1.2 重みデクォンタイズ時の不要な `clamp(-65504, 65504)` 削減
- `linear_moe_kquant_coopmat.comp`（全 4 形式）および `linear_q8_0_coopmat.comp` / `linear_q8_0_coopmat32.comp` で、各重み要素ごとに毎回発行されていた FP32 `FMIN` + `FMAX`（`clamp`）を削減しました（入力活性 `sA` 側の `clamp` は外れ値安全ガードとして維持）。
- 40 層 × 256 Expert の Prefill 全体で数十億命令相当の ALU 負荷を、追加共有メモリ 0 B・追加レジスタ 0 本のまま削減できます。

### 1.3 `forwardIndirectMoERoutedPrefill` による `tilesBuf` の Gate+Up / Down 共有
- 従来は 1 層ごとに `linearIndirectGateUpSiLU` と `linearIndirectExperts(down)` のそれぞれで `moe_group_tiles_32`（または `16`）を 2 回実行していました。
- `IndirectMoEBackend.forwardIndirectMoERoutedPrefill` を新設し、同一 `topkPacked` から生成した `tilesBuf` を Gate+Up+SiLU と Down の両射影で再利用することで、1 チャンクあたり **40 回の `moe_group_tiles` ディスパッチ・バッファ確保・フルバリア** を撤廃しました。

---

## 2. Blackwell SM120 実測で不採用とした手法（重要な知見）

理論上は速くなりそうでも、RTX 5060 Ti（Blackwell SM120）の実測で明確に悪化を確認したため採用しなかった設計をここに記録します。

| 検証したアイデア | 実測結果（2× RTX 5060 Ti `pp256`） | 悪化した原因 |
| --- | --- | --- |
| **SMEM Ping-Pong 二重バッファリング**（`linear_q8_0_coopmat` `14→24.6 KiB`、`linear_moe_kquant_coopmat` `16.9→29.3 KiB`） | `linear_q8_0_coopmat[8192x2048]` `11.5 → 22.1 ms`（-92%）、`pp256` `212 → 249 ms` | Vulkan 既定 SMEM 枠（48 KiB/SM 相当）で 24 KiB 超を跨ぐと **SM あたり常駐 WG 数が半減** し、ワープ並列によるレイテンシ隠蔽力が大きく低下 |
| **グローバル SSBO への直接 `coopMatStore`**（`sC[warpId]` 経由の廃止） | `linear_q8_0_coopmat[8192x2048]` `11.5 → 17.8 ms`（-54%） | `sC[warpId]` 経由のコアレス 32 レーン書き出しの方が L1/L2 ライトコンバイン効率が高く、直接 `coopMatStore` はグローバル書き出し効率が低下 |
| **`sC[4][256] → sC[256]` 化＋`for (w=0..3) barrier()` 直列エピローグ** | `linear_q4_k_moe_gate_up_coopmat32` `18.1 → 41.0 ms`（-126%） | 4 ワープ直列化バリアによりエピローグの `exp()` とスキャッタ書込が 4 倍遅くなり、レジスタ割当も悪化 |
| **`pp64` の MoE を 4 行グルーピング `dp4a` へ切替** | `pp64` `124.6 → 150.3 ms` | 平均 2 行/Expert でも `linear_moe_kquant_coopmat`（16×64）の方が `quantize_q8_1`＋4 行 `dp4a` より高速 |
| **`in_proj_a`/`in_proj_b`（`out=32`）への 8-bit `dp4a` 適用** | `pp64` `124.6 → 138.9 ms`＋GatedDeltaNet 出力微小変動 | 指数減衰ゲート入力の 8-bit 量子化誤差が再帰状態へ蓄積し、`quantize_q8_1` 60 回コストも上回った |

---

## 3. 実測結果（2× RTX 5060 Ti 16 GB・Vulkan 同士・クリーン Release・`f16` KV）

| 指標 | PR #99（`main`） | **PR #113（Phase 11-1）** | 改善率 | 対 `llama.cpp b13559` Vulkan |
| --- | ---: | ---: | ---: | ---: |
| `pp64` | `510.8–513.7 tok/s` | **`523.42 tok/s`** (`122.27 ms`) | +2.5% | 67.2% |
| `pp256` | `1,206.8–1,208.3 tok/s` | **`1,232.31 tok/s`** (`207.74 ms`) | +2.0% | 65.0% |
| `pp2048` | `1,707.7 tok/s` | **`1,892.8–1,895.4 tok/s`** (`1,080.5 ms`) | **+11.0% (-119 ms)** | **81.9%**（旧 73.8%） |
| `pp4096` | `1,775.0 tok/s` | **`1,982.9–1,990.2 tok/s`** (`2,058.1 ms`) | **+12.1% (-249 ms)** | **96.1%**（旧 85.7%・実質同等） |
| `tg64 @ d=64` | `83.78 tok/s` | **`83.84 tok/s`** (`11.93 ms/tok`) | +0.1%（回帰なし） | **99.0%** |
| `tg32 @ d=4096` | `77.94 tok/s` | **`78.09 tok/s`** (`12.80 ms/tok`) | +0.2% | **97.1%** |

全ベンチマークで `generated_tokens` の 100% ビット一致を確認済みです。
