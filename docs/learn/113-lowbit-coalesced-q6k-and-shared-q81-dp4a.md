# 113. 低ビット Decode 最適化：2-Load コアレス `Q6_K` HC Up・ゼロバリア `quantize_q8_1`・直接 `Q8_1` Shared Expert（Phase 25-1）

## 概要

Phase 24-3 で `1× RTX 5060 Ti 16 GB` 単機全層常駐の `Qwen4-35B-A3B-UD-IQ2_M` は Decode `96.89 tok/s`・長文 `d=2048` `90.08 tok/s` まで到達しましたが、`AMATSUBAME_GPU_TIMING=1` プロファイルを確認すると以下の 4 箇所に明確な伸び代が残っていました。

1. **`hc_up_sigmoid_mul_mean_q6_k[8192×256]`（80 回、`0.90 ms`）**: 同じ形状の `Q8_0` 版（`0.78 ms`）より `+0.12 ms` 遅い。1 列あたり 210 B の `Q6_K` スーパーブロックを 1 レーンが 210 B 全体（スカラー 53 回の `readU32LE`）へ散発アクセスしており、メモリアクセスがコアレス化できていなかった。また `seq = 2..4`（MTP 検証）では `seq` ループ内で重みを読んでいた。
2. **`quantize_q8_1`（141 回、`0.51 ms`）**: `barrier()` × 2 回と 128 B 共有メモリ経由のバイトパックが残っており、特に `UD-IQ2_M` では全 40 層の Shared Expert で毎トークン呼び出されていた。
3. **非 `Q8_0` Shared Expert の直接 `Q8_1` 出力未融合**: `linear_q4_k_dp4a_gate_up` / `linear_q5_k_dp4a_gate_up` が FP32 中間テンソルを書き出し、直後に `quantize_q8_1` を追加ディスパッチしていた。
4. **`linear_q6_k_dp4a[2048×4096]`（30 回、`0.73 ms`）**: `rCount == 1` の単一トークン経路で 1 ブロックずつ逐次フェッチしており、GDDR7 のメモリアクセスレイテンシを隠蔽しきれていなかった。

Phase 25-1 ではこれらを汎用 Vulkan 1.3 のまま最適化し、さらに AMD RDNA / Intel Arc の Wave32 安全性のため `linear_bf16_f16_vec4` を `requiresSubgroupSize32` へ登録しました。

---

## 1. 2-Load コアレス `subgroupShuffle` `Q6_K` Unpack ＋ `vec4` 入力 ＋ `seq=1..4` 重み共有（`hc_up_sigmoid_mul_mean_q6_k.comp`）

### ボトルネックと設計

`Q6_K` の 1 スーパーブロック（256 要素・210 バイト）のレイアウトは次の通りです。

- `ql[128]`（オフセット `0..127`）: 下位 4 bit × 256 要素
- `qh[64]`（オフセット `128..191`）: 上位 2 bit × 256 要素
- `scales[16]`（オフセット `192..207`）: `int8` スケール × 16 サブブロック
- `d`（オフセット `208..209`）: `float16` スーパースケール

従来は 1 ワープ（32 レーン）が 1 ブロック（256 要素）を担当する際、各レーンが `ql` / `qh` / `scales` の 3 領域から別々にバイト単位・非整列 32-bit ロードを行っており、ワープ内のアクセスが 128 B キャッシュラインを跨ぐ非コアレス読み出しになっていました。

そこで **2-Load コアレスロード＋`subgroupShuffle` 再配布** を採用しました。

1. 1 スーパーブロック（210 B）は最大 53 個の `uint32`（212 B）に収まるため、ワープ 32 レーンが **わずか 2 回の 32-bit 連続ロード**（`wLo = data[base + lane]`、`wHi = lane < 21 ? data[base + 32 + lane] : 0`）で 210 B 全体（先頭 2 B 端数込みでも 54 ワード以内で 2 回）を 128 B 完全にコアレスなトランザクションとして取得します。
2. 4 要素の `vec4 xData4`（`LDG.E.128`）を共有メモリへ読み込み `SiLU` を計算する区間と重ね合わせながら、各レーンは `subgroupShuffle` で自分の担当 8 要素に必要な `ql`・`qh`・`scales`・`d` をレジスタ間転送のみで受け取ります。
3. 重要な点として、最初に試した「16 個の展開済み `float`（`a0..a6`, `b0..b6`）を同時保持する実装」はレジスタ圧迫による占有率低下で `0.90 → 0.94 ms` へ悪化しました。最終設計では **ライブな重みレジスタを `uint32` 4 本のみ** に抑え、内積直前にオンザフライで 6-bit 復元することで、レジスタ圧迫なしに **`0.90 → 0.78 ms`（-13.3%）** を達成しました（`Q8_0` 4-warp 版 `0.78 ms` と完全同速）。
4. さらに `seq = 1..4`（MTP 検証バッチ）で単一 `barrier()` による 4 行同時重み共有に対応し、2 バイト端数アライメント（`padBytes = wByteOffset & 3u`）も厳密に扱うテスト（`hidden = 127/128`, `padBytes = 0/2`, `seq = 1/3/4`）で検証しました。

---

## 2. Wave32 ゼロ共有メモリ・ゼロバリア `quantize_q8_1.comp`

`Q8_1` は 32 要素（= 1 Wave32）ごとに最大絶対値 `amax` を求め、`scale = amax / 127.0` で量子化した 32 個の `int8`（= 8 個の `uint32`）と `(d, s)` を書き出します。

従来の実装は 32 個の `int8` を共有メモリ `int s_q[32]` へ書き出し、`barrier()` 後に 8 レーンが 4 バイトずつパックしていました。Wave32 環境（`gl_SubgroupSize == 32u`）では、レーン `i` が `subgroupShuffle` で 4 連続レーン（`4*g + 0..3`）の `int8` を直接集約して `uint32` へビットパックできるため、**共有メモリ参照 0・`barrier()` 0 回** で完結します（Lavapipe 等の非 Wave32 環境向けには従来の共有メモリフォールバックを `else` 枝に温存）。

---

## 3. 直接 `Q8_1` 出力 Shared Expert（`linear_shared_gate_up_q81_dp4a.comp`）と SM 飽和ゲート

`linear_q4_k_shared_gate_up_q81_dp4a` / `linear_q5_k_shared_gate_up_q81_dp4a` は、Gate 射影と Up 射影を同時計算し、32 列（1 ワークグループ = 32 出力列）単位で `SiLU(gate) * up` をその場で `Q8_1` ブロックへ直接量子化して書き出す融合カーネルです。これにより FP32 中間バッファの往復と `quantize_q8_1` ディスパッチを省略できます。

### 実機 A/B 計測で得られた重要な知見：SM 飽和ゲート

RTX 5060 Ti（36 SM）で実測したところ、`Qwen4-35B-A3B` の Shared Expert（`outFeatures = 512`）では次の違いが明確に出ました。

- **`rows == 1, outFeatures == 512`（通常単発 Decode）**: 32 列/WG だと `512 / 32 = 16 WG` しか起動せず、36 SM の過半数（56%）が遊休になります。その結果、`linear_q5_k_dp4a_gate_up`（`128 WG`・`0.37 ms`）＋`quantize_q8_1`（`0.14 ms`）= `0.51 ms` に対し、16 WG 版は `0.74 ms` へ逆転（`+0.23 ms` 悪化）しました。
- **`rows >= 2`（MTP `seq = 2..4`）または `outFeatures >= 1024`**: 起動 WG 数が `rows * (outFeatures / 32) >= 32` となり SM を十分飽和できるため、中間書き出しと `quantize_q8_1` 削減が純増として効きます。

この実測知見に基づき、`VulkanIndirectMoE.swift` では **`rows * (outFeatures / 32) >= 32`** を明示ゲート条件として設定し、`seq = 1 & out = 512` では 128-WG の `linear_q5_k_dp4a_gate_up` を維持しつつ、`MTP seq = 2..4` および大中間次元モデルで直接 `Q8_1` 融合経路を自動適用しています。

---

## 4. `linear_q6_k_dp4a.comp` 2 ブロック先読みアンロール（および不採用案の記録）

`linear_q6_k_dp4a` の `rCount == 1u && !FUSED_GATE_UP` 経路では、ループ歩幅を `b += 2u` にして 2 ブロック分のヘッダ・量子化ワードを先読みアンロールすることで、`[2048×4096]`（30 回）を `0.73 → 0.71–0.72 ms` へ短縮しました。

なお、`linear_q6_k_dp4a` の内側ループ（16 ブロック反復）全体へ `hc_up` と同様の `subgroupShuffle` コアレス展開を適用する案も実機 A/B 検証しましたが、1 ブロックあたり 8 回の `SHFL` 命令 × 16 ブロックの命令遅延がメモリ節約を上回り `0.72 → 0.78 ms`（`+0.06 ms`）へ悪化したため不採用とし、2 ブロック先読みアンロールを採用しています。

---

## 実機ベンチマーク結果（1× RTX 5060 Ti 16 GB・`UD-IQ2_M`・クリーン Release）

診断用環境変数すべて解除・Release ビルド・`f16` KV の実測結果です（同一設定で 100% ビット一致）。

| 指標（`1× UD-IQ2_M`） | Phase 24-3（変更前） | **Phase 25-1（本 PR）** | 改善 |
| --- | ---: | ---: | ---: |
| `hc_up_sigmoid_mul_mean_q6_k`（80 回） | `0.90 ms` | **`0.78 ms`** | **-13.3%（`Q8_0` 4-warp と同速）** |
| **Prefill `pp64`** | `1,090.2 tok/s` (`58.71 ms`) | **`1,095.8–1,101.9 tok/s`** (`58.08–58.41 ms`) | **+1.1%（1,100 tok/s 突破!!）** |
| **Prefill `pp2048`** | `2,443.9 tok/s` (`838.02 ms`) | **`2,438.6–2,456.4 tok/s`** (`833.73–839.82 ms`) | **過去最高記録更新!!** |
| **Decode `tg64 @ d=64`** | `96.89 tok/s` (`10.32 ms/tok`) | **`96.59–96.90 tok/s`** (`10.32–10.35 ms/tok`) | 維持・ピーク更新 |
| **長文 Decode `tg64 @ d=2048`** | `90.08 tok/s` (`11.10 ms/tok`) | **`90.72–92.13 tok/s`** (`10.85 ms/tok`) | **+2.3%（92 tok/s 到達・過去最高!!）** |
| **Decode MTP `draft=3` (`pp64`)** | `21.43 ms/verify` | **`21.08 ms/verify`**（`101.13–103.03 tok/s`, peak `126.16`） | **-1.6%（Phase 24-1 比 -3.4%!!）** |

---

## テストと検証

- [Phase25LowBitDecodeTests.swift](../../Tests/AmatsubameVulkanTests/Phase25LowBitDecodeTests.swift):
  - `hc_up_sigmoid_mul_mean_q6_k`: `hidden = 127/128`、`padBytes = 0/2`、`seq = 1/3/4` の CPU 参照一致テスト
  - `linear_q6_k_dp4a` 2 ブロック先読み ＋ Wave32 ゼロバリア `quantize_q8_1`: `inFeatures = 512`（偶数ブロック）/ `768`（奇数ブロック）の一致テスト
  - `linear_q4_k_shared_gate_up_q81_dp4a` / `linear_q5_k_shared_gate_up_q81_dp4a`: `seq = 4` 直接 `Q8_1` 出力の展開一致テスト
- RTX 5060 Ti 実機で `AMATSUBAME_VULKAN_VALIDATION=1` を有効にしてエラー 0 を確認済み。
