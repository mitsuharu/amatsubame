# 40. GPU 完結 Expert グループ 4 行タイリング（`moe_group_tiles` + `GROUPED_TILES`）

## 概要

PR #63（[39-batched-indirect-moe-and-scratch-reuse.md](39-batched-indirect-moe-and-scratch-reuse.md)）では、Prefill・MTP 検証の MoE を `seqLen` トークン一括の GPU 完結パイプラインへ統合し、毎層の CPU 同期（42 → 6 回）とディスパッチ爆発を撤廃しました。
しかし、`seqLen` が大きい Prefill（例: `seq=64` や `seq=256`）でも、各 Workgroup Z スライスが `(token, slot)` 単位で **1 行ずつ（`rCount == 1`）** 実行していたため、**同じ Expert にルーティングされた複数トークンが同じ量子化重みを毎回 DRAM から読み直していました**。

実機プロファイル（2× RTX 5060 Ti、`seq=64`）では、Prefill GPU 時間の約 59%（両 GPU 合計 `126.2 ms`）をこの MoE 重み帯域が占めており、`seq=64` と `seq=256` で Prefill スループットが約 `253〜258 tok/s` で頭打ちになっていました。

本記事では、CPU 同期を一切増やさず GPU 単体で `(token, slot)` を **Expert 単位の最大 4 行タイル** へ組み替える `moe_group_tiles.comp` と、全 5 形式（`Q4_K` / `Q5_K` / `Q6_K` / `Q8_0` / `IQ4_XS`）の `GROUPED_TILES` dp4a カーネルの設計・数式・最適化効果を解説します。

---

## 数式とメモリ帯域の削減原理

バッチ長 $S$、Top-$K$ 選択数 $K$（Qwen4-35B-A3B では $K = 8$）、Expert 総数 $E$（$E = 256$）のとき、総ルーティングスロット数は $N = S \cdot K$ です。

各 Expert $e \in \{0, \dots, E-1\}$ に割り当てられたスロット集合を $\mathcal{I}_e$（要素数 $c_e = |\mathcal{I}_e|$、$\sum_e c_e = N$）とすると、

- **PR #63 方式（スロット単位）**:
  - 起動する Z スライス数は $N$、Expert 重みの総読み出し回数は $N$ 回。
- **PR #64 方式（Expert グループ 4 行タイリング）**:
  - 各 Expert $e$ のスロットを最大 4 行ずつのタイルに分割すると、必要タイル数は $T_e = \lceil c_e / 4 \rceil$、総タイル数は
    $$T = \sum_{e=0}^{E-1} \left\lceil \frac{c_e}{4} \right\rceil$$
  - 各タイル内では Expert $e$ の量子化重みブロック（`W_gate[e]`・`W_up[e]` または `W_down[e]`）を **1 回だけ DRAM から読み出してデコード** し、最大 4 本の `Q8_1` 入力行へ `dotPacked4x8EXT`（ハードウェア `dp4a`）を連続適用します。

### タイル総数の厳密な上界（Indirect Dispatch 不要の根拠）

各アクティブ Expert（$c_e \ge 1$）に対して $\lceil c_e / 4 \rceil = \lfloor (c_e + 3) / 4 \rfloor \le (c_e + 3)/4$ が成り立つため、高々 $E$ 個のアクティブ Expert に渡って和をとると次の上界が得られます。

$$T \le \min\left(N,\ \left\lfloor \frac{N + 3E}{4} \right\rfloor\right)$$

- `seq=64, K=8, E=256`（$N = 512$）: 上界 `320` タイル（従来 512 スライス、約 1.6〜2.3× 削減）
- `seq=256, K=8, E=256`（$N = 2048$）: 上界 `704` タイル（従来 2048 スライス、約 2.9〜3.6× 削減）

このタイトな上界を `groupCountZ` に指定し、各カーネル冒頭で `if (gl_WorkGroupID.z >= tiles[0]) return;`（Workgroup 全体で均一な早期リターン）を行うことで、**`vkCmdDispatchIndirect` や CPU リードバックを一切導入せずに** ソフトウェア Vulkan（Lavapipe）から実機 RTX まで統一動作させています。

---

## `moe_group_tiles.comp` の GPU 完結アルゴリズム

1 個の Workgroup（`local_size_x = 256`、共有メモリ合計 `12 KiB` ≤ Vulkan 最小保証 `16 KiB`）で、以下の 4 フェーズを数マイクロ秒で完結させます（制約: $E \le 256$、$N \le 2048$）。

```
packedIds [seqLen, 2 * topK]
   │
   ├─ Phase 1: 256 スレッド協調ヒストグラム（atomicAdd(sCount[eid], 1)）
   ├─ Phase 2: 256 要素 Hillis-Steele スキャンで sSlotOff[e] と sTileOff[e] を排他累積和
   ├─ Phase 3: 全フラットスロット（0..<N）を sSortedSlots[sSlotOff[eid] + cursor] へスキャッタ
   └─ Phase 4: tiles[0] = totalTiles と、各 32B 境界タイル記述子を書き出し
               [(t+1)*8 + 0..5] = (expertId, rCount, slot0, slot1, slot2, slot3)
```

### `quantize_q8_1` とのゼロバリア並列実行

`VulkanIndirectMoE.swift` では、`quantizeInputQ81`（入力 `X` → `qBuf`、`writeBindingMask = 2`）と `groupMoETiles`（`topkPacked` → `tilesBuf`、`writeBindingMask = 2`）の書き込み先が互いに独立しているため、`VulkanDevice` の自動ハザード追跡が **両者の間にバリアを挿入しません**。両カーネルは GPU 上で並列実行され、`moe_group_tiles` の実行時間は実質ゼロへ隠蔽されます。

---

## `GROUPED_TILES` dp4a カーネル設計と Decode ゼロ回帰の保証

- **融合 Gate+Up+SiLU の 4 行同時処理（`_gate_up_grouped_id`）**:
  - 1 ブロックごとに `W_gate[e]` を 1 回読み出して `acc0..3` を更新し、続けて同じ L1 常駐 `xQ8` ブロック（4 行 × 40B = 160B）に対して `W_up[e]` を 1 回読み出して `accUp0..3` を更新します。
  - `W_gate` のデコード用レジスタが `W_up` 実行前に解放されるため、ライブレジスタ増加は `accUp1..3` のわずか 3 本に抑えられます。
- **Decode（`seqLen == 1`）完全分離**:
  - `seqLen == 1` では各 Expert の選択数が必ず 1 でありグルーピング不要なため、既存の `_id` / `_gate_up_id` バイナリをそのまま使用します（`#ifdef GROUPED_TILES` で分岐しているため Decode 用 SPIR-V / SASS のレジスタ数や性能は完全に維持されます）。

### 数値再現性（`Q4_K`/`Q5_K` の `rCount == 1` と `rCount > 1` 統一）

`moe_group_tiles.comp` のスキャッタでは `atomicAdd(sCursor[eid], 1u)` を使うため、同一 Expert 内でどのスロットが先頭タイル（`rCount = 4`）に入り、どれが端数タイル（`rCount = 1`）に入るかの順序は実行ごとに変わり得ます。
`Q4_K` / `Q5_K` で `rCount == 1` 側が `dm.y * (m1 * sxLo + m2 * sxHi)`、`rCount > 1` 側が `(dm.y * m1) * sxLo + (dm.y * m2) * sxHi` と別式になっていると、端数タイルに割り当たったスロットだけ 1 ULP 揺れてマルチステップ生成が非決定になります。両分岐の数式を `(dm.y * m1) * sxLo + (dm.y * m2) * sxHi` に完全統一することで、タイル分割順に依存しないビット完全決定性と非グループ経路との厳密一致を両立しました。

---

## 実機計測結果（2× RTX 5060 Ti 16 GB、`Qwen4-35B-A3B` UD-Q4_K_M）

| 条件 | PR #63（`main`） | PR #64（本 PR） | 改善率 |
| --- | ---: | ---: | ---: |
| Prefill `seq=64`（3 回平均） | `257.77 tok/s`（`248.29 ms`） | **`343.84 tok/s`**（`186.13 ms`） | **+33.4%** |
| Decode `64/64`（3 回平均） | `59.55 tok/s`（`16.79 ms/tok`） | **`59.76 tok/s`**（`16.73 ms/tok`） | +0.4%（回帰なし） |
| Prefill `seq=256`（2 回平均） | `253.11 tok/s`（`1011.41 ms`） | **`354.74 tok/s`**（`721.66 ms`） | **+40.2%** |
| Speculative `64/64` (`--draft-tokens 3`) Prefill | `170.54 tok/s`（`375.29 ms`） | **`195.77 tok/s`**（`326.91 ms`） | **+14.8%** |
| Speculative `64/64` (`--draft-tokens 3`) Decode | `56.63 tok/s`（`17.66 ms/tok`） | **`59.24 tok/s`**（`16.88 ms/tok`） | +4.6% |

### GPU タイミング内訳の変化（`seq=64`、`AMATSUBAME_GPU_TIMING=1`）

- **GPU 0**: `111.84 ms → 78.75 ms`（MoE 合計 `66.96 ms → 35.12 ms`、**1.91× 高速化**）
  - `iq4_xs` Gate+Up: `20.91 → 8.03 ms`（2.60×）
  - `q5_k` Down: `25.32 → 14.62 ms`（1.73×）
  - `q4_k` Gate+Up: `20.73 → 12.47 ms`（1.66×）
- **GPU 1**: `101.82 ms → 75.98 ms`（MoE 合計 `59.26 ms → 34.74 ms`、**1.71× 高速化**）
  - `q4_k` Gate+Up: `20.70 → 12.38 ms`（1.67×）
  - `q5_k` Gate+Up: `14.98 → 8.76 ms`（1.71×）
  - `q5_k` Down: `15.20 → 8.52 ms`（1.78×）
  - `q6_k` Down: `8.38 → 5.08 ms`（1.65×）
- **次のボトルネック**: `seq=256` では `linear_q8_0_dp4a`（両 GPU 合計 `231.4 ms`、全体の約 41%）が最大の律速へ移行しており、次段の `VK_KHR_cooperative_matrix` 量子化 GEMM および MTP Speculative Decoding 最適化の標的が明確になりました。
