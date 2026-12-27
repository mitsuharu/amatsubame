# 89. 極低量子化（1-bit 系 `IQ1_S` / `IQ1_M`・Ternary `TQ1_0` / `TQ2_0`）と `Q8_K` の内部構造

Phase 19-2 では、8〜12 GB VRAM 環境や BitNet / 1.58-bit 系チェックポイント、さらに超高精度な 8-bit ブロック形式の読み込みを見据え、公式 `ggml-common.h` 準拠の 5 つの追加 GGUF 量子化型を一気通貫（GGUF ローダ・CPU SIMD8・C AVX2・Vulkan Baseline / `dp4a` / Indirect MoE）で実装しました。

---

## 1. 5 形式のブロック構造とビット密度

すべてスーパーブロック長 `QK_K = 256` 要素ですが、量子化グリッドとスケールの持ち方が大きく異なります。

| GGML 型 | 型 ID | ブロック長 | 実効ビット幅 (bpw) | メモリ配置（公式 `ggml-common.h`） | 主な用途 |
| --- | ---: | ---: | ---: | --- | --- |
| **`Q8_K`** | 15 | 292 B | 9.125 bpw | `float d` (4) + `int8 qs[256]` (256) + `int16 bsums[16]` (32) | 活性化/高精度重み（`FP32` スケール付き対称 8-bit） |
| **`IQ1_S`** | 19 | 50 B | 1.563 bpw | `half d` (2) + `uint8 qs[32]` (32) + `uint16 qh[8]` (16) | 超省 VRAM（1.56 bpw）・32 要素単位の `dl` & `delta` |
| **`IQ1_M`** | 29 | 56 B | 1.750 bpw | `uint8 qs[32]` (32) + `uint8 qh[16]` (16) + `uint8 scales[8]` (8) | 超省 VRAM（1.75 bpw）・16 要素単位 `dl` + 8 要素単位 `delta` |
| **`TQ1_0`** | 34 | 54 B | 1.688 bpw | `uint8 qs[48]` (48) + `uint8 qh[4]` (4) + `half d` (2) | BitNet b1.58 系 Ternary（5 trit / byte 基底-3 パック） |
| **`TQ2_0`** | 35 | 66 B | 2.063 bpw | `uint8 qs[64]` (64) + `half d` (2) | 2-bit パック Ternary（4 trit / byte・高速ビットシフト復号） |

---

## 2. 各形式の数式と復号アルゴリズム

### 2.1 `Q8_K`（type 15）

各要素は単精度スケール $d \in \text{FP32}$ と符号付き 8-bit 整数 $q_j \in [-128, 127]$ の積です。

$$
w_j = d \cdot q_j \quad (j = 0, \dots, 255)
$$

### 2.2 `IQ1_S`（type 19）と `IQ1_M`（type 29）

`IQ1_S` / `IQ1_M` は、8 要素の三値ベクトル $\mathbf{g} \in \{-1, 0, +1\}^8$ を 2,048 個収録した共有テーブル `iq1s_grid[2048]`（各エントリ 64-bit = `int8x8`）を 11-bit インデックスで引き、サブブロック単位の定数オフセット $\Delta \in \{-0.125, +0.125\}$ と奇数スケール $d_l = d \cdot (2 s + 1)$ を適用します。

$$
w_j = d_l \cdot (g_j + \Delta), \qquad g_j \in \{-1, 0, +1\}, \quad \Delta = \pm\frac{1}{8}
$$

- **`IQ1_S`**: `qh[ib]`（16-bit, `ib = 0..7`）の上位 1-bit（`0x8000`）が 32 要素共通の $\Delta$ 符号、bit 12..14 が $s \in [0, 7]$、bit `3l..3l+2` が 8 要素ごとの 11-bit グリッド上位 3-bit を保持します。
- **`IQ1_M`**: ブロック先頭に `half d` を置かず、末尾 `scales[8]`（4 個の `uint16 sc[0..3]`）の**最上位 4-bit ずつ**を連結して 16-bit の `FP16` スケール `d` を再構成し、各 `sc[i]` の残り 12-bit に 3-bit スケールを 4 個（16 要素ごとに 1 個）詰めています。さらに `qh[16]` の各ニブル上位 1-bit で 8 要素ごとの $\Delta = \pm 0.125$ を独立指定します。

### 2.3 `TQ1_0`（type 34）と `TQ2_0`（type 35）

- **`TQ1_0`**: 1 バイトに 5 個の三値（$3^5 = 243 \le 255$）を基底 3 でパックします。除算を避けるため、$p_n = 3^n \in \{1, 3, 9, 27, 81\}$ を使って公式の乗算シフト式で復号します。

$$
q = (b \cdot 3^n) \bmod 256, \qquad \xi = \left\lfloor \frac{3 q}{256} \right\rfloor \in \{0, 1, 2\}, \qquad w = (\xi - 1) \cdot d
$$

- **`TQ2_0`**: 1 バイトに 4 個の 2-bit 値をパックし、$w = (((b \gg 2l) \mathbin{\&} 3) - 1) \cdot d$ で復号します。

---

## 3. CPU AVX2 と Vulkan `dp4a` での設計ポイント

1. **GPU 共有 LUT バッファ（17 KiB → 33 KiB）への `iq1s_grid` 統合**:
   - `amatsubame_iq_grid_packed_u32` のオフセット `4352..8447` に `iq1s_grid[2048]`（4,096 個の `uint32`）を追記しました。
   - `iq1s_grid` の各バイトは元から符号付き `int8`（`{-1, 0, +1}`）なので、GPU シェーダーでは符号展開なしにそのまま `dotPacked4x8EXT`（`dp4a`）へ投入できます。
2. **`dp4a` での $\Delta = \pm 0.125$ の厳密計算**:
   - 8 要素の重み $w_j = d_l (g_j + \Delta)$ と `Q8_1` 入力 $x_j = d_x q^{(x)}_j$ の内積は、追加のメモリ読み出しなしで以下のように分解できます。

$$
\sum_{j=0}^{7} w_j x_j = (d_l d_x) \left( \underbrace{\sum_{j=0}^{7} g_j q^{(x)}_j}_{\text{dp4a}(g, q^{(x)})} + \Delta \underbrace{\sum_{j=0}^{7} q^{(x)}_j}_{\text{dp4a}(\text{0x01010101}, q^{(x)})} \right)
$$

3. **AVX2 での $\Delta$ 整数吸収**:
   - CPU AVX2（`amatsubame_simd.c`）では $g_j + \Delta = \frac{1}{8}(8 g_j \pm 1)$ と書き換えることで、重みを厳密な `int8`（$\{-9, -7, -1, +1, +7, +9\}$）に吸収し、既存の `_mm256_maddubs_epi16` + `_mm256_madd_epi16` パイプラインをそのまま再利用しています。
4. **32 レーン完全対応の単一テンプレート（`ultralow_unpack.glsl`）**:
   - `TQ1_0` の 3 領域（`0..159`・`160..239`・`240..255`）および `TQ2_0` の 2 半部（`0..127`・`128..255`）は、すべて `laneId * 8 .. laneId * 8 + 7` の 8 要素スライスへ綺麗に写像できます。これにより Baseline（`linear_ultralow.comp`）と `dp4a` / Indirect MoE（`linear_ultralow_dp4a.comp`）の 35 本の SPIR-V を 1 つの復号ロジックから生成しています。
