# GPU の Top-K を直接使う MoE

常駐層の1トークン処理では、ルーターの出力を GPU に残す。選択順位 s の重み開始位置は base + id[s] × stride。融合 gate/up は先頭位置だけが異なり、ストライドは融合行列全体のサイズになる。ゲートと up は同じ入力、down は順位ごとの入力を読む。最後に共有 Expert の出力に Σ weight[s] × output[s] を加える。

既存の7形式のシェーダーを EXPERT_ID 付きでもコンパイルし、Z 次元を選択順位に使う。連続性と32ビット範囲をロード時に検証し、非対応形式・オフロード・複数トークンでは従来経路を維持する。

[連続層分割](35-gpu-stages.md) と同条件で最後の Decode の待機回数は47から7（主6、副1）になった。40層の Top-K 読み戻しがなくなった。埋め込みのストリーム展開と PLE のホスト処理があるため、設計目標の2回には届いていない。

### Windows 実機比較

RTX 5060 Ti 16 GB × 2、Qwen4-35B-A3B-UD-Q4_K_M、FP32 KV。Unsloth Desktop 同梱の llama.cpp は b13171 (368fbb730)、CUDA、layer 分割、fit-target 1024 MiB。デスクトップ UI の通信・描画時間は含めない。

| 実装 | 枚数 | Prefill tok/s | Decode tok/s | Prefill ms | VRAM MiB | 電力 W | GPU 使用率 % |
|---|---:|---:|---:|---:|---:|---:|---:|
| amatsubame Vulkan | 1 | 170.67 | 33.60 | 375 | 14495 | 91.83 | 93 |
| amatsubame Vulkan | 2 | 164.10 | 44.30 | 390 | 10907 / 11837 | 59.53 / 63.49 | 76 / 86 |
| Unsloth llama-server | 1 | 211.30 | 58.89 | 303.11 | — | — | — |
| Unsloth llama-server | 2 | 602.93 | 94.42 | 106.15 | — | — | — |
| Unsloth llama-bench | 1 | 182.88 | 53.84 | 353.46 | 14222 | 80.28 | 98 |
| Unsloth llama-bench | 2 | 1215.88 | 94.39 | 52.85 | 10890 / 11304 | 69.57 / 82.18 | 100 / 100 |

- amatsubame bench は DMA、プロファイルと logits 保存あり、ウォームアップ1回後の単回。64入力＋64生成。1枚と2枚で先頭 logits 最大絶対差0、全生成 ID 一致。2枚の Decode は約1.32倍。別の2枚の単回では36.99 tok/s と振れがある。
- llama-server は同じ64入力 ID（1 + 17i）、greedy、キャッシュ再利用なし、64生成。初回を除く2回平均。先頭 ID は両実装とも82、2番目から amatsubame は11、llama.cpp は13。生成列が異なるため同一演算量の比較ではない。
- llama-bench は pp64 と tg64 を別々に3回測った平均。Prefill ms は入力処理時間で、ユーザーが観測する初回応答時間とは異なる。VRAM・電力・使用率は nvidia-smi で100 msごとにロードを含めて取得した GPU 別のピーク。各ピークは同時とは限らない。
