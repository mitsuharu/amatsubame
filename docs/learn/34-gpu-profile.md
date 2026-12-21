# GPU 同期の計測と logits の比較

`AMATSUBAME_PROFILE=1` で forward 前後の Vulkan デバイス別カウンタ差分を標準エラーに出す。gpu はモデルが使用する順の番号。waitMs はフェンス待ち、xferMs はホスト転送 API の経過時間で待ちを含むため加算できない。KB は 1024 バイト。別リクエストとの混在を避けるには bench で測る。

`AMATSUBAME_BENCH_LOGITS` に未使用の出力パスを指定すると bench の前に同じプロンプトで追加の forward を実行し、最終位置の logits をネイティブ Float32 配列で保存する。追加実行でスラブが温まるため比較条件を統一する。

Windows、RTX 5060 Ti × 2、Qwen4-35B-A3B-UD-Q4_K_M、Vulkan、warmup 1、DMA。8 入力・16 生成で GPU 0 と両 GPU の max |logits₁ − logits₂| は全 248,320 要素で 0。先頭 ID 198 と生成列が一致し、CPU フォールバックも両方 0 回。単 GPU の hybrid-warmup でも同じ結果で、過去の 160 トークンの差はこの条件では再現していない。

64 入力・64 生成、2 枚で Prefill 157.25 tok/s、Decode 26.36 tok/s（単回）。最後の Decode の submit / wait は主 46 回、副 38 回、waitMs は 17.367 / 4.826、xferMs は 19.396 / 5.852。MoE の 19 層往復に加え他の同期も含まれる。
