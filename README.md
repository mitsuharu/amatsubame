<p align="center">
  <img src="Assets/Icons/amatsubame-256.png" alt="amatsubame icon" width="112" />
</p>

# amatsubame

Swift 6.x で一から設計・開発する、クロスプラットフォーム対応のローカル LLM 推論エンジン 兼 Studio アプリです。
最初のターゲットモデルは **`Qwen4-35B-A3B`**（テキスト推論優先）とし、**64 GB RAM + 12 GB VRAM（RTX 4070）** クラスのコンシューマ環境で高速に動かすための階層オフロード・AVX2 SIMD ハイブリッド MoE・Vulkan Compute バックエンド（`dp4a` / Subgroup / 結合射影融合）を独自実装しています。

あわせて、LLM 推論エンジンの内部構造（量子化、Hybrid Attention、Hyper-Connections、MoE、Engram/PLE オフロード、GPU カーネル、OpenAI 互換ストリーミング API・ツール呼び出し）を実装しながら学べる教材（`docs/learn/`）として整備しています。

## amatsubame Studio（ブラウザアプリ UI）

モデルパスを指定せずに起動でき、ブラウザ上で **モデルの検索・ダウンロード（Hugging Face）・動的読み込み／アンロード・推論パラメータ設定・リアルタイムチャット・リアルタイムモニター・マルチハーネス設定コピー・ライト／ダークテーマ切替** まで完結します。既存の CLI と他 PC から接続できる OpenAI 互換ローカルサーバー機能もそのまま維持しています。

![amatsubame Studio チャット画面](docs/images/studio-chat.png)

**モニター**（`http://127.0.0.1:8080/#monitor`）では、`nvidia-smi` の GPU 番号ごとに使用率、VRAM 使用量と容量、消費電力、温度を表示します。数値は他のアプリも含む GPU 全体の値です。グラフは初回に VRAM 使用量が最大の GPU を選び、番号を切り替えると使用率・VRAM 使用率・電力上限に対する割合を確認できます。グラフの選択は推論先を変更しません。

**CPU フォールバック**は、MoE Expert の処理を CPU に振り分けた累計回数と直近のサンプル間の毎秒回数です。最初の計測や統計が取得できない項目は `--` と表示します。推論速度と合わせて確認してください。

### 推論に使う GPU を選ぶ

Studio の「エンジン・API」で計算バックエンドを `auto` または `vulkan` にすると、`nvidia-smi` で UUID を取得できた NVIDIA GPU ごとにスイッチが表示されます。「設定を保存」で次回読み込みから適用し、「この設定で現在モデルを再読み込み」で現在のモデルにも適用できます。

![推論に使う GPU の選択](docs/images/studio-gpu-selection.png)

- **全台オン（既定）**では、読み込み時に空き VRAM が最も多い GPU を優先します。1 台の予算に収まればその 1 台だけを使い、足りなければTransformer 層を連続した範囲に分けて各 GPU に配置します。合計予算に収まるときは、スラブ数の明示指定がなければ全層を常駐させます。実際の配置は画面上部の backend 欄で確認できます。
- **1 台のみオン**では、選択した GPU だけを使います。GPU を使わない場合は `cpu` を選んでください。選択は設定ファイルの `engine.gpu_uuids` に保存され、未指定の場合は全台が候補です。
- 配置は読み込み時に決まります。副 GPU とのデータ転送が増えるため、速度はモデルと環境によって変わります。詳細は [連続層分割](docs/learn/35-gpu-stages.md) を参照してください。

<details>
<summary>モニター画面 / モデル管理・ダウンロード画面 / エンジン・ハーネス設定画面を見る</summary>

![amatsubame Studio パフォーマンスモニター画面](docs/images/studio-multi-gpu.png)

![amatsubame Studio モデル管理・DL 画面](docs/images/studio-models.png)

![amatsubame Studio マルチハーネス設定画面](docs/images/studio-harness.png)

</details>

## 主な特徴

- **Swift 6.x クロスプラットフォーム**: Linux（Ubuntu 26.04 LTS）・Windows（Vulkan Compute）および **macOS（Apple Silicon Metal GPU・Unified Memory ゼロコピー常駐）** に対応。
- **高速 Vulkan / Metal + AVX2 ハイブリッド推論エンジン**:
  - `VulkanBackend`: GPU 常駐 KV/SSM・ハードウェア `dp4a` 量子化行列積・4-warp 高占有率 GEMV・GGUF 結合射影ゼロコピー共有・VRAM アリーナ自動スラブ配置・GPU/CPU 非同期オーバーラップ。
  - `MetalBackend`（macOS Apple Silicon）: `mmap -> MTLBuffer(bytesNoCopy:)` ゼロコピーロード（0.3〜0.5 秒）・全 18 量子化形式対応・適応 SIMD GEMV・融合 HC/MoE・テンプレート特殊化 `simdgroup_half8x8` Dense / Grouped MoE Prefill・ゼロバリア GatedDeltaNet / FlashAttention。Apple M5（32 GiB）実測で `Qwen4-35B-A3B-UD-IQ2_M` **`tg64 = 38.1 tok/s` / `pp2048 = 350.9 tok/s`**、`UD-Q4_K_M` **`tg64 = 30.9 tok/s`（`llama.cpp` 比 91%）/ MTP `draft=3` `42.3 tok/s`（`llama.cpp` 非 MTP 比 125%）**。
  - RTX 4070（12 GB VRAM）+ Ryzen 7 5700X（64 GB RAM）での `Qwen4-35B-A3B-UD-Q4_K_M` 実測: **`pp64 = 152.79 tok/s`**、**`tg16 = 37.1〜38.5 tok/s`**（単発ピーク `45.0 tok/s`）。
- **Qwen4 固有構造へのネイティブ対応**:
  - 4 ストリーム Hyper-Connections（`hc_count=4`）、Hybrid Attention 40 層（GatedDeltaNet 30 層 + Qwen Sparse Attention 10 層）、256 エキスパート MoE（Top-8 + Shared Expert）、Engram / PLE ゼロ VRAM オフロード、MTP 投機的デコード、GGUF v3（`Q8_0` / `Q4_K` / `Q5_K` / `Q6_K` / `IQ4_NL` / `IQ4_XS`）＆ Safetensors 対応。
- **OpenAI 互換 API & マルチモーダル・エージェントハーネス対応（Codex CLI / `dsh` / OpenCode 等）**:
  - `/v1/models`、`/v1/chat/completions`（SSE ストリーミング・`reasoning_content`・**`image_url` マルチモーダル入力**・OpenAI `tools` / `tool_calls` / `role: "tool"` / `tool_call_id` 順序整列・マルチターン履歴再生）、**`/v1/responses`（OpenAI Responses API・名前付き SSE・`input_image`・`function_call` / `function_call_output`・`previous_response_id` 連鎖・`GET/DELETE /v1/responses/{id}`）**、`GET /api/harness/configs`、`amatsubame harness-config`。
  - **Qwen4 マルチモーダル（Vision）対応**: 同梱または近傍の `mmproj-*.gguf` を自動検出（`--mmproj` で明示指定可）し、純 Swift 画像デコーダ（PNG / JPEG / BMP / PPM）と 27 層 ViT Vision Encoder で画像認識推論を実行。Studio チャットのドラッグ＆ドロップ・ファイル添付・ペースト、および `amatsubame run <model> --image <img.png> --prompt "..."` に対応。
- **Studio Web アプリ & ワンコマンド導入**:
  - `amatsubame app` で待機起動＋ブラウザ自動起動。`Scripts/install.sh`（Linux/macOS）および `Scripts/install.ps1`（Windows）で CLI とデスクトップランチャーを一括導入可能。

## かんたん導入（インストーラー / パッケージ / ワンコマンド）

公式サイト（[https://mitsuharu.github.io/amatsubame/](https://mitsuharu.github.io/amatsubame/)）および [GitHub Releases](https://github.com/mitsuharu/amatsubame/releases/latest) から、Swift 環境不要の配布パッケージ（macOS `.dmg`・Windows `-setup.exe`・Ubuntu 24.04 / 26.04 `.deb`）をそのまま導入できます。

### macOS（Apple Silicon Metal 対応）

- **Direct `.dmg` インストーラー（おすすめ）**: GitHub Releases から `amatsubame-vX.Y.Z-macos-arm64.dmg`（Developer ID 署名・Apple 公証済み）をダウンロードし、`Amatsubame.app` を `Applications` へドラッグして起動します。
- **Homebrew（CLI / サーバー）**: `brew install mitsuharu/tap/amatsubame`

> **macOS（Apple Silicon）についての補足**: macOS 14+（Xcode 26 / Swift 6）では **`MetalBackend` が既定（`--backend auto` で自動選択、`--backend metal` で明示指定可）** として動作し、Unified Memory のゼロコピー `mmap` マッピングにより `Qwen4-35B-A3B` を 0.3〜0.5 秒で GPU 常駐推論できます。macOS 向けの開発・テスト手順は [docs/macos-development.md](docs/macos-development.md) と [docs/setup.md](docs/setup.md) を参照してください。

### Linux（Ubuntu 24.04 LTS / 26.04 LTS）

- **Ubuntu `.deb` パッケージ（おすすめ）**: GitHub Releases からお使いの LTS に合う `.deb` を取得して導入します（`/usr/bin/amatsubame` とアプリ一覧の「amatsubame Studio」ランチャーを自動登録）。

```sh
# Ubuntu 26.04 LTS
curl -fsSLO https://github.com/mitsuharu/amatsubame/releases/download/v1.0.5/amatsubame_1.0.5_ubuntu26.04_amd64.deb
sudo apt install ./amatsubame_1.0.5_ubuntu26.04_amd64.deb

# Ubuntu 24.04 LTS
curl -fsSLO https://github.com/mitsuharu/amatsubame/releases/download/v1.0.5/amatsubame_1.0.5_ubuntu24.04_amd64.deb
sudo apt install ./amatsubame_1.0.5_ubuntu24.04_amd64.deb
```

> **APT リポジトリによる自動更新（`sudo apt update && sudo apt upgrade`）**: 公式 GPG 鍵が有効化されたリリース以降の `.deb` には `/usr/share/keyrings/amatsubame.gpg` と `/etc/apt/sources.list.d/amatsubame.sources`（`https://mitsuharu.github.io/amatsubame/apt`）が自動同梱されます。初回導入後は通常の `sudo apt update && sudo apt upgrade` で更新を取得できます（有効化手順は [docs/release-signing-and-stores.md](docs/release-signing-and-stores.md) Step 4 を参照）。

- **リポジトリのワンコマンドスクリプト（`./Scripts/install.sh`）**: リポジトリ直下で通常ユーザーで実行します。Ubuntu では不足したビルド環境を確認のうえ `y` で自動導入（`dpkg-query` + `apt-get` + `swiftly` で Swift 6.4.4 導入）できます。確認省略は `--install-dependencies`、`--skip-build` でも配置元確認のため Swift が必要です。

```sh
# プリビルド安定版を導入（Swift ビルド環境不要・SHA-256 検証付き・x86_64 Linux）
./Scripts/install.sh --prebuilt --update-path
# ソースからビルドして導入する場合:
./Scripts/install.sh --update-path
# 既存のモデルフォルダを最初から登録したい場合:
./Scripts/install.sh --models-dir /mnt/data/llm-models --update-path
# 他 PC からも接続できる LAN 共有モードでランチャー登録したい場合:
./Scripts/install.sh --models-dir /mnt/data/llm-models --lan --update-path
```

インストール後は、Ubuntu のアプリケーションメニューから **「amatsubame Studio」** を起動するか、ターミナルから次を実行します。

```sh
amatsubame app                                  # Studio を独立デスクトップウィンドウで起動（--browser で既定ブラウザ起動）
amatsubame app --tray                           # システムトレイ常駐モードで起動（ウィンドウを閉じても裏で稼働・Ctrl+Alt+A で即呼び出し）
amatsubame serve --tray --no-open               # ウィンドウを開かずトレイ常駐 API サーバーとして待機（--tray-hotkey none でホットキー無効）
amatsubame serve --host 0.0.0.0 --port 8080     # 他 PC からも接続可能な LAN OpenAI API サーバー起動
amatsubame dsh-config --host 127.0.0.1 --port 8080  # DeepSeek ハーネス (~/.dsh/settings.yaml) 設定を出力
```

### Windows

GitHub Releases から **Windows インストーラー（`amatsubame-vX.Y.Z-windows-x86_64-setup.exe`）** をダウンロードして実行すると、管理者権限不要でスタートメニュー（「amatsubame Studio」）・アンインストーラー・ユーザー `PATH` が自動登録され、そのまま Studio を起動できます。Portable 版（`amatsubame-vX.Y.Z-windows-x86_64.zip`）を展開して `amatsubame.exe` をダブルクリックしても起動します。

リポジトリから PowerShell スクリプトで導入する場合は次のコマンドを実行します。C++ ビルドツールと Windows SDK、Swift、Vulkan SDK の不足分が表示されたら、`y` を入力すると [winget](https://learn.microsoft.com/ja-jp/windows/package-manager/winget/) で順に導入します。管理者権限や使用許諾の確認が表示される場合があります。導入後は環境変数を読み直し、再検出に成功するとビルドに進みます。

```powershell
# プリビルド安定版を導入（Swift / Visual Studio Build Tools 不要・SHA-256 検証付き・x86_64 Windows）
.\Scripts\install.ps1 -Prebuilt
# ソースからビルドして導入する場合:
.\Scripts\install.ps1
# スクリプトの導入確認を省略する場合
.\Scripts\install.ps1 -InstallDependencies
# モデルディレクトリ指定・LAN 公開を有効にする場合:
.\Scripts\install.ps1 -ModelsDir "D:\llm-models" -Lan
```

> プリビルドバイナリおよびインストーラーは安定版タグ（`vX.Y.Z`）のリリース時に GitHub Releases へ公開されます（`SHA256SUMS.txt` で検証）。ミラー先や別ストレージを利用する場合は環境変数 `AMATSUBAME_RELEASE_BASE_URL` でダウンロードベース URL を差し替えられます。

スタートメニューに **「amatsubame Studio」** ショートカットが作成され、新しいターミナルから `amatsubame` コマンドが利用可能になります。

### アンインストール

`~/.amatsubame/` 配下の設定・保存済みチャット履歴・ダウンロード済みモデルファイルや、導入済みの開発ツール（Swift / Vulkan SDK 等）は削除されません。

- **Windows インストーラー版**: Windows の **「設定 → アプリ → インストールされているアプリ」** から **amatsubame Studio** をアンインストールするか、ターミナルから `amatsubame uninstall`（`--yes` でサイレント実行）を実行します。
- **Ubuntu `.deb` 版**: `sudo apt remove amatsubame`
- **macOS `.app` 版**: `Applications` フォルダから `Amatsubame.app` をゴミ箱へ移動します（Homebrew 版は `brew uninstall amatsubame`）。
- **スクリプト導入版**:

```sh
amatsubame uninstall                  # 確認プロンプト付きでアンインストール（--yes で確認省略）
# またはリポジトリ直下で:
./Scripts/install.sh --uninstall      # Linux / macOS
.\Scripts\install.ps1 -Uninstall      # Windows PowerShell
```

## エージェントハーネスとの連携（dsh / Codex CLI / OpenCode / Continue / Aider / Cline）

`amatsubame` は OpenAI 互換 API（`/v1/chat/completions` および **OpenAI Responses API `/v1/responses`**、`tools` / `tool_calls` / `role: "tool"` / `reasoning_content`）に対応しているため、ハーネス本体を組み込むのではなく、お使いのハーネスの設定ファイルを編集するだけで接続できます。

1. `amatsubame app` または `amatsubame serve --host 0.0.0.0` を起動し、モデルを読み込みます。
2. Studio UI の **「エンジン・API」** タブから対象ハーネス（**DeepSeek Harness (`dsh`) / OpenAI Codex CLI / OpenCode / Continue / Aider / Cline・Roo Code**）を選んで設定をコピーするか、CLI で出力します。

```sh
amatsubame harness-config dsh       # ~/.dsh/settings.yaml 用
amatsubame harness-config codex     # ~/.codex/config.toml 用（wire_api = "responses"）
amatsubame harness-config opencode  # opencode.json / ~/.config/opencode/opencode.json 用
amatsubame harness-config continue  # ~/.continue/config.yaml 用
amatsubame harness-config aider     # Aider 起動コマンド
amatsubame harness-config cline     # Cline / Roo Code 設定値
```

GPU 別の同期・転送計測（`AMATSUBAME_PROFILE=1`）と `bench` の数値比較は [GPU プロファイル](docs/learn/34-gpu-profile.md) を参照してください。Vulkan の常駐層では1トークンの MoE を GPU 内で処理します。[対応条件と実測](docs/learn/36-indirect-moe.md) も参照してください。

## アプリのアップデート（GitHub 最新版への更新）

Studio の「設定」→「更新を確認」で、実行ファイルの隣の `amatsubame.commit` に記録したビルド元と `origin/main` を比較します。ソースだけを pull しても導入済みの版は変わりません。「今すぐアップデート」は更新がある場合に有効になります。未確認・確認失敗・最新版・更新中は押せません。旧版やビルド省略で記録がない場合は、確認後に再インストールできます。

**Windows で従来版から移行する場合**は、初回だけサーバーを停止し、最新の `main` で `.\Scripts\install.ps1 -Update` を実行して Studio を起動してください。以降、設定画面から次の手順で更新できます。

1. 推論を終えてから「今すぐアップデート」を押します。別プロセスでビルドし、失敗した場合は現在のサーバーを維持します。
2. ビルド成功後、更新を要求したサーバーを停止し、実行ファイル・コミット記録・Vulkan リソースを差し替え、元の起動引数で再起動します。進行中の推論やメモリ上のモデル状態は引き継ぎません。
3. 元のポートで待受が始まったらページを再読み込みしてください。配置や起動に失敗した場合は旧版を復元して起動を試みます。接続が戻らない場合は `%USERPROFILE%\.amatsubame\update.log` を確認してください。

![最新版では更新ボタンが無効になる設定画面](docs/images/studio-update.png)

`Scripts/install.sh` または `Scripts/install.ps1` でインストールした環境では、**Stable（GitHub Releases の安定版リリースタグ・既定）** または **Nightly（`origin/main` の最新開発版）** の 2 チャネルから更新先を選び、1 コマンド（または Studio の「設定」タブ）で取得・再ビルド・再配置ができます（未コミットの変更がある場合は安全に中断します）。

```sh
amatsubame update                          # 設定中チャネル（既定: stable）で更新
amatsubame update --channel stable         # 安定版リリース（vX.Y.Z タグ）へ更新
amatsubame update --channel nightly        # 開発版（origin/main 最新）へ更新
# またはリポジトリ直下で:
./Scripts/install.sh --update --channel stable    # Linux / macOS
.\Scripts\install.ps1 -Update -Channel stable     # Windows PowerShell
```

Windows では Visual Studio の開発環境を初期化する前に Git の更新を行います。設定画面で `GIT_CONFIG_VALUE_0` などの不足が表示された場合は、起動元から引き継いだ Git の設定が不完全です。サーバーを停止し、スタートメニューから新しく開いた PowerShell でリポジトリのルートに移動して `.\Scripts\install.ps1 -Update` を再実行してください。

## 開発環境の構築（導入ガイド）

詳細なチェック表やトラブルシューティングは [docs/setup.md](docs/setup.md) も参照してください。

### 1. Ubuntu 26.04 LTS（主開発環境）

#### (1) システムパッケージ（Vulkan 開発・シェーダーコンパイラ・C ビルド補助）

```sh
sudo apt update
sudo apt install -y \
  libvulkan-dev \
  vulkan-tools \
  vulkan-validationlayers \
  glslc \
  glslang-tools \
  spirv-tools \
  mesa-vulkan-drivers \
  clang \
  cmake \
  ninja-build \
  pkg-config \
  binutils-gold \
  libcurl4-openssl-dev \
  libxml2-dev \
  libpython3-dev \
  libz3-dev \
  unzip
```

#### (2) Swift 6.4 ツールチェーン（`swiftly` によるユーザー領域導入）

```sh
mkdir -p /tmp/swiftly-install && cd /tmp/swiftly-install
# IPv6 環境でタイムアウトする場合は -4 で IPv4 を明示する
curl -4 -fsSL "https://download.swift.org/swiftly/linux/swiftly-$(uname -m).tar.gz" | tar -xz
./swiftly init --assume-yes --quiet-shell-followup --skip-install
source "${SWIFTLY_HOME_DIR:-$HOME/.local/share/swiftly}/env.sh"
swiftly install 6.4.4 --use --assume-yes
rm -rf /tmp/swiftly-install

# Ubuntu デスクトップの通常ターミナル（非ログイン bash）でも swift が見つかるよう ~/.bashrc に追記
if ! grep -q "swiftly/env.sh" ~/.bashrc; then
  echo 'if [ -f "$HOME/.local/share/swiftly/env.sh" ]; then . "$HOME/.local/share/swiftly/env.sh"; fi' >> ~/.bashrc
fi
source ~/.bashrc
```

#### (3) Python 検証環境（Tier 2 PyTorch Golden Parity 用・任意）

システム Python を汚さず `uv` でプロジェクト配下（`Tools/reference/.venv`、Git 管理外）へ構築します。

```sh
uv venv --python 3.12 Tools/reference/.venv
uv pip install --python Tools/reference/.venv/bin/python torch safetensors numpy
# フィクスチャ再生成の例
Tools/reference/.venv/bin/python Tools/reference/generate_tiny_golden.py
```

#### (4) 導入確認コマンド

```sh
swift --version
swift format --version
vulkaninfo --summary
glslc --version
```

#### Ubuntu でインストールが途中で止まった場合

- **再起動待ち**（`/run/reboot-required`）を検出すると、依存環境の導入を中断します。Ubuntu の更新完了を確認し、作業を保存して再起動してから同じコマンドを実行してください。`--install-dependencies` でもこの確認は有効です。依存環境が揃っている場合はそのままビルドします。
- **apt のロック競合**では、失敗した `apt-get update` または `apt-get install` だけを 30 秒間隔で最大 3 回再試行します。競合が続く場合は自動更新や他のパッケージ管理ツールの処理が終わるのを待って再実行してください。ロックファイルは削除しないでください。
- **その他の apt エラー**では自動再試行せず、元の診断に加えて失敗した処理、終了コード、日本語の対処案内を表示します。終了コード `100` だけではロック競合と判断できません。パッケージ一覧の一部でも取得に失敗した場合は、古い一覧での導入を避けるため中断します。

### 2. Windows（クロスプラットフォーム対応対象）

#### インストールが途中で止まった場合

`install.ps1` は通常の PowerShell から Visual Studio の x64 開発環境を読み込み、Vulkan SDK のヘッダーとライブラリの場所を Swift に渡します。`link` が見つからない場合は、Visual Studio Installer で MSVC の x64 ビルドツールを確認してください。

- **再起動待ち**が表示された場合は Windows Update の進行状況を確認し、作業を保存して Windows を再起動してから同じコマンドを実行してください。依存環境が不足しているときだけ、導入確認前と各試行の直前に更新の再起動待ちを調べます。`-InstallDependencies` でもこの確認は省略しません。
- **別のインストールが進行中**（`1618` または winget の `-1978334974 / 0x8A150102`）の場合は、30 秒間隔で同じパッケージを最大 3 回再試行します。競合が続く場合は他のインストールの完了を待ち、解消しなければ再起動して再実行してください。
- 競合以外では自動再試行せず、パッケージ名、終了コード（10 進・16 進）、日本語の案内を表示します。不明な場合は直前の出力と [winget の終了コード一覧](https://github.com/microsoft/winget-cli/blob/master/doc/windows/package-manager/winget/returnCodes.md) を確認してください。

#### 手動で導入する場合

`winget` がない場合は Microsoft Store で「アプリ インストーラー」を導入するか、以下の手順で手動導入します。導入済みでも検出されない場合はターミナルを開き直してください。既存の Visual Studio に C++ や SDK が不足している場合は Visual Studio Installer の「変更」で追加できます。

1. **Visual Studio Build Tools 2022 / 2026**（「C++ によるデスクトップ開発」+ Windows SDK）を導入。
2. **Swift 6.4.x for Windows** を公式インストーラまたは `winget install Swift.Toolchain` で導入。
3. **[Vulkan SDK](https://vulkan.lunarg.com/sdk/home)** を導入し、`$env:VULKAN_SDK` が SDK のルートを指し、`glslc --version` が実行できることを確認。

自動導入には `Microsoft.VisualStudio.2022.BuildTools`、`Swift.Toolchain`、`KhronosGroup.VulkanSDK` を使います。Swift はコマンドの有無を確認し、バージョンは固定しません。`swift --version` で確認できます。`-SkipBuild` でもビルド先の取得に Swift が必要です。`-Uninstall` ではビルド環境を確認・削除しません。

## CLI クイックスタート（ビルド・テスト・実行）

```sh
# ビルド（デバッグ / リリース）
swift build
swift build -c release

# Tier 1 + Tier 2 テスト（全ユニットテスト + Tiny Qwen4 PyTorch Golden Parity）
swift test

# フォーマット検証
swift format lint --strict --recursive Sources Tests

# Studio アプリ待機起動（モデル管理・Hugging Face ダウンロード・チャット）
swift run amatsubame app --models-dir /mnt/data/llm-models

# モデル指定で OpenAI 互換 API サーバー起動（LAN 公開例）
swift run amatsubame serve /mnt/data/llm-models/Qwen4-35B-A3B-UD-Q4_K_M --host 0.0.0.0 --port 8080

# CLI 単発推論・ベンチマーク・モデル検査
swift run amatsubame inspect /mnt/data/llm-models/Qwen4-35B-A3B-UD-Q4_K_M
swift run amatsubame run /mnt/data/llm-models/Qwen4-35B-A3B-UD-Q4_K_M --backend auto --prompt "こんにちは！" --max-tokens 128
swift run amatsubame bench /mnt/data/llm-models/Qwen4-35B-A3B-UD-Q4_K_M --backend auto --prompt-tokens 64 --decode-tokens 16
```

## ドキュメント・学習教材

- [docs/setup.md](docs/setup.md): 開発環境構築・必要パッケージ一覧とトラブルシューティング
- [docs/architecture.md](docs/architecture.md): アーキテクチャ設計、`Qwen4-35B-A3B` 実仕様、**利用言語・外部依存ゼロ構成**、`ComputeBackend`・`VulkanBackend`・3 階層オフロード設計
- [docs/performance.md](docs/performance.md): 実機ベンチマーク履歴・`llama.cpp` 比較・最新ボトルネック内訳・標準計測手順
- [docs/roadmap.md](docs/roadmap.md): PR 分割ロードマップと次期計画（Phase X）
- [docs/release.md](docs/release.md): リリース手順（バージョン一元管理・タグ付け・プリビルド配布確認）
- [AGENTS.md](AGENTS.md): 開発ルール（Git / PR / CI / テスト / パフォーマンス記録・モデル使い分け方針）
- `docs/learn/`: PR と同期した技術解説シリーズ（`00-engine-overview.md` 〜 `98-fast-moe-router-and-warp-topk.md`）

## ライセンス

[MIT](LICENSE)
