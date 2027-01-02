# 署名・証明書・ストア API 自動化セットアップ手順（v1.0.0 配布ガイド）

`amatsubame` `v1.0.0` のマルチプラットフォーム署名配布（macOS Direct DMG / Mac App Store / Windows Microsoft Store / Linux）と Store API 自動提出を有効化するために、作者（`@mitsuharu`）が一度だけ実施する設定手順をまとめたチェックリストです。

> [!TIP]
> **`v1.0.0` の基本運用方針**: 初回 `v1.0.0` は **Direct 署名配布（macOS Developer ID 公証 `.dmg`＋CLI `.tar.gz`、Windows Portable `.zip`、Linux `.deb`＋`.tar.gz`、全 OS 共通 Sigstore Attestations）** を主軸として公開します。Mac App Store / Microsoft Store への公式ストア提出は **オプトイン**（`ENABLE_STORE_AUTO_PUBLISH=true` または手動 `publish_stores=true` のみ稼働）になっており、通常リリースでは安全にスキップされます。将来ストア公開したくなったタイミングで、この手順書の Step 2-3 / Step 3 を進めるだけで有効化できます。

---

## 0. 配布チャネルと署名の全体像

| プラットフォーム | 配布チャネル | 成果物 | 署名 / 信頼方式 | コスト | 自動化方式 |
| --- | --- | --- | --- | --- | --- |
| **macOS (Apple Silicon)** | **Direct 配布**（GitHub / Homebrew） | `amatsubame-vX.Y.Z-macos-arm64.dmg`<br>`amatsubame-vX.Y.Z-macos-arm64.tar.gz` | Developer ID Application + Apple 公証（Notarization）+ Staple | Apple Developer Program 加入済み | `codesign` + `xcrun notarytool` + `xcrun stapler` |
| **macOS (Apple Silicon)** | **Mac App Store**（Studio GUI 版） | `amatsubame-vX.Y.Z-macos-arm64-mas.pkg` | Apple Distribution + Mac Installer Distribution + App Sandbox | 追加費用なし | `productbuild` + `xcrun altool --upload-app` |
| **Windows (x86_64)** | **Microsoft Store**（Studio + CLI） | `amatsubame-vX.Y.Z-windows-x86_64.msix` | **Microsoft Store による無料再署名**（SmartScreen 警告なし・`winget` 連携） | **無料**（個人開発者登録） | `makeappx.exe` + `msstore publish`（Partner Center API） |
| **Windows (x86_64)** | **Portable 配布**（GitHub / `winget`） | `amatsubame-vX.Y.Z-windows-x86_64.zip` | SHA-256 + GitHub Artifact Attestations（Sigstore） | 無料 | `package-release.ps1` + `actions/attest-build-provenance` |
| **Linux / Ubuntu (x86_64)** | **GitHub Releases / Homebrew** | `amatsubame_X.Y.Z_amd64.deb`<br>`amatsubame-vX.Y.Z-linux-x86_64.tar.gz` | SHA-256 + 任意 GPG 分離署名（`.asc`）+ GitHub Artifact Attestations | 無料 | `build-deb.sh` + `gpg` + `actions/attest-build-provenance` |

> [!NOTE]
> ストア配信版（Mac App Store / Microsoft Store）では、`Sources/AmatsubameCore/Distribution.swift` の自動判定によりアプリ内自己更新（`amatsubame update`・Studio UI の更新ボタン）が自動的に無効化され、ストアからの更新案内へ切り替わります。Mac App Store 版では設定・モデル・キャッシュの既定保存先も App Sandbox コンテナ内の `Application Support/amatsubame` へ自動切替されます。

---

## Step 1: GitHub Environment `release` の作成（必須・最初に行う）

署名用秘密鍵やストア API キーは **Repository Secrets ではなく、必ず Environment `release` の Secrets** として登録します。これにより、PR や任意ブランチから秘密鍵へアクセスされるリスクを防ぎます。

1. GitHub リポジトリの **Settings → Environments → New environment** を開く。
2. 名前を **`release`** として作成する。
3. **Deployment protection rules** を設定する：
   - **Required reviewers（推奨）**: `@mitsuharu` を追加（タグ push 後に GitHub 上で承認ボタンを押すまで署名・ストア提出ジョブが走らなくなります）。
4. **Deployment branches and tags** を **Selected branches and tags** に変更し、以下のルールを追加する：
   - Tag pattern: **`v*`**

---

## Step 2: Apple Developer / App Store Connect の設定（macOS 2 系統）

### 2-1. 3 種類の証明書を作成して `.p12` → Base64 化する

Mac 実機（キーチェーンアクセス）および [Apple Developer Certificates](https://developer.apple.com/account/resources/certificates/list) で以下 3 種類を作成・ダウンロードし、それぞれキーチェーンへ読み込んだうえで秘密鍵ごと `.p12` 形式で書き出します（パスワードはランダムな強固文字列を設定）。

1. **Direct 配布用**: `Developer ID Application` → `developer-id-app.p12`
2. **Mac App Store アプリ本体用**: `Apple Distribution` → `mas-app.p12`
3. **Mac App Store インストーラ用**: `Mac Installer Distribution`（旧称 `3rd Party Mac Developer Installer`）→ `mas-installer.p12`

書き出した `.p12` を macOS のターミナルで Base64 化します：

```bash
base64 -i developer-id-app.p12 | pbcopy   # -> MACOS_DIRECT_CERT_P12_BASE64
base64 -i mas-app.p12          | pbcopy   # -> MACOS_MAS_APP_CERT_P12_BASE64
base64 -i mas-installer.p12    | pbcopy   # -> MACOS_MAS_INSTALLER_CERT_P12_BASE64
```

### 2-2. App Store Connect API Key（`.p8`）を発行する（公証・MAS 提出で共通利用）

1. [App Store Connect](https://appstoreconnect.apple.com/) → **Users and Access → Integrations → App Store Connect API → Team Keys** を開く。
2. **Generate API Key**（名前例: `amatsubame-github-release`、Access: **`App Manager`**）を作成する。
3. 画面に表示される **Issuer ID** と **Key ID** を控え、`.p8` ファイル（1 回のみダウンロード可能）を安全な場所へ保存する。
4. `.p8` を Base64 化する：

```bash
base64 -i AuthKey_XXXXXXXXXX.p8 | pbcopy  # -> APPLE_API_KEY_P8_BASE64
```

### 2-3. Bundle ID・Provisioning Profile・App Store Connect アプリ登録

1. [Apple Developer Identifiers](https://developer.apple.com/account/resources/identifiers/list) で App ID を登録する：
   - Bundle ID: **`app.amatsubame.studio`**（別 ID にしたい場合は GitHub Environment Variable `MACOS_BUNDLE_ID` で上書き可能。Apple の Bundle ID は公開後に変更できないため初回登録時に確定させる）
   - Capabilities: 特別な追加権限は不要（App Sandbox / Network / User Selected File はエンタイトルメントで宣言済み）。
2. [Apple Developer Profiles](https://developer.apple.com/account/resources/profiles/list) で **Mac App Store Connect**（Distribution）用の Provisioning Profile を作成・ダウンロードし、Base64 化する：
   ```bash
   base64 -i Amatsubame_MAS.provisionprofile | pbcopy  # -> MACOS_MAS_PROVISIONING_PROFILE_BASE64
   ```
3. App Store Connect → **Apps → New App** で macOS アプリを 1 回だけ登録する：
   - Bundle ID: `app.amatsubame.studio` / カテゴリ: Developer Tools
   - サポート URL: `https://mitsuharu.github.io/amatsubame/#support`
   - プライバシーポリシー URL: `https://mitsuharu.github.io/amatsubame/privacy.html`（英語審査向けに `?lang=en` も利用可）
   - ※ GitHub Pages を有効化するには、リポジトリの **Settings → Pages → Build and deployment → Source** を **`GitHub Actions`** に設定してください（`.github/workflows/pages.yml` が `main` マージ時に自動デプロイします）。

> [!IMPORTANT]
> **Mac App Store 初回審査の挙動**: CI の `publish-mac-app-store` ジョブは `xcrun altool --upload-app` によりビルドを App Store Connect へ自動登録します。**初回リリース時のみ** App Store Connect の画面上でアプリ情報・スクリーンショット・年齢レーティングを保存し、「審査へ提出（Submit for Review）」を手動クリックしてください。

---

## Step 3: Microsoft Partner Center / Entra ID の設定（Windows Microsoft Store）

### 3-1. Microsoft Store 個人開発者アカウント作成（無料）

1. [Microsoft Partner Center](https://partner.microsoft.com/dashboard) で個人（Individual）開発者アカウントを登録し、本人確認（Identity Verification）を完了します（個人開発者アカウントは登録料無料）。
2. **アプリとゲーム → 新しい製品 → MSIX または PWA アプリ** を選び、アプリ名（例: `amatsubame`）を予約します。

### 3-2. 製品 ID（Publisher DN / Store ID）の確認

Partner Center の対象アプリ画面 → **製品管理 → 製品 ID（Product Identity）** を開き、以下 4 つの値を控えて GitHub Environment `release` の **Variables** に登録します：

- `Package/Identity/Name` → **`MSSTORE_PACKAGE_NAME`**（例: `12345MitsuharuEmoto.amatsubame`）
- `Package/Identity/Publisher` → **`MSSTORE_PUBLISHER`**（例: `CN=XXXXXXXX-XXXX-XXXX-XXXX-XXXXXXXXXXXX`）
- `Package/Properties/PublisherDisplayName` → **`MSSTORE_PUBLISHER_DISPLAY_NAME`**（例: `Mitsuharu Emoto`）
- `Store ID`（12 桁、例: `9NXXXXXXXXXX`） → **`MSSTORE_PRODUCT_ID`**

### 3-3. 初回のみ手動アップロード（Store API 自動化の前提）

Microsoft Store Submission API（`msstore` CLI）は、**Partner Center 上で初回の提出枠（Submission 1）が一度完了・登録されていること**を前提としています。

1. `MSSTORE_PACKAGE_NAME` / `MSSTORE_PUBLISHER` / `MSSTORE_PUBLISHER_DISPLAY_NAME` を設定した状態で、`release.yml`（またはローカル `.\Scripts\build-msix.ps1`）から生成された **`store-windows-msix` アーティファクト（`.msix`）** を取得する。
2. Partner Center の初回提出画面でその `.msix` をアップロードし、説明文・スクリーンショット・年齢レーティングを入力して初回提出する（Microsoft が審査通過後に自動で公式証明書による再署名を付与します）。
3. **`runFullTrust` 制限付き機能（Restricted Capability）の審査メモ記載例**（そのまま提出メモに流用可）：
   > `amatsubame` is a local LLM inference engine and desktop developer tool. It requires `runFullTrust` to access the local Vulkan GPU runtime, load user-chosen large GGUF model files (10–30 GB+) from local folders, run a localhost OpenAI-compatible HTTP server (`127.0.0.1`), and provide the `amatsubame.exe` CLI execution alias for developer tools. No user data is collected or transmitted to third parties.

### 3-4. Entra ID アプリ登録（2 回目以降の `msstore publish` 完全自動化）

初回提出が完了したら、API 自動提出用の Entra ID アプリを紐づけます：

1. Partner Center → **アカウント設定（歯車）→ ユーザー管理 → Microsoft Entra アプリケーション** を開く。
2. 新しい Entra アプリを作成（または既存アプリを関連付け）し、ロールに **`Manager`** を付与する。
3. Azure Portal（Microsoft Entra ID）で同アプリの **クライアント シークレット** を発行し、以下 4 値を控えて GitHub Environment `release` の **Secrets** に登録する：
   - **`MSSTORE_TENANT_ID`**（ディレクトリ / テナント ID）
   - **`MSSTORE_SELLER_ID`**（Partner Center アカウント設定 → 組織プロファイル → 法的情報 → 発行元 ID / Seller ID）
   - **`MSSTORE_CLIENT_ID`**（アプリケーション / クライアント ID）
   - **`MSSTORE_CLIENT_SECRET`**（発行したクライアント シークレットの値）

---

## Step 4: Linux GPG 署名 ＆ 公式 APT リポジトリ（`apt update` / `apt upgrade` 自動更新）の有効化

`GPG_PRIVATE_KEY` を設定すると、GitHub Releases の `SHA256SUMS.txt.asc` 付与に加えて、**Ubuntu 24.04（`noble`）/ 26.04（`resolute`）向けの署名付き APT リポジトリ**（`https://mitsuharu.github.io/amatsubame/apt/`）がリリースごとに自動公開されます。

さらに公開鍵をリポジトリの `Packaging/deb/amatsubame-archive-keyring.asc` としてコミットしておくと、ビルドされる `.deb` パッケージ自体に `/usr/share/keyrings/amatsubame.gpg` と `/etc/apt/sources.list.d/amatsubame.sources` が自動同梱され、`.deb` 導入済み環境も `sudo apt update && sudo apt upgrade` で自動更新できるようになります。

```bash
# 1. リリース・APT 署名専用の Ed25519 キーを作成（Ubuntu 26.04 の sqv 検証にも対応）
gpg --batch --passphrase '' --quick-generate-key \
  "amatsubame Release Signing Key <noreply@github.com>" ed25519 sign 3y

# 2. 作成したキーのフィンガープリントを確認
gpg --list-secret-keys --keyid-format LONG

# 3. 秘密鍵を GitHub Environment `release` の Secret `GPG_PRIVATE_KEY` へ登録
#    （パスフレーズを付けた場合は `GPG_PASSPHRASE` も併せて登録）
gpg --armor --export-secret-keys <KEY_FPR> | gh secret set GPG_PRIVATE_KEY --env release

# 4. 公開鍵をリポジトリへ配置して PR マージ（.deb へ自動同梱＆署名鍵一致検証に使用）
gpg --armor --export <KEY_FPR> > Packaging/deb/amatsubame-archive-keyring.asc
```

> [!NOTE]
> `release.yml` の `publish-apt-repo` ジョブは、`GPG_PRIVATE_KEY` の秘密鍵フィンガープリントと `Packaging/deb/amatsubame-archive-keyring.asc` の公開鍵フィンガープリントが完全一致することを検証してから公開するため、鍵の取り違えによる `apt update` 署名エラーを防ぎます。

---

## Step 5: GitHub Environment `release` の Secrets / Variables 完全一覧

GitHub リポジトリ → **Settings → Environments → `release`** に登録する項目の一覧です。

### Secrets（秘匿情報）

| Secret 名 | 対象 | 必須/任意 | 内容 / 形式 | 有効化される機能 |
| --- | --- | --- | --- | --- |
| `MACOS_DIRECT_CERT_P12_BASE64` | macOS Direct | 推奨 | `Developer ID Application` 証明書 `.p12` の Base64 | `.dmg` / CLI バイナリの Developer ID 署名 |
| `MACOS_DIRECT_CERT_PASSWORD` | macOS Direct | 推奨 | 上記 `.p12` のパスワード | 同上 |
| `APPLE_API_KEY_P8_BASE64` | macOS 共通 | 推奨 | App Store Connect API Key `.p8` の Base64 | Direct 公証（Notarization）＆ MAS 自動アップロード |
| `APPLE_API_KEY_ID` | macOS 共通 | 推奨 | API Key ID（10 桁英数字） | 同上 |
| `APPLE_API_ISSUER_ID` | macOS 共通 | 推奨 | API Issuer ID（UUID） | 同上 |
| `MACOS_MAS_APP_CERT_P12_BASE64` | Mac App Store | 任意 | `Apple Distribution` 証明書 `.p12` の Base64 | MAS サンドボックス `.app` 署名 |
| `MACOS_MAS_APP_CERT_PASSWORD` | Mac App Store | 任意 | 上記 `.p12` のパスワード | 同上 |
| `MACOS_MAS_INSTALLER_CERT_P12_BASE64` | Mac App Store | 任意 | `Mac Installer Distribution` 証明書 `.p12` の Base64 | MAS `.pkg` 署名 |
| `MACOS_MAS_INSTALLER_CERT_PASSWORD` | Mac App Store | 任意 | 上記 `.p12` のパスワード | 同上 |
| `MACOS_MAS_PROVISIONING_PROFILE_BASE64` | Mac App Store | 任意 | `.provisionprofile` の Base64 | MAS `.app` へのプロファイル埋め込み |
| `MSSTORE_TENANT_ID` | Microsoft Store | 任意 | Microsoft Entra ID テナント ID | `msstore publish` API 自動提出 |
| `MSSTORE_SELLER_ID` | Microsoft Store | 任意 | Partner Center Seller ID | 同上 |
| `MSSTORE_CLIENT_ID` | Microsoft Store | 任意 | Entra アプリ Client ID | 同上 |
| `MSSTORE_CLIENT_SECRET` | Microsoft Store | 任意 | Entra アプリ Client Secret | 同上 |
| `GPG_PRIVATE_KEY` | Linux / 共通 | 推奨 | ASCII Armor 形式の GPG 秘密鍵 | `SHA256SUMS.txt.asc` 生成 ＆ 署名付き APT リポジトリ（`noble`/`resolute`）自動公開 |
| `GPG_PASSPHRASE` | Linux / 共通 | 任意 | GPG 秘密鍵のパスフレーズ（無設定なら空可） | 同上 |
| `HOMEBREW_TAP_TOKEN` | Homebrew Tap | 推奨 | `mitsuharu/homebrew-tap` の `Contents: Read and write`・`Pull requests: Read and write` を付与した Fine-grained PAT | タグ push 時に `Formula/amatsubame.rb` 更新 PR を作成し自動マージ |
| `WINGET_PKGS_TOKEN` | Windows winget | 任意 | `mitsuharu/winget-pkgs` フォーク更新＋`microsoft/winget-pkgs` PR 作成権限を持つ PAT（`public_repo`） | タグ push 時に `microsoft/winget-pkgs` へ自動 PR 提出 |

### Variables（非秘匿の設定値）

| Variable 名 | 対象 | 既定値 | 内容 |
| --- | --- | --- | --- |
| `ENABLE_STORE_AUTO_PUBLISH` | ストア共通 | `false` | `true` にすると、`vX.Y.Z` タグ push 時に自動で Microsoft Store / Mac App Store 提出ジョブを実行する（初回提出完了後に `true` へ変更推奨。`false` でも手動 `workflow_dispatch` の `publish_stores=true` でいつでも実行可能） |
| `MACOS_BUNDLE_ID` | macOS 共通 | `app.amatsubame.studio` | `CFBundleIdentifier` を変更する場合のみ指定 |
| `MSSTORE_PACKAGE_NAME` | Microsoft Store | `mitsuharu.amatsubame` | Partner Center の `Package/Identity/Name` |
| `MSSTORE_PUBLISHER` | Microsoft Store | `CN=00000000-...` | Partner Center の `Package/Identity/Publisher`（必須: 初回 MSIX 生成前に実値へ更新） |
| `MSSTORE_PUBLISHER_DISPLAY_NAME` | Microsoft Store | `Mitsuharu Emoto` | Partner Center の `PublisherDisplayName` |
| `MSSTORE_PRODUCT_ID` | Microsoft Store | （空） | Partner Center の 12 桁 `Store ID`（`msstore publish` 実行に必須） |
| `MACOS_DIRECT_SIGN_IDENTITY` | macOS Direct | 自動検出 | 複数証明書が混在する場合のみ明示指定 |
| `MACOS_MAS_APP_SIGN_IDENTITY` | Mac App Store | 自動検出 | 同上 |
| `MACOS_MAS_INSTALLER_SIGN_IDENTITY` | Mac App Store | 自動検出 | 同上 |

---

## Step 6: リリース後の署名・証明検証コマンド

### 全プラットフォーム共通（GitHub Artifact Attestations / Sigstore）

```bash
gh attestation verify amatsubame-v1.0.0-linux-x86_64.tar.gz --repo mitsuharu/amatsubame
gh attestation verify amatsubame-v1.0.0-windows-x86_64.zip --repo mitsuharu/amatsubame
gh attestation verify amatsubame-v1.0.0-macos-arm64.dmg --repo mitsuharu/amatsubame
```

### macOS Direct（Developer ID 署名・公証・Staple 検証）

```bash
xcrun stapler validate amatsubame-v1.0.0-macos-arm64.dmg
codesign --verify --deep --strict --verbose=2 /Volumes/amatsubame*/Amatsubame.app
spctl --assess --type execute --verbose=4 /Volumes/amatsubame*/Amatsubame.app
```

### Linux GPG 署名検証（`GPG_PRIVATE_KEY` 設定時）

```bash
gpg --verify SHA256SUMS.txt.asc SHA256SUMS.txt
sha256sum -c --ignore-missing SHA256SUMS.txt
```
