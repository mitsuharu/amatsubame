# リリース手順（Release Guide）

`amatsubame` の安定版リリース（`vX.Y.Z`）を行う際の手順書です。  
タグの push および GitHub Release の公開は取り消しにくい操作のため、必ず作者（@mitsuharu）の指示・確認のもとで実行してください。

---

## 1. バージョン管理の方針（Single Source of Truth）

- **アプリのバージョン番号は [Sources/AmatsubameCore/AmatsubameCore.swift](../Sources/AmatsubameCore/AmatsubameCore.swift) の `AmatsubameInfo.version` 1 箇所のみを唯一の定義元（Single Source of Truth）とします。**
- 以下の箇所は `AmatsubameInfo.version` を自動参照するため、リリース時に手動で書き換える必要はありません。
  - CLI 表示（`amatsubame --version` / `--help`）
  - `/api/about` API レスポンス
  - Studio WebUI（`Sources/AmatsubameServer/WebUI.swift` の `__AMATSUBAME_VERSION__` プレースホルダ）
  - ユニットテスト（`Tests/AmatsubameServerTests/OpenAIServerTests.swift`）
- **リリース時は必ず [docs/roadmap.md](roadmap.md) を更新**し、完了した Phase / パッチリリースの内容・PR 番号・バージョンタグ（`vX.Y.Z`）を記録します。あわせて [README.md](../README.md) と公式サイト（`site/index.html`・`site/app.js`）の導入手順・フォールバックバージョン表記を同期します。

---

## 2. リリース手順

### Step 1: バージョン更新 PR の作成とマージ

1. `main` 最新から作業用ブランチを作成します。
   ```sh
   git checkout main
   git pull origin main
   git checkout -b chore/release-X.Y.Z
   ```
2. `Sources/AmatsubameCore/AmatsubameCore.swift` の `AmatsubameInfo.version` を `"X.Y.Z"` へ更新します。
3. **必須ドキュメント・公式サイトの同期**:
   - [docs/roadmap.md](roadmap.md) に本リリースで完了した Phase / 変更内容・PR 番号・`vX.Y.Z` を追記します。
   - [README.md](../README.md) および `site/index.html` / `site/app.js` の導入手順・アセット名・フォールバックバージョン表記（`vX.Y.Z`）に漏れがないことを確認・更新します。
4. テストと差分チェックを実行します。
   ```sh
   git diff --check
   swift test
   ```
   > Windows で Vulkan SDK 導入環境の場合は `swift test -Xlinker "/LIBPATH:$env:VULKAN_SDK\Lib" --no-parallel` を使用します。
5. コミット（`Co-authored-by` 付与）→ push → PR 作成し、Ubuntu / Windows / macOS 全 3 OS の CI がすべて合格したことを確認してから `--merge`（merge commit）で `main` へマージします。

### Step 2: タグ付けと GitHub Release 公開

1. ローカルの `main` を最新へ同期します。
   ```sh
   git checkout main
   git pull origin main
   ```
2. 注釈付きタグを作成して push します。
   ```sh
   git tag -a vX.Y.Z -m "Release vX.Y.Z"
   git push origin vX.Y.Z
   ```
   - タグ `vX.Y.Z` を push すると、`.github/workflows/release.yml`（`Release Prebuilt Binaries`）が自動起動します。
3. 前回タグからの変更点をまとめたリリースノートを作成し、GitHub Release を公開します。
   ```sh
   gh release create vX.Y.Z --title "amatsubame vX.Y.Z" --notes-file release-notes.md
   ```
   - `release.yml` の `publish` ジョブは、既に同タグの GitHub Release が存在する場合 `gh release upload --clobber` でアセットのみを追記するため、カスタムのリリースノートを上書きしません。

### Step 3: プリビルド配布ワークフローとアセットの確認

`gh run list --workflow release.yml --limit 3` および `gh release view vX.Y.Z` で以下がすべて完了していることを確認します。

- `Build Linux x86_64 (Ubuntu 24.04)` / `Build Linux x86_64 (Ubuntu 26.04)` 合格（汎用 `.tar.gz` + Ubuntu 24.04 / 26.04 各 `.deb`）
- `Build Windows x86_64 (Vulkan + MSIX)` 合格（`.zip` + `-setup.exe` + `.msix` + `winget` マニフェスト）
- `Build macOS arm64 (Direct DMG + CLI + MAS PKG)` 合格（`.dmg` + `.tar.gz` + 証明書設定時は署名・公証・MAS `.pkg`）
- `Publish GitHub Release & Provenance` 合格（24.04 汎用 `.tar.gz` の 26.04 実機互換スモークテスト・Sigstore Artifact Attestations 付与・Homebrew Formula 生成）
- `Publish APT Repository (Ubuntu noble / resolute)` 合格（`GPG_PRIVATE_KEY` 設定時は `apt-repo` ブランチ更新＋`pages.yml` 合流デプロイにより `https://mitsuharu.github.io/amatsubame/apt/` を更新）
- Release ページに以下アセットが添付されていること：
  - `amatsubame-vX.Y.Z-linux-x86_64.tar.gz`
  - `amatsubame_X.Y.Z_ubuntu24.04_amd64.deb`
  - `amatsubame_X.Y.Z_ubuntu26.04_amd64.deb`
  - `amatsubame-vX.Y.Z-windows-x86_64-setup.exe`
  - `amatsubame-vX.Y.Z-windows-x86_64.zip`
  - `amatsubame-vX.Y.Z-macos-arm64.tar.gz`
  - `amatsubame-vX.Y.Z-macos-arm64.dmg`
  - `SHA256SUMS.txt`（GPG 設定時は `SHA256SUMS.txt.asc` も添付）
- ストア自動提出（`ENABLE_STORE_AUTO_PUBLISH=true` または手動 `publish_stores=true`）を有効化している場合は、`Publish to Microsoft Store (MSIX)` および `Upload to Mac App Store (App Store Connect)` の結果を確認します。

> 証明書・Apple 公証・Mac App Store / Microsoft Store API・署名付き APT リポジトリ自動化（`GPG_PRIVATE_KEY`）のセットアップ手順は [docs/release-signing-and-stores.md](release-signing-and-stores.md) を参照してください。

---

## 3. 自動安全ガード（誤リリース防止）

- `.github/workflows/release.yml` の Linux / Windows 両スモークテストでは、実際にパッケージングしたスタンドアロンバイナリを実行し、`amatsubame --version` の出力が `amatsubame X.Y.Z`（タグ `vX.Y.Z` から先頭 `v` を除いた値）と完全一致するかを検証します。
- `AmatsubameCore.swift` の更新を忘れたままタグを打った場合、`publish` ジョブへ進む前にビルドジョブが失敗するため、バージョン不一致バイナリの公開を防げます。

---

## 4. プリビルド直接自己更新と `v1.0.0` パッケージマネージャ配布準備

### 4.1 プリビルド直接置換（`amatsubame update --channel stable`）

- `amatsubame update --channel stable`（または `--prebuilt`）は、GitHub Releases の `SHA256SUMS.txt` と OS 向けアーカイブ（`amatsubame-vX.Y.Z-{linux-x86_64.tar.gz,windows-x86_64.zip,macos-arm64.tar.gz}`）を取得し、純 Swift SHA-256 検証後にバイナリとリソースを直接置換します（ソースリポジトリ未導入環境でも動作）。
- **ストア配信版（Mac App Store / Microsoft Store）** では、実行時に配布チャネルを自動判定してアプリ内自己更新を無効化し、各ストアアプリからの更新案内を表示します。
- ソースビルド更新を明示したい場合は `--source` または `--repo <dir>`、`--channel nightly` を指定します。

### 4.2 `v1.0.0` 時のパッケージマネージャ・ストア配布手順

テンプレートと生成スクリプトは [Packaging/README.md](../Packaging/README.md)、証明書・ストア API・GPG APT 署名自動化手順は [docs/release-signing-and-stores.md](release-signing-and-stores.md) に整備済みです。

1. **macOS Direct（`.dmg` / CLI `.tar.gz`）＆ Mac App Store（`.pkg`）**: `release.yml` の `build-macos` / `publish-mac-app-store` が Developer ID 署名・Apple 公証・Staple および App Store Connect への自動アップロードを実行。
2. **Windows Microsoft Store（`.msix`）**: `release.yml` の `build-windows` / `publish-microsoft-store` が Full-Trust MSIX（`AppExecutionAlias` 付）を生成し、`msstore publish` で Partner Center へ自動提出（Microsoft 無料再署名・`winget` 自動連携）。
3. **Ubuntu `.deb` ＆ 署名付き APT リポジトリ**: `release.yml` の `build-linux` で Ubuntu 24.04（`noble`）/ 26.04（`resolute`）向け `.deb` を自動ビルドして GitHub Release へ添付。`GPG_PRIVATE_KEY` 設定時は `publish-apt-repo` が署名付き APT リポジトリを `apt-repo` ブランチ経由で `https://mitsuharu.github.io/amatsubame/apt/` へ自動公開し、公開鍵（`Packaging/deb/amatsubame-archive-keyring.asc`）配置済みの場合は `.deb` へ `/etc/apt/sources.list.d/amatsubame.sources` と `/usr/share/keyrings/amatsubame.gpg` を自動同梱。
4. **Windows `winget`（Portable）**: `WINGET_PKGS_TOKEN` 設定時は `release.yml` の `publish-winget-pkgs` ジョブが `winget validate` 後に `microsoft/winget-pkgs` へ自動 PR 提出（未設定時は `package-manifests-winget` アーティファクトから手動提出可能）。
5. **Homebrew Tap（macOS arm64 + Linux x86_64）**: `HOMEBREW_TAP_TOKEN` 設定時は `release.yml` の `publish-homebrew-tap` ジョブが `mitsuharu/homebrew-tap` の `Formula/amatsubame.rb` を自動更新（未設定時は `package-manifests-homebrew` アーティファクトから反映）。
