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
- 必要に応じて [docs/roadmap.md](roadmap.md) の完了フェーズ見出しに `vX.Y.Z` を追記します。

---

## 2. リリース手順

### Step 1: バージョン更新 PR の作成とマージ

1. `main` 最新から作業用ブランチを作成します。
   ```sh
   git checkout main
   git pull origin main
   git checkout -b chore/release-X.Y.Z
   ```
2. `Sources/AmatsubameCore/AmatsubameCore.swift` の `AmatsubameInfo.version` を `"X.Y.Z"` へ更新します（必要に応じ `docs/roadmap.md` も更新）。
3. テストと差分チェックを実行します。
   ```sh
   git diff --check
   swift test
   ```
   > Windows で Vulkan SDK 導入環境の場合は `swift test -Xlinker "/LIBPATH:$env:VULKAN_SDK\Lib" --no-parallel` を使用します。
4. コミット（`Co-authored-by` 付与）→ push → PR 作成し、Ubuntu / Windows CI がすべて合格したことを確認してから `--merge`（merge commit）で `main` へマージします。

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

- `Build Linux x86_64 (Ubuntu 26.04)` 合格
- `Build Windows x86_64 (Vulkan)` 合格
- `Publish GitHub Release` 合格
- Release ページに以下 3 ファイルが添付されていること：
  - `amatsubame-vX.Y.Z-linux-x86_64.tar.gz`
  - `amatsubame-vX.Y.Z-windows-x86_64.zip`
  - `SHA256SUMS.txt`

---

## 3. 自動安全ガード（誤リリース防止）

- `.github/workflows/release.yml` の Linux / Windows 両スモークテストでは、実際にパッケージングしたスタンドアロンバイナリを実行し、`amatsubame --version` の出力が `amatsubame X.Y.Z`（タグ `vX.Y.Z` から先頭 `v` を除いた値）と完全一致するかを検証します。
- `AmatsubameCore.swift` の更新を忘れたままタグを打った場合、`publish` ジョブへ進む前にビルドジョブが失敗するため、バージョン不一致バイナリの公開を防げます。

---

## 4. プリビルド直接自己更新と `v1.0.0` パッケージマネージャ配布準備

### 4.1 プリビルド直接置換（`amatsubame update --channel stable`）

- `amatsubame update --channel stable`（または `--prebuilt`）は、GitHub Releases の `SHA256SUMS.txt` と OS 向けアーカイブ（`amatsubame-vX.Y.Z-{linux-x86_64.tar.gz,windows-x86_64.zip}`）を取得し、純 Swift SHA-256 検証後にバイナリとリソースを直接置換します（ソースリポジトリ未導入環境でも動作）。
- ソースビルド更新を明示したい場合は `--source` または `--repo <dir>`、`--channel nightly` を指定します。

### 4.2 `v1.0.0` 時のパッケージマネージャ配布手順（準備済み・`v1.0.0` で実施）

テンプレートと生成スクリプトは [Packaging/README.md](../Packaging/README.md) に整備済みです。`v1.0.0` リリースで `SHA256SUMS.txt` とアーカイブが公開された後、以下を実行して各チャネルへ配布します。

1. **Ubuntu `.deb`**: `bash Scripts/build-deb.sh --tag v1.0.0 --archive dist/amatsubame-v1.0.0-linux-x86_64.tar.gz --out-dir dist/deb` で `.deb` を生成し、`dpkg -i` で動作確認のうえ GitHub Release / APT リポジトリへ公開。
2. **Windows `winget`**: `.\Scripts\generate-winget-manifest.ps1 -Version 1.0.0 -Sha256File dist\SHA256SUMS.txt -OutDir dist\winget` で 4 ファイルを生成し、`winget validate` 通過後に `microsoft/winget-pkgs` へ PR 提出。
3. **Homebrew Tap**: `bash Scripts/generate-homebrew-formula.sh --version 1.0.0 --sha256-file dist/SHA256SUMS.txt --out-file Formula/amatsubame.rb` で Formula を生成し、`mitsuharu/homebrew-tap` へ公開。
