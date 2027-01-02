# Packaging (`v1.0.0` マルチプラットフォーム配布パッケージ基盤)

このディレクトリと対応する `Scripts/` 配下の生成スクリプトは、`amatsubame` の全プラットフォーム配布（macOS Direct DMG / Mac App Store / Windows Microsoft Store MSIX / Windows winget / Ubuntu `.deb` / Homebrew Tap）向けのテンプレートと自動パッケージ化基盤です。

署名・証明書・ストア API 自動化のセットアップ手順は [docs/release-signing-and-stores.md](../docs/release-signing-and-stores.md)（および [docs/release.md](../docs/release.md)）を参照してください。

## 同梱ファイル一覧

| 対象 | テンプレート / 静的素材 | 生成スクリプト | 主な出力物 |
| --- | --- | --- | --- |
| **macOS Direct（`.dmg` + CLI `.tar.gz`）** | `Packaging/macos/Info.plist.template`<br>`Packaging/macos/Amatsubame-Direct.entitlements` | `Scripts/package-macos-release.sh --mode direct` | `dist/amatsubame-v<ver>-macos-arm64.dmg`<br>`dist/amatsubame-v<ver>-macos-arm64.tar.gz` |
| **Mac App Store（`.pkg`）** | `Packaging/macos/Info.plist.template`<br>`Packaging/macos/Amatsubame-MAS.entitlements` | `Scripts/package-macos-release.sh --mode mas` | `dist/amatsubame-v<ver>-macos-arm64-mas.pkg` |
| **Windows インストーラー（`.exe` / Inno Setup）** | `Packaging/windows/amatsubame.iss.template`<br>`Packaging/windows/amatsubame.rc` | `Scripts/build-windows-installer.ps1` | `dist/amatsubame-v<ver>-windows-x86_64-setup.exe` |
| **Windows Microsoft Store（`.msix`）** | `Packaging/msix/AppxManifest.xml.template` | `Scripts/build-msix.ps1` | `dist/amatsubame-v<ver>-windows-x86_64.msix` |
| **Windows `winget`** | `Packaging/winget/*.yaml.template` | `Scripts/generate-winget-manifest.ps1` | `dist/winget/manifests/m/mitsuharu/amatsubame/<ver>/` |
| **Ubuntu `.deb`（24.04 / 26.04）** | `Packaging/deb/control.template`<br>`Packaging/deb/amatsubame.desktop`<br>`Packaging/deb/amatsubame-archive-keyring.asc`（任意） | `Scripts/build-deb.sh` | `dist/amatsubame_<ver>_ubuntu24.04_amd64.deb`<br>`dist/amatsubame_<ver>_ubuntu26.04_amd64.deb` |
| **Ubuntu 署名付き APT リポジトリ** | — | `Scripts/build-apt-repo.sh` | `dist-apt/{amatsubame.gpg,dists/{noble,resolute}/,pool/}` |
| **Homebrew Formula（macOS + Linux）** | `Packaging/homebrew/amatsubame.rb.template` | `Scripts/generate-homebrew-formula.sh` | `dist/homebrew/Formula/amatsubame.rb` |

## ローカル検証コマンド例

```bash
# 1. macOS Direct (.tar.gz + .dmg) / MAS (.pkg)（非 macOS 環境では --stage-only で構造検証可能）
bash Scripts/package-macos-release.sh --tag v1.0.0 --bin-dir .build/release --mode direct --out-dir dist
bash Scripts/package-macos-release.sh --tag v1.0.0 --bin-dir .build/release --mode mas --out-dir dist

# 2. Ubuntu .deb 生成（--stage-only で非 Debian 環境でも検証可能、--apt-keyring 指定時は .sources も同梱）
bash Scripts/build-deb.sh --tag v1.0.0 --archive dist/amatsubame-v1.0.0-linux-x86_64.tar.gz --distro ubuntu26.04 --out-dir dist/deb

# 2b. Ubuntu 署名付き APT リポジトリ生成（--unsigned で署名なしドライラン可能）
bash Scripts/build-apt-repo.sh --out-dir dist/apt --deb noble:dist/deb/amatsubame_1.0.0_ubuntu24.04_amd64.deb --deb resolute:dist/deb/amatsubame_1.0.0_ubuntu26.04_amd64.deb --unsigned

# 3. Homebrew Formula 生成（SHA256SUMS.txt から macOS arm64 と Linux x86_64 の両ハッシュを自動抽出）
bash Scripts/generate-homebrew-formula.sh --version 1.0.0 --sha256-file dist/SHA256SUMS.txt --out-file dist/homebrew/Formula/amatsubame.rb
```

```powershell
# 4. Windows インストーラー生成（Inno Setup 6 の ISCC.exe を自動検出、-StageOnly でドライラン可能）
.\Scripts\build-windows-installer.ps1 -Tag "v1.0.0" -Archive "dist\amatsubame-v1.0.0-windows-x86_64.zip" -OutDir "dist"

# 5. Windows MSIX 生成（Windows SDK の makeappx.exe を自動検出、-StageOnly でドライラン可能）
.\Scripts\build-msix.ps1 -Tag "v1.0.0" -Archive "dist\amatsubame-v1.0.0-windows-x86_64.zip" -OutDir "dist"

# 6. Windows winget マニフェスト生成
.\Scripts\generate-winget-manifest.ps1 -Version "1.0.0" -Sha256File "dist\SHA256SUMS.txt" -OutDir "dist\winget"
```
