# Packaging Preparation (`v1.0.0` 本配布に向けたパッケージ基盤)

このディレクトリと対応する `Scripts/` 配下の生成スクリプトは、`amatsubame` の主要パッケージマネージャ配布に向けた**テンプレート・生成スクリプト・ローカル検証基盤（準備）**です。

> [!IMPORTANT]
> 実際の外部公開・登録（`microsoft/winget-pkgs` への PR 提出、Homebrew Tap 公開、Ubuntu `.deb` / APT 配布）は **`v1.0.0` リリース時**に実施します。開発中（`v0.x`）は GitHub Releases プリビルドアーカイブと `amatsubame update --channel stable` を主配布経路とします。

## 同梱ファイル一覧

| 対象 | テンプレート / 静的素材 | 生成スクリプト | 主な出力物 |
| --- | --- | --- | --- |
| **Ubuntu `.deb`** | `Packaging/deb/control.template`<br>`Packaging/deb/amatsubame.desktop` | `Scripts/build-deb.sh` | `dist/amatsubame_<ver>_amd64.deb`（`/opt/amatsubame/`, `/usr/bin/amatsubame`, `.desktop`, アイコン） |
| **Windows `winget`** | `Packaging/winget/*.yaml.template` | `Scripts/generate-winget-manifest.ps1` | `dist/winget/manifests/m/mitsuharu/amatsubame/<ver>/`（version / installer / en-US / ja-JP YAML 4 ファイル） |
| **Homebrew Formula** | `Packaging/homebrew/amatsubame.rb.template` | `Scripts/generate-homebrew-formula.sh` | `dist/homebrew/Formula/amatsubame.rb` |

## ローカル検証コマンド例（配布せず生成のみ検証）

```bash
# 1. Ubuntu .deb 生成（事前パッケージ済みの Linux tar.gz から生成、--stage-only で非 Debian 環境でも検証可能）
bash Scripts/build-deb.sh --tag v1.0.0 --archive dist/amatsubame-v1.0.0-linux-x86_64.tar.gz --out-dir dist/deb

# 2. Homebrew Formula 生成
bash Scripts/generate-homebrew-formula.sh --version 1.0.0 --sha256-file dist/SHA256SUMS.txt --out-file dist/homebrew/Formula/amatsubame.rb
```

```powershell
# 3. Windows winget マニフェスト生成（v1.0.0 時に winget validate 確認後 winget-pkgs へ提出）
.\Scripts\generate-winget-manifest.ps1 -Version "1.0.0" -Sha256File "dist\SHA256SUMS.txt" -OutDir "dist\winget"
```
