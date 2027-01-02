#!/usr/bin/env bash
# Ubuntu / Debian 向け .deb パッケージをビルドする準備スクリプト（v1.0.0 本配布向け）。
# Scripts/package-release.sh が生成した Linux プリビルドアーカイブ（.tar.gz）または
# 展開済みディレクトリから /opt/amatsubame/ + /usr/bin/amatsubame + .desktop + アイコンを梱包する。

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

TAG=""
ARCHIVE=""
SOURCE_DIR=""
OUT_DIR="${REPO_ROOT}/dist"
ARCH="amd64"
DISTRO=""
STAGE_ONLY=0

usage() {
  cat <<'EOF'
Usage: Scripts/build-deb.sh --tag <vX.Y.Z> (--archive <linux.tar.gz> | --source-dir <dir>) [options]

Options:
  --tag <vX.Y.Z>        バージョンタグ（必須、例: v1.0.0）
  --archive <tar.gz>    package-release.sh で作成した Linux アーカイブ
  --source-dir <dir>    既に展開済みのバイナリ配置ディレクトリ
  --out-dir <dir>       .deb（または --stage-only 時のステージ）出力先（既定: ./dist）
  --arch <deb-arch>     Debian アーキテクチャ名（既定: amd64）
  --distro <label>      ディストリビューション識別子（任意、例: ubuntu24.04 / ubuntu26.04）
  --stage-only          dpkg-deb を実行せずパッケージツリー生成・control 検証のみ実施
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --tag) TAG="$2"; shift 2 ;;
    --archive) ARCHIVE="$2"; shift 2 ;;
    --source-dir) SOURCE_DIR="$2"; shift 2 ;;
    --out-dir) OUT_DIR="$2"; shift 2 ;;
    --arch) ARCH="$2"; shift 2 ;;
    --distro) DISTRO="$2"; shift 2 ;;
    --stage-only) STAGE_ONLY=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "error: unknown option '$1'" >&2; exit 1 ;;
  esac
done

if [[ -n "${DISTRO}" && ! "${DISTRO}" =~ ^[a-z0-9._-]+$ ]]; then
  echo "error: --distro に使用できない文字が含まれています: '${DISTRO}'" >&2
  exit 1
fi

if [[ ! "${TAG}" =~ ^v([0-9]+\.[0-9]+\.[0-9]+)$ ]]; then
  echo "error: --tag は vX.Y.Z 形式で指定してください（指定値: '${TAG}'）" >&2
  exit 1
fi
VERSION="${BASH_REMATCH[1]}"

if [[ -z "${ARCHIVE}" && -z "${SOURCE_DIR}" ]]; then
  echo "error: --archive または --source-dir のいずれかを指定してください" >&2
  exit 1
fi

WORK_DIR="$(mktemp -d)"
trap 'rm -rf -- "${WORK_DIR}"' EXIT

PKG_ROOT="${WORK_DIR}/pkg"
OPT_DIR="${PKG_ROOT}/opt/amatsubame"
mkdir -p "${PKG_ROOT}/DEBIAN" \
         "${OPT_DIR}" \
         "${PKG_ROOT}/usr/bin" \
         "${PKG_ROOT}/usr/share/applications" \
         "${PKG_ROOT}/usr/share/icons/hicolor/256x256/apps" \
         "${PKG_ROOT}/usr/share/icons/hicolor/512x512/apps"

if [[ -n "${ARCHIVE}" ]]; then
  if [[ ! -f "${ARCHIVE}" ]]; then
    echo "error: アーカイブが見つかりません: ${ARCHIVE}" >&2
    exit 1
  fi
  tar -xzf "${ARCHIVE}" -C "${OPT_DIR}"
else
  if [[ ! -d "${SOURCE_DIR}" ]]; then
    echo "error: ディレクトリが見つかりません: ${SOURCE_DIR}" >&2
    exit 1
  fi
  cp -a "${SOURCE_DIR}/." "${OPT_DIR}/"
fi

if [[ ! -f "${OPT_DIR}/amatsubame" ]]; then
  echo "error: ペイロード内に amatsubame 実行ファイルが見つかりません" >&2
  exit 1
fi
# tar 展開元アーカイブの ./ が 0700 等でも、root 所有の /opt/amatsubame を一般ユーザーが参照できるよう 755/a+rX へ正規化する。
find "${PKG_ROOT}" -type d -exec chmod 755 {} +
chmod -R a+rX "${OPT_DIR}"
chmod 755 "${OPT_DIR}/amatsubame"

# /usr/bin/amatsubame シンボリックリンク（rpath $ORIGIN/amatsubame.lib が実体解決で機能する）
ln -s /opt/amatsubame/amatsubame "${PKG_ROOT}/usr/bin/amatsubame"

install -m 644 "${REPO_ROOT}/Packaging/deb/amatsubame.desktop" \
  "${PKG_ROOT}/usr/share/applications/amatsubame.desktop"

if [[ -f "${REPO_ROOT}/Assets/Icons/amatsubame-256.png" ]]; then
  install -m 644 "${REPO_ROOT}/Assets/Icons/amatsubame-256.png" \
    "${PKG_ROOT}/usr/share/icons/hicolor/256x256/apps/amatsubame.png"
fi
if [[ -f "${REPO_ROOT}/Assets/Icons/amatsubame-512.png" ]]; then
  install -m 644 "${REPO_ROOT}/Assets/Icons/amatsubame-512.png" \
    "${PKG_ROOT}/usr/share/icons/hicolor/512x512/apps/amatsubame.png"
fi

INSTALLED_SIZE_KB="$(du -sk "${PKG_ROOT}/opt" | awk '{print $1}')"
INSTALLED_SIZE_KB="${INSTALLED_SIZE_KB:-1024}"

sed -e "s/{{VERSION}}/${VERSION}/g" \
    -e "s/{{ARCH}}/${ARCH}/g" \
    -e "s/{{INSTALLED_SIZE_KB}}/${INSTALLED_SIZE_KB}/g" \
    "${REPO_ROOT}/Packaging/deb/control.template" \
    > "${PKG_ROOT}/DEBIAN/control"
chmod 644 "${PKG_ROOT}/DEBIAN/control"

# インストール・削除直後にアプリ一覧とアイコンキャッシュへ即時反映させる。
for hook in postinst postrm; do
  cat > "${PKG_ROOT}/DEBIAN/${hook}" <<'EOF'
#!/bin/sh
set -e
if command -v update-desktop-database >/dev/null 2>&1; then
  update-desktop-database -q /usr/share/applications || true
fi
if command -v gtk-update-icon-cache >/dev/null 2>&1; then
  gtk-update-icon-cache -q -f -t /usr/share/icons/hicolor || true
fi
exit 0
EOF
  chmod 755 "${PKG_ROOT}/DEBIAN/${hook}"
done

mkdir -p "${OUT_DIR}"

if [[ -n "${DISTRO}" ]]; then
  PACKAGE_BASENAME="amatsubame_${VERSION}_${DISTRO}_${ARCH}"
else
  PACKAGE_BASENAME="amatsubame_${VERSION}_${ARCH}"
fi

if [[ "${STAGE_ONLY}" -eq 1 ]]; then
  STAGE_OUT="${OUT_DIR}/${PACKAGE_BASENAME}_stage"
  rm -rf "${STAGE_OUT}"
  cp -a "${PKG_ROOT}" "${STAGE_OUT}"
  echo "Staged Debian package tree: ${STAGE_OUT}"
  exit 0
fi

if ! command -v dpkg-deb >/dev/null 2>&1; then
  echo "error: dpkg-deb が見つかりません。Ubuntu/Debian 上で実行するか --stage-only を使用してください。" >&2
  exit 1
fi

DEB_PATH="${OUT_DIR}/${PACKAGE_BASENAME}.deb"
dpkg-deb --build --root-owner-group "${PKG_ROOT}" "${DEB_PATH}"
dpkg-deb --info "${DEB_PATH}" >/dev/null
echo "Built Debian package: ${DEB_PATH}"
