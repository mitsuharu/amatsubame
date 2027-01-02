#!/usr/bin/env bash
# Linux (x86_64) リリースアーカイブ（.tar.gz）と SHA-256 チェックサムを生成する。
# Swift 未導入の Linux 環境でも動作するよう、実行ファイル・SPIR-V バンドル・アイコンに加え
# Swift ランタイム共有ライブラリを amatsubame.lib/ へ同梱する。

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

TAG=""
BIN_DIR=""
OUT_DIR="${REPO_ROOT}/dist"
COMMIT=""
RUNTIME_LIB_DIR=""
ARCH="$(uname -m)"

usage() {
  cat <<'EOF'
Usage: Scripts/package-release.sh --tag <vX.Y.Z> --bin-dir <dir> [options]

Options:
  --tag <vX.Y.Z>           リリースバージョンタグ（必須）
  --bin-dir <dir>          ビルド済み amatsubame バイナリの格納ディレクトリ（必須）
  --out-dir <dir>          アーカイブ出力先（既定: ./dist）
  --commit <sha>           amatsubame.commit に記録する 40 桁コミット SHA
  --runtime-lib-dir <dir>  Swift ランタイム .so 探索元を明示指定（テスト用）
  --arch <arch>            アーキテクチャ表記（既定: uname -m）
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --tag) TAG="$2"; shift 2 ;;
    --bin-dir) BIN_DIR="$2"; shift 2 ;;
    --out-dir) OUT_DIR="$2"; shift 2 ;;
    --commit) COMMIT="$2"; shift 2 ;;
    --runtime-lib-dir) RUNTIME_LIB_DIR="$2"; shift 2 ;;
    --arch) ARCH="$2"; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *) echo "error: unknown option '$1'" >&2; exit 1 ;;
  esac
done

if [[ ! "${TAG}" =~ ^v[0-9]+\.[0-9]+\.[0-9]+$ ]]; then
  echo "error: --tag は vX.Y.Z 形式で指定してください（指定値: '${TAG}'）" >&2
  exit 1
fi
if [[ -z "${BIN_DIR}" || ! -x "${BIN_DIR}/amatsubame" ]]; then
  echo "error: 実行可能な amatsubame バイナリが見つかりません: ${BIN_DIR}/amatsubame" >&2
  exit 1
fi

if [[ -z "${COMMIT}" ]] && [[ -d "${REPO_ROOT}/.git" ]]; then
  COMMIT="$(git -C "${REPO_ROOT}" rev-parse HEAD 2>/dev/null || true)"
fi

STAGE_DIR="$(mktemp -d)"
trap 'rm -rf -- "${STAGE_DIR}"' EXIT

install -m 755 "${BIN_DIR}/amatsubame" "${STAGE_DIR}/amatsubame"

if [[ "${COMMIT}" =~ ^[0-9a-f]{40}$ ]]; then
  printf '%s\n' "${COMMIT}" > "${STAGE_DIR}/amatsubame.commit"
fi

for bundle_name in "amatsubame_AmatsubameVulkan.bundle" "amatsubame_AmatsubameVulkan.resources"; do
  if [[ -d "${BIN_DIR}/${bundle_name}" ]]; then
    cp -R "${BIN_DIR}/${bundle_name}" "${STAGE_DIR}/${bundle_name}"
  fi
done

mkdir -p "${STAGE_DIR}/assets"
for icon in "amatsubame-256.png" "amatsubame-512.png"; do
  if [[ -f "${REPO_ROOT}/Assets/Icons/${icon}" ]]; then
    install -m 644 "${REPO_ROOT}/Assets/Icons/${icon}" "${STAGE_DIR}/assets/${icon}"
  fi
done

# Swift ランタイム共有ライブラリを amatsubame.lib/ へ収集する。
# システム提供の libc / libvulkan / libcurl 等は各ディストリビューションのものを利用する。
mkdir -p "${STAGE_DIR}/amatsubame.lib"
if [[ -n "${RUNTIME_LIB_DIR}" ]]; then
  if [[ -d "${RUNTIME_LIB_DIR}" ]]; then
    cp -a "${RUNTIME_LIB_DIR}"/*.so* "${STAGE_DIR}/amatsubame.lib/" 2>/dev/null || true
  fi
elif command -v ldd >/dev/null 2>&1; then
  SWIFT_LIB_DIR=""
  if command -v swift >/dev/null 2>&1; then
    SWIFT_BIN_REAL="$(readlink -f "$(command -v swift)")"
    SWIFT_LIB_DIR="$(cd "$(dirname "${SWIFT_BIN_REAL}")/../lib/swift/linux" 2>/dev/null && pwd || true)"
  fi
  while IFS= read -r lib_path; do
    [[ -n "${lib_path}" && -f "${lib_path}" ]] || continue
    base_name="$(basename "${lib_path}")"
    if [[ -n "${SWIFT_LIB_DIR}" && "${lib_path}" == "${SWIFT_LIB_DIR}"/* ]] || \
       [[ "${base_name}" == libswift* || "${base_name}" == libFoundation* || \
          "${base_name}" == libdispatch* || "${base_name}" == libBlocksRuntime* || \
          "${base_name}" == lib_FoundationICU* || "${base_name}" == libicui18nswift* || \
          "${base_name}" == libicuucswift* || "${base_name}" == libicudataswift* ]]; then
      cp -L "${lib_path}" "${STAGE_DIR}/amatsubame.lib/${base_name}"
    fi
  done < <(ldd "${BIN_DIR}/amatsubame" 2>/dev/null | awk '/=> \//{print $3}')
fi

mkdir -p "${OUT_DIR}"
# mktemp -d は 0700 で作成されるため、root 展開時（.deb ビルド等）に一般ユーザーから参照不能になるのを防ぐ。
find "${STAGE_DIR}" -type d -exec chmod 755 {} +
chmod -R a+rX "${STAGE_DIR}"
chmod 755 "${STAGE_DIR}/amatsubame"
ARCHIVE_NAME="amatsubame-${TAG}-linux-${ARCH}.tar.gz"
ARCHIVE_PATH="${OUT_DIR}/${ARCHIVE_NAME}"
tar -czf "${ARCHIVE_PATH}" -C "${STAGE_DIR}" .

(
  cd "${OUT_DIR}"
  if command -v sha256sum >/dev/null 2>&1; then
    sha256sum "${ARCHIVE_NAME}" > "${ARCHIVE_NAME}.sha256"
  else
    shasum -a 256 "${ARCHIVE_NAME}" > "${ARCHIVE_NAME}.sha256"
  fi
)

echo "Packaged Linux release archive: ${ARCHIVE_PATH}"
cat "${OUT_DIR}/${ARCHIVE_NAME}.sha256"
