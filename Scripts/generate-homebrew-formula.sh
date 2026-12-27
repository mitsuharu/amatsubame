#!/usr/bin/env bash
# Homebrew Formula（amatsubame.rb）を生成する準備スクリプト（v1.0.0 本配布向け）。

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

VERSION=""
SHA256=""
SHA256_FILE=""
REPOSITORY="mitsuharu/amatsubame"
OUT_FILE="${REPO_ROOT}/dist/homebrew/Formula/amatsubame.rb"

usage() {
  cat <<'EOF'
Usage: Scripts/generate-homebrew-formula.sh --version <X.Y.Z> (--sha256 <hex> | --sha256-file <SHA256SUMS.txt>) [options]

Options:
  --version <X.Y.Z>        バージョン番号（先頭 v あり/なし両対応）
  --sha256 <64hex>         linux-x86_64.tar.gz の SHA-256
  --sha256-file <file>     SHA256SUMS.txt から linux-x86_64.tar.gz のハッシュを自動抽出
  --repository <owner/rep> GitHub リポジトリ（既定: mitsuharu/amatsubame）
  --out-file <path>        出力先 Formula パス（既定: dist/homebrew/Formula/amatsubame.rb）
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --version) VERSION="$2"; shift 2 ;;
    --sha256) SHA256="$2"; shift 2 ;;
    --sha256-file) SHA256_FILE="$2"; shift 2 ;;
    --repository) REPOSITORY="$2"; shift 2 ;;
    --out-file) OUT_FILE="$2"; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *) echo "error: unknown option '$1'" >&2; exit 1 ;;
  esac
done

CLEAN_VERSION="${VERSION#v}"
if [[ ! "${CLEAN_VERSION}" =~ ^[0-9]+\.[0-9]+\.[0-9]+$ ]]; then
  echo "error: --version は X.Y.Z 形式で指定してください（指定値: '${VERSION}'）" >&2
  exit 1
fi

ASSET_NAME="amatsubame-v${CLEAN_VERSION}-linux-x86_64.tar.gz"
if [[ -z "${SHA256}" && -n "${SHA256_FILE}" ]]; then
  if [[ ! -f "${SHA256_FILE}" ]]; then
    echo "error: SHA256 ファイルが見つかりません: ${SHA256_FILE}" >&2
    exit 1
  fi
  SHA256="$(awk -v target="${ASSET_NAME}" '
    {
      fname = $2
      sub(/^\*/, "", fname)
      n = split(fname, parts, "/")
      if (parts[n] == target) { print tolower($1); exit }
    }
  ' "${SHA256_FILE}")"
fi

SHA256_LOWER="$(printf '%s' "${SHA256}" | tr '[:upper:]' '[:lower:]')"
if [[ ! "${SHA256_LOWER}" =~ ^[0-9a-f]{64}$ ]]; then
  echo "error: 有効な 64 桁 SHA-256 を取得できませんでした（値: '${SHA256_LOWER}'）" >&2
  exit 1
fi

mkdir -p "$(dirname "${OUT_FILE}")"
ESCAPED_REPO="$(printf '%s' "${REPOSITORY}" | sed 's/[&/]/\\&/g')"
sed -e "s/{{VERSION}}/${CLEAN_VERSION}/g" \
    -e "s/{{REPOSITORY}}/${ESCAPED_REPO}/g" \
    -e "s/{{LINUX_X86_64_SHA256}}/${SHA256_LOWER}/g" \
    "${REPO_ROOT}/Packaging/homebrew/amatsubame.rb.template" \
    > "${OUT_FILE}"

echo "Generated Homebrew Formula: ${OUT_FILE}"
