#!/usr/bin/env bash
# Homebrew Formula（amatsubame.rb）を生成するスクリプト（macOS Apple Silicon + Linux x86_64 両対応）。

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

VERSION=""
SHA256=""
MACOS_SHA256=""
SHA256_FILE=""
REPOSITORY="mitsuharu/amatsubame"
OUT_FILE="${REPO_ROOT}/dist/homebrew/Formula/amatsubame.rb"

usage() {
  cat <<'EOF'
Usage: Scripts/generate-homebrew-formula.sh --version <X.Y.Z> (--sha256 <hex> | --sha256-file <SHA256SUMS.txt>) [options]

Options:
  --version <X.Y.Z>        バージョン番号（先頭 v あり/なし両対応）
  --sha256 <64hex>         linux-x86_64.tar.gz の SHA-256
  --macos-sha256 <64hex>   macos-arm64.tar.gz の SHA-256（任意、--sha256-file 指定時は自動抽出）
  --sha256-file <file>     SHA256SUMS.txt から Linux / macOS アーカイブのハッシュを自動抽出
  --repository <owner/rep> GitHub リポジトリ（既定: mitsuharu/amatsubame）
  --out-file <path>        出力先 Formula パス（既定: dist/homebrew/Formula/amatsubame.rb）
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --version) VERSION="$2"; shift 2 ;;
    --sha256) SHA256="$2"; shift 2 ;;
    --macos-sha256) MACOS_SHA256="$2"; shift 2 ;;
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

extract_hash_from_file() {
  local target_asset="$1"
  local sums_file="$2"
  awk -v target="${target_asset}" '
    {
      fname = $2
      sub(/^\*/, "", fname)
      n = split(fname, parts, "/")
      if (parts[n] == target) { print tolower($1); exit }
    }
  ' "${sums_file}"
}

LINUX_ASSET="amatsubame-v${CLEAN_VERSION}-linux-x86_64.tar.gz"
MACOS_ASSET="amatsubame-v${CLEAN_VERSION}-macos-arm64.tar.gz"

if [[ -n "${SHA256_FILE}" ]]; then
  if [[ ! -f "${SHA256_FILE}" ]]; then
    echo "error: SHA256 ファイルが見つかりません: ${SHA256_FILE}" >&2
    exit 1
  fi
  if [[ -z "${SHA256}" ]]; then
    SHA256="$(extract_hash_from_file "${LINUX_ASSET}" "${SHA256_FILE}")"
  fi
  if [[ -z "${MACOS_SHA256}" ]]; then
    MACOS_SHA256="$(extract_hash_from_file "${MACOS_ASSET}" "${SHA256_FILE}")"
  fi
fi

SHA256_LOWER="$(printf '%s' "${SHA256}" | tr '[:upper:]' '[:lower:]')"
if [[ ! "${SHA256_LOWER}" =~ ^[0-9a-f]{64}$ ]]; then
  echo "error: 有効な Linux 64 桁 SHA-256 を取得できませんでした（値: '${SHA256_LOWER}'）" >&2
  exit 1
fi

MACOS_SHA256_LOWER="$(printf '%s' "${MACOS_SHA256}" | tr '[:upper:]' '[:lower:]')"
if [[ -n "${MACOS_SHA256_LOWER}" && ! "${MACOS_SHA256_LOWER}" =~ ^[0-9a-f]{64}$ ]]; then
  echo "error: 無効な macOS 64 桁 SHA-256 が指定されました（値: '${MACOS_SHA256_LOWER}'）" >&2
  exit 1
fi

mkdir -p "$(dirname "${OUT_FILE}")"
TEMPLATE_PATH="${REPO_ROOT}/Packaging/homebrew/amatsubame.rb.template"
# macOS 標準の BSD awk は -v 引数に改行を含められないため、単一行値のみを渡して
# awk 内部から on_macos ブロックを出力する（BSD awk / GNU awk / mawk 共通互換）。
awk \
  -v ver="${CLEAN_VERSION}" \
  -v repo="${REPOSITORY}" \
  -v linux_sha="${SHA256_LOWER}" \
  -v macos_sha="${MACOS_SHA256_LOWER}" \
  -v macos_asset="${MACOS_ASSET}" \
  '{
    gsub(/\{\{VERSION\}\}/, ver)
    gsub(/\{\{REPOSITORY\}\}/, repo)
    gsub(/\{\{LINUX_X86_64_SHA256\}\}/, linux_sha)
    if (index($0, "{{MACOS_BLOCK}}") > 0) {
      if (macos_sha != "") {
        printf "  on_macos do\n"
        printf "    on_arm do\n"
        printf "      url \"https://github.com/%s/releases/download/v%s/%s\"\n", repo, ver, macos_asset
        printf "      sha256 \"%s\"\n", macos_sha
        printf "    end\n"
        printf "  end\n\n"
      }
      sub(/\{\{MACOS_BLOCK\}\}/, "")
    }
    print
  }' "${TEMPLATE_PATH}" > "${OUT_FILE}"

echo "Generated Homebrew Formula: ${OUT_FILE}"
