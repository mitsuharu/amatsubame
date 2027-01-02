#!/usr/bin/env bash
# Ubuntu / Debian 向けの署名付き APT リポジトリ（dists/<suite>/ + pool/<suite>/ + amatsubame.gpg）を生成するスクリプト。
# Ubuntu 24.04 LTS（noble）と Ubuntu 26.04 LTS（resolute）のように同一パッケージ名・同バージョンで
# glibc 依存が異なる .deb を安全に共存させるため、スイート別に pool/ と dists/ を分離する。

set -euo pipefail

OUT_DIR=""
ARCH="amd64"
ORIGIN="amatsubame"
LABEL="amatsubame APT Repository"
DESCRIPTION="Official APT repository for amatsubame (local LLM inference engine)"
GPG_KEY_ID=""
EXPECTED_PUBKEY=""
UNSIGNED=0
declare -a DEB_SPECS=()

usage() {
  cat <<'EOF'
Usage: Scripts/build-apt-repo.sh --out-dir <dir> --deb <suite>:<path.deb> [--deb <suite>:<path.deb> ...] [options]

Options:
  --out-dir <dir>            APT リポジトリ出力先ディレクトリ（必須）
  --deb <suite>:<path.deb>   登録するスイート名と .deb ファイルパス（複数指定可、例: noble:dist/amatsubame_1.0.5_ubuntu24.04_amd64.deb）
  --arch <deb-arch>          Debian アーキテクチャ名（既定: amd64）
  --origin <name>            Release の Origin フィールド（既定: amatsubame）
  --label <name>             Release の Label フィールド（既定: amatsubame APT Repository）
  --gpg-key-id <id>          署名に使用する GPG 鍵 ID / フィンガープリント（未指定時は GNUPGHOME 内の先頭秘密鍵を使用）
  --expected-pubkey <path>   期待する公開鍵ファイル（.asc / .gpg）。秘密鍵のフィンガープリントと不一致なら失敗する
  --unsigned                 GPG 署名を省略してドライラン生成する（テスト用）
  -h, --help                 このヘルプを表示
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --out-dir) OUT_DIR="$2"; shift 2 ;;
    --deb) DEB_SPECS+=("$2"); shift 2 ;;
    --arch) ARCH="$2"; shift 2 ;;
    --origin) ORIGIN="$2"; shift 2 ;;
    --label) LABEL="$2"; shift 2 ;;
    --gpg-key-id) GPG_KEY_ID="$2"; shift 2 ;;
    --expected-pubkey) EXPECTED_PUBKEY="$2"; shift 2 ;;
    --unsigned) UNSIGNED=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "error: unknown option '$1'" >&2; exit 1 ;;
  esac
done

if [[ -z "${OUT_DIR}" ]]; then
  echo "error: --out-dir を指定してください" >&2
  exit 1
fi

if [[ "${#DEB_SPECS[@]}" -eq 0 ]]; then
  echo "error: --deb <suite>:<path.deb> を 1 件以上指定してください" >&2
  exit 1
fi

if ! command -v apt-ftparchive >/dev/null 2>&1; then
  echo "error: apt-ftparchive が見つかりません（apt-utils パッケージをインストールしてください）" >&2
  exit 1
fi

if [[ "${UNSIGNED}" -eq 0 ]] && ! command -v gpg >/dev/null 2>&1; then
  echo "error: gpg が見つかりません（署名付き APT リポジトリ生成には gnupg が必要です）" >&2
  exit 1
fi

# 公開鍵ファイルまたは GNUPGHOME のプライマリ鍵フィンガープリントを抽出する。
extract_primary_fpr_from_file() {
  local key_file="$1"
  gpg --batch --with-colons --show-keys "${key_file}" 2>/dev/null \
    | awk -F: '$1 == "fpr" { print $10; exit }'
}

extract_primary_fpr_from_secret() {
  local key_ref="$1"
  if [[ -n "${key_ref}" ]]; then
    gpg --batch --with-colons --list-secret-keys "${key_ref}" 2>/dev/null \
      | awk -F: '$1 == "fpr" { print $10; exit }'
  else
    gpg --batch --with-colons --list-secret-keys 2>/dev/null \
      | awk -F: '$1 == "fpr" { print $10; exit }'
  fi
}

run_gpg_sign() {
  local -a args=(--batch --yes --digest-algo SHA256 --pinentry-mode loopback)
  if [[ -n "${GPG_KEY_ID}" ]]; then
    args+=(--local-user "${GPG_KEY_ID}")
  fi
  if [[ -n "${GPG_PASSPHRASE:-}" ]]; then
    printf '%s' "${GPG_PASSPHRASE}" | gpg "${args[@]}" --passphrase-fd 0 "$@"
  else
    gpg "${args[@]}" "$@"
  fi
}

SIGNING_FPR=""
if [[ "${UNSIGNED}" -eq 0 ]]; then
  SIGNING_FPR="$(extract_primary_fpr_from_secret "${GPG_KEY_ID}")"
  if [[ -z "${SIGNING_FPR}" ]]; then
    echo "error: GNUPGHOME 内に署名用の GPG 秘密鍵が見つかりません" >&2
    exit 1
  fi
  if [[ -z "${GPG_KEY_ID}" ]]; then
    GPG_KEY_ID="${SIGNING_FPR}"
  fi
  if [[ -n "${EXPECTED_PUBKEY}" ]]; then
    if [[ ! -f "${EXPECTED_PUBKEY}" ]]; then
      echo "error: --expected-pubkey ファイルが見つかりません: ${EXPECTED_PUBKEY}" >&2
      exit 1
    fi
    EXPECTED_FPR="$(extract_primary_fpr_from_file "${EXPECTED_PUBKEY}")"
    if [[ -z "${EXPECTED_FPR}" || "${EXPECTED_FPR}" != "${SIGNING_FPR}" ]]; then
      echo "error: 署名用秘密鍵 (${SIGNING_FPR}) と期待する公開鍵 (${EXPECTED_FPR:-unknown}) のフィンガープリントが一致しません" >&2
      exit 1
    fi
  fi
fi

rm -rf "${OUT_DIR}"
mkdir -p "${OUT_DIR}"
OUT_DIR_ABS="$(cd "${OUT_DIR}" && pwd)"

declare -A SUITES_SEEN=()
declare -a SUITES_ORDER=()

for spec in "${DEB_SPECS[@]}"; do
  if [[ "${spec}" != *:* ]]; then
    echo "error: --deb は <suite>:<path.deb> 形式で指定してください（指定値: '${spec}'）" >&2
    exit 1
  fi
  suite="${spec%%:*}"
  deb_path="${spec#*:}"
  if [[ ! "${suite}" =~ ^[a-z0-9._-]+$ ]]; then
    echo "error: 不正なスイート名です: '${suite}'" >&2
    exit 1
  fi
  if [[ ! -f "${deb_path}" ]]; then
    echo "error: .deb ファイルが見つかりません: ${deb_path}" >&2
    exit 1
  fi

  pool_dir="${OUT_DIR_ABS}/pool/${suite}/main/a/amatsubame"
  mkdir -p "${pool_dir}"
  cp -f "${deb_path}" "${pool_dir}/$(basename "${deb_path}")"
  chmod 644 "${pool_dir}/$(basename "${deb_path}")"

  if [[ -z "${SUITES_SEEN[${suite}]:-}" ]]; then
    SUITES_SEEN["${suite}"]=1
    SUITES_ORDER+=("${suite}")
  fi
done

if [[ "${UNSIGNED}" -eq 0 ]]; then
  gpg --batch --yes --export "${GPG_KEY_ID}" > "${OUT_DIR_ABS}/amatsubame.gpg"
  gpg --batch --yes --armor --export "${GPG_KEY_ID}" > "${OUT_DIR_ABS}/amatsubame.asc"
  chmod 644 "${OUT_DIR_ABS}/amatsubame.gpg" "${OUT_DIR_ABS}/amatsubame.asc"
fi

for suite in "${SUITES_ORDER[@]}"; do
  bin_dir="${OUT_DIR_ABS}/dists/${suite}/main/binary-${ARCH}"
  mkdir -p "${bin_dir}"

  # Packages の Filename フィールドを APT 仕様どおりリポジトリルートからの相対パスにするため、
  # 必ずリポジトリルートをカレントディレクトリにして apt-ftparchive packages を実行する。
  (
    cd "${OUT_DIR_ABS}"
    LC_ALL=C TZ=UTC apt-ftparchive packages "pool/${suite}/main" > "${bin_dir}/Packages"
  )
  gzip -9knf "${bin_dir}/Packages"

  # Release 内のチェックサム一覧も dists/<suite> からの相対パス（main/binary-amd64/...）にする。
  (
    cd "${OUT_DIR_ABS}/dists/${suite}"
    LC_ALL=C TZ=UTC apt-ftparchive \
      -o "APT::FTPArchive::Release::Origin=${ORIGIN}" \
      -o "APT::FTPArchive::Release::Label=${LABEL}" \
      -o "APT::FTPArchive::Release::Suite=${suite}" \
      -o "APT::FTPArchive::Release::Codename=${suite}" \
      -o "APT::FTPArchive::Release::Architectures=${ARCH}" \
      -o "APT::FTPArchive::Release::Components=main" \
      -o "APT::FTPArchive::Release::Description=${DESCRIPTION}" \
      -o "APT::FTPArchive::Release::Acquire-By-Hash=no" \
      release . > Release
  )

  if [[ "${UNSIGNED}" -eq 0 ]]; then
    run_gpg_sign --armor --detach-sign \
      --output "${OUT_DIR_ABS}/dists/${suite}/Release.gpg" \
      "${OUT_DIR_ABS}/dists/${suite}/Release"
    run_gpg_sign --clearsign \
      --output "${OUT_DIR_ABS}/dists/${suite}/InRelease" \
      "${OUT_DIR_ABS}/dists/${suite}/Release"

    if command -v gpgv >/dev/null 2>&1; then
      gpgv --keyring "${OUT_DIR_ABS}/amatsubame.gpg" \
        "${OUT_DIR_ABS}/dists/${suite}/Release.gpg" \
        "${OUT_DIR_ABS}/dists/${suite}/Release" >/dev/null
      gpgv --keyring "${OUT_DIR_ABS}/amatsubame.gpg" \
        "${OUT_DIR_ABS}/dists/${suite}/InRelease" >/dev/null
    fi
  fi
done

# GitHub Pages で Jekyll 処理を無効化し、ディレクトリ配下の静的ファイルをそのまま配信する。
touch "${OUT_DIR_ABS}/.nojekyll"
cat > "${OUT_DIR_ABS}/index.html" <<'EOF'
<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <title>amatsubame APT Repository</title>
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <style>
    body { font-family: system-ui, -apple-system, sans-serif; max-width: 760px; margin: 40px auto; padding: 0 20px; line-height: 1.6; color: #1f2937; }
    pre { background: #f3f4f6; padding: 14px; border-radius: 8px; overflow-x: auto; }
    code { font-family: ui-monospace, SFMono-Regular, Menlo, monospace; }
  </style>
</head>
<body>
  <h1>amatsubame APT Repository</h1>
  <p>Official signed APT repository for Ubuntu 24.04 LTS (<code>noble</code>) and Ubuntu 26.04 LTS (<code>resolute</code>).</p>
  <pre>sudo install -d -m 0755 /usr/share/keyrings
curl -fsSL https://mitsuharu.github.io/amatsubame/apt/amatsubame.gpg \
  | sudo tee /usr/share/keyrings/amatsubame.gpg >/dev/null

CODENAME=$(. /etc/os-release && echo "${VERSION_CODENAME}")
sudo tee /etc/apt/sources.list.d/amatsubame.sources >/dev/null &lt;&lt;SOURCES
Types: deb
URIs: https://mitsuharu.github.io/amatsubame/apt
Suites: ${CODENAME}
Components: main
Architectures: amd64
Signed-By: /usr/share/keyrings/amatsubame.gpg
SOURCES

sudo apt update
sudo apt install amatsubame</pre>
  <p>Project home: <a href="https://mitsuharu.github.io/amatsubame/">https://mitsuharu.github.io/amatsubame/</a></p>
</body>
</html>
EOF

echo "Built APT repository at: ${OUT_DIR_ABS} (suites: ${SUITES_ORDER[*]})"
