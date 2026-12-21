#!/usr/bin/env bash
# install.sh から読み込む。sudo はシステムパッケージの導入だけに限定する。

bootstrap_swiftly() (
  # ダウンロードや初期化に失敗しても一時ファイルを残さない。
  local work
  work="$(mktemp -d)"
  trap 'rm -rf -- "$work"' EXIT
  cd "$work"
  curl -fsSL "https://download.swift.org/swiftly/linux/swiftly-$(uname -m).tar.gz" -o swiftly.tar.gz
  tar -xzf swiftly.tar.gz
  ./swiftly init --assume-yes --quiet-shell-followup --skip-install
)

swift_available() {
  # swiftly のプロキシだけが残り、ツールチェーンが未選択の場合もある。
  swift --version >/dev/null 2>&1
}

ensure_ubuntu_dependencies() {
  local needs_swift=0 package answer
  local -a packages=() missing=() elevate=()
  if (( ! SKIP_BUILD )); then
    packages+=(build-essential clang pkg-config libvulkan-dev glslc spirv-tools)
    if ! command -v ld.gold >/dev/null; then packages+=(binutils-gold); fi
  fi
  if ! swift_available; then
    needs_swift=1
    packages+=(ca-certificates curl tar gzip gnupg libcurl4-openssl-dev libxml2-dev
      libpython3-dev libz3-dev libsqlite3-dev libncurses-dev libedit-dev zlib1g-dev)
  fi

  for package in "${packages[@]}"; do
    if [[ "$(dpkg-query -W -f='${db:Status-Status}' "$package" 2>/dev/null)" != installed ]]; then
      missing+=("$package")
    fi
  done
  if (( ! needs_swift && ! ${#missing[@]} )); then return 0; fi
  if (( ${#missing[@]} )); then echo "不足している apt パッケージ: ${missing[*]}"; fi
  if (( needs_swift )); then echo 'Swift 6.4.4 を swiftly で導入します（swiftly がなければ公式サイトから取得）。'; fi
  if (( ! INSTALL_DEPENDENCIES )); then
    if ! read -r -p '不足分を導入しますか？ [y/N] ' answer || [[ ! "$answer" =~ ^[Yy]([Ee][Ss])?$ ]]; then
      echo '導入を中止しました。手動導入は README.md を参照してください。' >&2
      return 1
    fi
  fi

  if (( ${#missing[@]} )); then
    if (( EUID != 0 )); then elevate=(sudo); fi
    "${elevate[@]}" apt-get update
    "${elevate[@]}" apt-get install -y --no-remove "${missing[@]}"
  fi
  if (( needs_swift )); then
    if ! command -v swiftly >/dev/null; then
      bootstrap_swiftly
      source "${SWIFTLY_HOME_DIR:-$HOME/.local/share/swiftly}/env.sh"
    fi
    swiftly install 6.4.4 --use --assume-yes
    if ! swift_available; then
      echo 'Swift を起動できません。swiftly list と PATH を確認してください。' >&2
      return 1
    fi
  fi
}
