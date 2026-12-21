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

ubuntu_reboot_pending() {
  [[ -e /run/reboot-required ]]
}

check_ubuntu_updates() {
  if ubuntu_reboot_pending; then
    echo 'Ubuntu の更新が再起動待ちです。更新の完了後に作業を保存し、再起動して install.sh を再実行してください。' >&2
    return 1
  fi
}

run_ubuntu_apt() {
  local attempt status log diagnostic reason
  local -a elevate=()
  if (( EUID != 0 )); then elevate=(sudo); fi
  # apt-get は競合以外でも 100 を返すため、英語に固定した診断と併せて判定する。
  local lock_error='Could not get lock [^ ]+.*(held by process|Resource temporarily unavailable)'
  for attempt in 1 2 3 4; do
    check_ubuntu_updates || return 1
    log="$(mktemp)" || return 1
    if LC_ALL=C "${elevate[@]}" apt-get "$@" 2>"$log"; then
      status=0
    else
      status=$?
    fi
    diagnostic="$(<"$log")"
    rm -f -- "$log"
    if [[ -n "$diagnostic" ]]; then printf '%s\n' "$diagnostic" >&2; fi
    if (( status == 0 )); then return 0; fi
    if (( status == 100 )) && [[ "$diagnostic" =~ $lock_error ]]; then
      if (( attempt < 4 )); then
        echo "apt-get $1 が他の更新処理と競合しています。30 秒後に再試行します ($attempt/3)。" >&2
        sleep 30
        continue
      fi
      reason='他の更新処理の完了を待って再実行してください。ロックファイルは削除しないでください。'
    else
      case "$diagnostic" in
        *'Permission denied'*|*'sudo:'*) reason='sudo の認証と実行権限を確認してください。' ;;
        *'No space left'*|*'not have enough free space'*) reason='ディスクの空き容量を確認してください。' ;;
        *'Could not resolve'*|*'Temporary failure resolving'*|*'Could not connect'*) reason='ネットワーク接続と DNS を確認してください。' ;;
        *'Unable to locate package'*) reason='対象パッケージ名と有効なリポジトリを確認してください。' ;;
        *) reason='上記のエラーと README.md の Ubuntu 手順を確認してください。' ;;
      esac
    fi
    echo "apt-get $1 に失敗しました (終了コード $status)。$reason" >&2
    return "$status"
  done
}

ensure_ubuntu_dependencies() {
  local needs_swift=0 package answer
  local -a packages=() missing=()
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
  check_ubuntu_updates || return 1
  if (( ${#missing[@]} )); then echo "不足している apt パッケージ: ${missing[*]}"; fi
  if (( needs_swift )); then echo 'Swift 6.4.4 を swiftly で導入します（swiftly がなければ公式サイトから取得）。'; fi
  if (( ! INSTALL_DEPENDENCIES )); then
    if ! read -r -p '不足分を導入しますか？ [y/N] ' answer || [[ ! "$answer" =~ ^[Yy]([Ee][Ss])?$ ]]; then
      echo '導入を中止しました。手動導入は README.md を参照してください。' >&2
      return 1
    fi
  fi

  if (( ${#missing[@]} )); then
    # 一部の取得失敗が警告扱いになり、古い一覧で導入を続けるのを防ぐ。
    run_ubuntu_apt update --error-on=any || return $?
    run_ubuntu_apt install -y --no-remove "${missing[@]}" || return $?
    check_ubuntu_updates || return 1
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
