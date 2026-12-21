#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/ubuntu-dependencies.sh"

# 実際の apt、sudo、ネットワーク、ユーザー設定には触れない。
SKIP_BUILD=0
INSTALL_DEPENDENCIES=0
ready=1
ld.gold() { :; }
absent=''
calls=''
pending=0
ubuntu_reboot_pending() { (( pending == 1 )); }
sleep() { echo "予期しない待機 $*" >&2; exit 1; }
swift() { [[ "$1" == --version && "$ready" == 1 ]]; }
dpkg-query() {
  if [[ "$3" == "$absent" ]]; then return 1; fi
  printf installed
}
sudo() { "$@"; }
apt-get() { calls+="apt-get $*;"; }
swiftly() { calls+="swiftly $*;"; ready=1; }

pending=1
ensure_ubuntu_dependencies </dev/null
[[ -z "$calls" ]]
absent=glslc
if ensure_ubuntu_dependencies <<< y; then exit 1; fi
[[ -z "$calls" ]]
pending=0
if ensure_ubuntu_dependencies </dev/null; then exit 1; fi
if ensure_ubuntu_dependencies <<< n; then exit 1; fi
[[ -z "$calls" ]]
ensure_ubuntu_dependencies <<< y
[[ "$calls" == 'apt-get update --error-on=any;apt-get install -y --no-remove glslc;' ]]

calls=''
INSTALL_DEPENDENCIES=1
SKIP_BUILD=1
ensure_ubuntu_dependencies
[[ -z "$calls" ]]
ready=0
ensure_ubuntu_dependencies
[[ "$calls" == 'swiftly install 6.4.4 --use --assume-yes;' ]]
swiftly() { :; }
ready=0
if ensure_ubuntu_dependencies; then exit 1; fi

# 条件式の中から関数を呼ぶと errexit が無効になるため、独立したサブシェルで失敗を確認する。
set +e
(
  set -e
  SKIP_BUILD=0
  apt-get() { return 42; }
  ensure_ubuntu_dependencies
)
status=$?
set -e
[[ "$status" == 42 ]]

(
  SKIP_BUILD=0
  ready=1
  calls=''
  waits=0
  sleep() { [[ "$1" == 30 ]] || exit 1; (( waits += 1 )); }
  apt-get() {
    calls+="$1;"
    if [[ "$1" == install && "$waits" -lt 3 ]]; then
      echo 'E: Could not get lock /var/lib/dpkg/lock-frontend. It is held by process 123 (apt)' >&2
      return 100
    fi
  }
  ensure_ubuntu_dependencies
  [[ "$calls" == 'update;install;install;install;install;' && "$waits" == 3 ]]

  calls=''
  waits=0
  apt-get() {
    calls+="$1;"
    echo 'E: Could not get lock /var/lib/apt/lists/lock - open (11: Resource temporarily unavailable)' >&2
    return 100
  }
  status=0
  ensure_ubuntu_dependencies || status=$?
  [[ "$calls" == 'update;update;update;update;' && "$waits" == 3 && "$status" == 100 ]]

  calls=''
  sleep() { pending=1; }
  if ensure_ubuntu_dependencies; then exit 1; fi
  [[ "$calls" == 'update;' ]]
  pending=0
  apt-get() {
    echo 'E: Could not get lock /var/lib/apt/lists/lock - open (13: Permission denied)' >&2
    return 100
  }
  status=0
  message="$(ensure_ubuntu_dependencies 2>&1)" || status=$?
  [[ "$message" == *'実行権限'* && "$message" != *'再試行'* && "$status" == 100 ]]
  apt-get() { echo 'Temporary failure resolving archive.ubuntu.com' >&2; return 100; }
  status=0
  message="$(ensure_ubuntu_dependencies 2>&1)" || status=$?
  [[ "$message" == *'DNS'* && "$message" != *'再試行'* && "$status" == 100 ]]
)

(
  SWIFTLY_HOME_DIR="$(mktemp -d)"
  export SWIFTLY_HOME_DIR
  trap 'rm -rf -- "$SWIFTLY_HOME_DIR"' EXIT
  unset -f swiftly
  command() {
    if [[ "$*" == '-v swiftly' ]]; then return 1; fi
    builtin command "$@"
  }
  curl() {
    [[ "$2" == "https://download.swift.org/swiftly/linux/swiftly-$(uname -m).tar.gz" ]]
    touch "$4"
  }
  tar() {
    [[ -f "$2" ]]
    cat >swiftly <<'EOF'
#!/usr/bin/env bash
[[ "$*" == 'init --assume-yes --quiet-shell-followup --skip-install' ]] || exit 1
echo 'swiftly() { ready=1; }' > "$SWIFTLY_HOME_DIR/env.sh"
EOF
    chmod +x swiftly
  }
  ensure_ubuntu_dependencies
  [[ "$ready" == 1 ]]
)
echo 'Ubuntu 依存環境テスト成功'
