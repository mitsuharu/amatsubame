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
swift() { [[ "$1" == --version && "$ready" == 1 ]]; }
dpkg-query() {
  if [[ "$3" == "$absent" ]]; then return 1; fi
  printf installed
}
sudo() { "$@"; }
apt-get() { calls+="apt-get $*;"; }
swiftly() { calls+="swiftly $*;"; ready=1; }

ensure_ubuntu_dependencies </dev/null
[[ -z "$calls" ]]
absent=glslc
if ensure_ubuntu_dependencies </dev/null; then exit 1; fi
if ensure_ubuntu_dependencies <<< n; then exit 1; fi
[[ -z "$calls" ]]
ensure_ubuntu_dependencies <<< y
[[ "$calls" == 'apt-get update;apt-get install -y --no-remove glslc;' ]]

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
