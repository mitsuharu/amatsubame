#!/usr/bin/env bash
# amatsubame ワンコマンドインストーラー＆アップデーター（Linux / macOS）
# - リリースビルドして ~/.local/bin/amatsubame と SPIR-V シェーダーバンドルを配置する
# - Linux デスクトップ環境ではアプリランチャー（.desktop + SVG アイコン）を登録する
# - インストール先・オプションを ~/.amatsubame/install.json に記録し、`amatsubame update` または
#   `./Scripts/install.sh --update` で GitHub 最新版（origin/main）へ 1 コマンド更新できる

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

META_DIR="${AMATSUBAME_HOME:-$HOME/.amatsubame}"
META_FILE="${META_DIR}/install.json"

INSTALL_BIN_DIR="${AMATSUBAME_INSTALL_DIR:-$HOME/.local/bin}"
MODELS_DIR=""
EXPOSE_LAN=0
SKIP_BUILD=0
INSTALL_DEPENDENCIES=0
UNINSTALL=0
UPDATE_MODE=0
UPDATE_PATH=0
PORT=8080
UPDATE_CHANNEL="stable"
TARGET_REF=""

USER_SET_PREFIX=0
USER_SET_MODELS_DIR=0
USER_SET_PORT=0
USER_SET_LAN=0
USER_SET_CHANNEL=0

usage() {
  cat <<'EOF'
Usage: Scripts/install.sh [options]

Options:
  --update            GitHub から更新を取得し、前回設定を引き継いで再ビルド・再配置
  --channel <name>    更新チャネルを指定: stable（安定版リリースタグ・既定）/ nightly（origin/main）
  --ref <tag>         stable チャネルでチェックアウトするリリースタグ（例: v0.1.0）
  --prefix <dir>      実行ファイルとシェーダーバンドルの配置先 (既定: ~/.local/bin)
  --models-dir <dir>  デスクトップランチャー起動時にスキャンするモデルディレクトリ
  --port <port>       デスクトップランチャーの待ち受けポート (既定: 8080)
  --lan               デスクトップランチャーで --host 0.0.0.0（他 PC から OpenAI API 共有）を有効化
  --update-path       ~/.bashrc に ~/.local/bin の PATH 設定を追記
  --skip-build        既にビルド済みの release バイナリをそのまま配置
  --install-dependencies  Ubuntu で不足分の導入確認を省略（apt / swiftly）
  --uninstall         インストール済みのバイナリ・バンドル・デスクトップランチャーを削除
  -h, --help          このヘルプを表示
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --update)
      UPDATE_MODE=1
      shift
      ;;
    --channel)
      UPDATE_CHANNEL="$(printf '%s' "$2" | tr '[:upper:]' '[:lower:]')"
      USER_SET_CHANNEL=1
      shift 2
      ;;
    --ref)
      TARGET_REF="$2"
      shift 2
      ;;
    --prefix)
      INSTALL_BIN_DIR="$2"
      USER_SET_PREFIX=1
      shift 2
      ;;
    --models-dir)
      MODELS_DIR="$2"
      USER_SET_MODELS_DIR=1
      shift 2
      ;;
    --port)
      PORT="$2"
      USER_SET_PORT=1
      shift 2
      ;;
    --lan)
      EXPOSE_LAN=1
      USER_SET_LAN=1
      shift
      ;;
    --update-path)
      UPDATE_PATH=1
      shift
      ;;
    --install-dependencies)
      INSTALL_DEPENDENCIES=1
      shift
      ;;
    --skip-build)
      SKIP_BUILD=1
      shift
      ;;
    --uninstall)
      UNINSTALL=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "error: unknown option '$1'" >&2
      usage >&2
      exit 1
      ;;
  esac
done

# --update / --uninstall 時は前回のインストール設定（install.json）を復元する（明示指定があればそちらを優先）
if [[ "${UPDATE_MODE}" -eq 1 || "${UNINSTALL}" -eq 1 ]] && [[ -f "${META_FILE}" ]] && command -v python3 >/dev/null 2>&1; then
  read_meta() {
    python3 -c 'import json,sys; d=json.load(open(sys.argv[1])); v=d.get(sys.argv[2],""); print("" if v is None else v)' "${META_FILE}" "$1" 2>/dev/null || true
  }
  if [[ "${USER_SET_PREFIX}" -eq 0 ]]; then
    PREV_PREFIX="$(read_meta prefix)"
    [[ -n "${PREV_PREFIX}" ]] && INSTALL_BIN_DIR="${PREV_PREFIX}"
  fi
  if [[ "${UPDATE_MODE}" -eq 1 ]]; then
    if [[ "${USER_SET_MODELS_DIR}" -eq 0 ]]; then
      PREV_MODELS="$(read_meta models_dir)"
      [[ -n "${PREV_MODELS}" ]] && MODELS_DIR="${PREV_MODELS}"
    fi
    if [[ "${USER_SET_PORT}" -eq 0 ]]; then
      PREV_PORT="$(read_meta port)"
      [[ -n "${PREV_PORT}" ]] && PORT="${PREV_PORT}"
    fi
    if [[ "${USER_SET_LAN}" -eq 0 ]]; then
      PREV_LAN="$(read_meta lan)"
      [[ "${PREV_LAN}" == "True" || "${PREV_LAN}" == "true" || "${PREV_LAN}" == "1" ]] && EXPOSE_LAN=1
    fi
    if [[ "${USER_SET_CHANNEL}" -eq 0 ]]; then
      PREV_CHANNEL="$(read_meta update_channel)"
      if [[ "${PREV_CHANNEL}" == "stable" || "${PREV_CHANNEL}" == "nightly" ]]; then
        UPDATE_CHANNEL="${PREV_CHANNEL}"
      fi
    fi
  fi
fi

if [[ "${UPDATE_CHANNEL}" != "stable" && "${UPDATE_CHANNEL}" != "nightly" ]]; then
  echo "error: --channel は stable または nightly を指定してください (指定値: ${UPDATE_CHANNEL})" >&2
  exit 1
fi

DESKTOP_DIR="${XDG_DATA_HOME:-$HOME/.local/share}/applications"
ICON_ROOT="${XDG_DATA_HOME:-$HOME/.local/share}/icons/hicolor"
ICON_DIR_SVG="${ICON_ROOT}/scalable/apps"
ICON_DIR_256="${ICON_ROOT}/256x256/apps"
ICON_DIR_512="${ICON_ROOT}/512x512/apps"
DESKTOP_FILE="${DESKTOP_DIR}/amatsubame-studio.desktop"
ICON_FILE_SVG="${ICON_DIR_SVG}/amatsubame.svg"
ICON_FILE_256="${ICON_DIR_256}/amatsubame.png"
ICON_FILE_512="${ICON_DIR_512}/amatsubame.png"

if [[ "${UNINSTALL}" -eq 1 ]]; then
  echo "amatsubame をアンインストールしています..."
  rm -f "${INSTALL_BIN_DIR}/amatsubame"
  rm -f "${INSTALL_BIN_DIR}/amatsubame.commit"
  rm -rf "${INSTALL_BIN_DIR}/amatsubame_AmatsubameVulkan.bundle"
  rm -rf "${INSTALL_BIN_DIR}/amatsubame_AmatsubameVulkan.resources"
  rm -f "${DESKTOP_FILE}" "${ICON_FILE_SVG}" "${ICON_FILE_256}" "${ICON_FILE_512}"
  rm -f "${META_FILE}"
  echo "完了しました（~/.amatsubame 配下の設定・モデルファイルは保持されています）。"
  exit 0
fi

cd "${REPO_ROOT}"

if [[ "${UPDATE_MODE}" -eq 1 ]]; then
  if [[ -n "$(git status --porcelain)" ]]; then
    echo "error: リポジトリ (${REPO_ROOT}) に未コミットの変更があるため自動更新を中止しました。" >&2
    echo "       変更を退避（git stash）してから再実行してください。" >&2
    exit 1
  fi
  if [[ "${UPDATE_CHANNEL}" == "stable" ]]; then
    echo "[0/3] GitHub (Stable リリースタグ) から最新の安定版を確認しています..."
    git fetch --tags --force origin
    if [[ -n "${TARGET_REF}" ]]; then
      if [[ ! "${TARGET_REF}" =~ ^v[0-9]+\.[0-9]+\.[0-9]+$ ]]; then
        echo "error: 不正なリリースタグ指定です: ${TARGET_REF}" >&2
        exit 1
      fi
      RESOLVED_TAG="${TARGET_REF}"
    else
      RESOLVED_TAG="$(git tag -l 'v[0-9]*.[0-9]*.[0-9]*' | grep -E '^v[0-9]+\.[0-9]+\.[0-9]+$' | sort -V | tail -n 1 || true)"
    fi
    if [[ -z "${RESOLVED_TAG}" ]]; then
      echo "error: 安定版リリースタグ（vX.Y.Z）が見つかりません。開発版を使う場合は --channel nightly を指定してください。" >&2
      exit 1
    fi
    LOCAL_SHA="$(git rev-parse HEAD)"
    TARGET_SHA="$(git rev-parse --verify "refs/tags/${RESOLVED_TAG}^{commit}")"
    if [[ "${LOCAL_SHA}" == "${TARGET_SHA}" ]]; then
      echo "すでに安定版 ${RESOLVED_TAG} (${LOCAL_SHA:0:7}) です。バイナリを再確認・再配置します。"
    else
      git checkout --detach "refs/tags/${RESOLVED_TAG}"
      echo "安定版 ${RESOLVED_TAG} へ切り替えました: ${LOCAL_SHA:0:7} -> ${TARGET_SHA:0:7}"
    fi
  else
    echo "[0/3] GitHub (Nightly: origin/main) から最新の変更を確認しています..."
    CURRENT_BRANCH="$(git rev-parse --abbrev-ref HEAD)"
    if [[ "${CURRENT_BRANCH}" != "main" ]]; then
      echo "info: 現在の状態は '${CURRENT_BRANCH}' です。main へ切り替えて更新します..."
      git checkout main
    fi
    git fetch origin main
    LOCAL_SHA="$(git rev-parse HEAD)"
    REMOTE_SHA="$(git rev-parse origin/main)"
    if [[ "${LOCAL_SHA}" == "${REMOTE_SHA}" ]]; then
      echo "すでに最新です (${LOCAL_SHA:0:7})。バイナリを再確認・再配置します。"
    else
      git pull --ff-only origin main
      echo "更新しました: ${LOCAL_SHA:0:7} -> $(git rev-parse --short HEAD)"
    fi
  fi
fi

# swiftly がユーザー領域にある場合は自動的に PATH へ読み込む
if ! command -v swift >/dev/null 2>&1; then
  if [[ -f "${SWIFTLY_HOME_DIR:-$HOME/.local/share/swiftly}/env.sh" ]]; then
    # shellcheck disable=SC1090
    source "${SWIFTLY_HOME_DIR:-$HOME/.local/share/swiftly}/env.sh"
  elif [[ -d "$HOME/.local/share/swiftly/bin" ]]; then
    export PATH="$HOME/.local/share/swiftly/bin:$PATH"
  fi
fi

if [[ -r /etc/os-release ]] && (source /etc/os-release && [[ "${ID:-}" == ubuntu ]]); then
  source "${SCRIPT_DIR}/ubuntu-dependencies.sh"
  ensure_ubuntu_dependencies
elif ! command -v swift >/dev/null 2>&1; then
  echo "error: 'swift' コマンドが見つかりません。docs/setup.md の手順で Swift 6.4 を導入してください。" >&2
  exit 1
fi

REVISION="$(git rev-parse HEAD 2>/dev/null || true)"
if [[ "${SKIP_BUILD}" -eq 0 ]]; then
  echo "[1/3] amatsubame をリリースビルドしています (swift build -c release)..."
  swift build -c release
fi

BIN_PATH="$(swift build -c release --show-bin-path)"
BUILT_BIN="${BIN_PATH}/amatsubame"
if [[ ! -x "${BUILT_BIN}" ]]; then
  echo "error: リリースバイナリが見つかりません: ${BUILT_BIN}" >&2
  exit 1
fi

echo "[2/3] バイナリと Vulkan シェーダーバンドルを ${INSTALL_BIN_DIR} へ配置しています..."
mkdir -p "${INSTALL_BIN_DIR}"
install -m 755 "${BUILT_BIN}" "${INSTALL_BIN_DIR}/amatsubame"

# SwiftPM バージョン差（.bundle / .resources）の両方に対応する。
for bundle_name in "amatsubame_AmatsubameVulkan.bundle" "amatsubame_AmatsubameVulkan.resources"; do
  if [[ -d "${BIN_PATH}/${bundle_name}" ]]; then
    rm -rf "${INSTALL_BIN_DIR}/${bundle_name}"
    cp -R "${BIN_PATH}/${bundle_name}" "${INSTALL_BIN_DIR}/${bundle_name}"
  fi
done

if [[ "$(uname -s)" == "Linux" ]]; then
  echo "[3/3] Linux デスクトップランチャー (amatsubame Studio) を登録しています..."
  mkdir -p "${DESKTOP_DIR}" "${ICON_DIR_256}" "${ICON_DIR_512}"

  # リポジトリ同梱のアプリアイコン PNG を配置し、旧プレースホルダ SVG があれば削除する
  rm -f "${ICON_FILE_SVG}"
  if [[ -f "${REPO_ROOT}/Assets/Icons/amatsubame-256.png" ]]; then
    install -m 644 "${REPO_ROOT}/Assets/Icons/amatsubame-256.png" "${ICON_FILE_256}"
  fi
  if [[ -f "${REPO_ROOT}/Assets/Icons/amatsubame-512.png" ]]; then
    install -m 644 "${REPO_ROOT}/Assets/Icons/amatsubame-512.png" "${ICON_FILE_512}"
  fi
  if command -v gtk-update-icon-cache >/dev/null 2>&1; then
    gtk-update-icon-cache -f -t "${ICON_ROOT}" >/dev/null 2>&1 || true
  fi

  HOST_ARG="127.0.0.1"
  if [[ "${EXPOSE_LAN}" -eq 1 ]]; then
    HOST_ARG="0.0.0.0"
  fi
  EXEC_CMD="${INSTALL_BIN_DIR}/amatsubame app --host ${HOST_ARG} --port ${PORT}"
  if [[ -n "${MODELS_DIR}" ]]; then
    EXEC_CMD="${EXEC_CMD} --models-dir ${MODELS_DIR}"
  fi

  cat > "${DESKTOP_FILE}" <<EOF
[Desktop Entry]
Type=Application
Name=amatsubame Studio
Comment=Local Qwen4 LLM Inference Studio & OpenAI-compatible Server
Exec=${EXEC_CMD}
Icon=amatsubame
Terminal=true
Categories=Development;Utility;Science;
StartupNotify=false
EOF
  chmod 644 "${DESKTOP_FILE}"
  if command -v update-desktop-database >/dev/null 2>&1; then
    update-desktop-database "${DESKTOP_DIR}" >/dev/null 2>&1 || true
  fi
else
  echo "[3/3] インストール完了"
fi

if [[ "${REVISION}" =~ ^[0-9a-f]{40}$ ]]; then
  printf '%s\n' "${REVISION}" > "${INSTALL_BIN_DIR}/amatsubame.commit"
fi

# 今後の `amatsubame update` 用にインストール情報を保存する
mkdir -p "${META_DIR}"
LAN_JSON="false"
[[ "${EXPOSE_LAN}" -eq 1 ]] && LAN_JSON="true"
cat > "${META_FILE}" <<EOF
{
  "repo_root": "${REPO_ROOT}",
  "prefix": "${INSTALL_BIN_DIR}",
  "models_dir": "${MODELS_DIR}",
  "port": ${PORT},
  "lan": ${LAN_JSON},
  "update_channel": "${UPDATE_CHANNEL}"
}
EOF

if [[ "${UPDATE_PATH}" -eq 1 ]] && [[ -f "$HOME/.bashrc" ]]; then
  if ! grep -q "${INSTALL_BIN_DIR}" "$HOME/.bashrc"; then
    echo "export PATH=\"${INSTALL_BIN_DIR}:\$PATH\"" >> "$HOME/.bashrc"
    echo "~/.bashrc に PATH を追記しました。"
  fi
fi

echo ""
echo "amatsubame のインストールが完了しました！"
echo "  バイナリ: ${INSTALL_BIN_DIR}/amatsubame"
if [[ "$(uname -s)" == "Linux" ]]; then
  echo "  ランチャー: ${DESKTOP_FILE}"
fi
if [[ ":${PATH}:" != *":${INSTALL_BIN_DIR}:"* ]]; then
  echo ""
  echo "※ PATH に ${INSTALL_BIN_DIR} を追加してください:"
  echo "  export PATH=\"${INSTALL_BIN_DIR}:\$PATH\""
fi
echo ""
echo "使い方:"
echo "  amatsubame app                             # Studio UI をブラウザで起動（モデル管理・DL・チャット）"
echo "  amatsubame serve --host 0.0.0.0            # 他 PC からも使える OpenAI 互換サーバーとして起動"
echo "  amatsubame harness-config opencode         # OpenCode / dsh / Continue / Aider / Cline 設定を出力"
echo "  amatsubame update                          # GitHub 最新版へワンコマンド更新"
