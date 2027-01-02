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
PREBUILT=0
INSTALL_DEPENDENCIES=0
UNINSTALL=0
UPDATE_MODE=0
UPDATE_PATH=0
PORT=8080
UPDATE_CHANNEL="stable"
TARGET_REF=""
RELEASE_BASE_URL="${AMATSUBAME_RELEASE_BASE_URL:-https://github.com/mitsuharu/amatsubame/releases/download}"
RELEASE_LATEST_API="${AMATSUBAME_RELEASE_LATEST_URL:-https://api.github.com/repos/mitsuharu/amatsubame/releases/latest}"
INSTALL_MODE="source"
RESOLVED_RELEASE_TAG=""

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
  --prebuilt          GitHub Releases のプリビルド安定版バイナリを導入（Swift 不要・SHA-256 検証付き）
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
    --prebuilt)
      PREBUILT=1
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
  rm -rf "${INSTALL_BIN_DIR}/amatsubame.lib"
  rm -rf "${INSTALL_BIN_DIR}/amatsubame_AmatsubameVulkan.bundle"
  rm -rf "${INSTALL_BIN_DIR}/amatsubame_AmatsubameVulkan.resources"
  rm -f "${DESKTOP_FILE}" "${ICON_FILE_SVG}" "${ICON_FILE_256}" "${ICON_FILE_512}"
  # ユーザー側の古い icon-theme.cache が残ると、後から .deb 等で導入した
  # /usr/share/icons/hicolor のアイコンを GNOME が見失い空白表示になるため必ず掃除・再構築する。
  rm -f "${ICON_ROOT}/icon-theme.cache"
  if [[ -d "${ICON_ROOT}" ]] && command -v gtk-update-icon-cache >/dev/null 2>&1; then
    REMAINING_ICONS="$(find "${ICON_ROOT}" -type f ! -name 'icon-theme.cache' ! -name 'index.theme' 2>/dev/null || true)"
    if [[ -n "${REMAINING_ICONS}" ]]; then
      gtk-update-icon-cache -f -t "${ICON_ROOT}" >/dev/null 2>&1 || true
    fi
  fi
  if [[ -d "${DESKTOP_DIR}" ]] && command -v update-desktop-database >/dev/null 2>&1; then
    update-desktop-database "${DESKTOP_DIR}" >/dev/null 2>&1 || true
  fi
  rm -f "${META_FILE}"
  echo "完了しました（~/.amatsubame 配下の設定・モデルファイルは保持されています）。"
  exit 0
fi

ICON_SRC_256="${REPO_ROOT}/Assets/Icons/amatsubame-256.png"
ICON_SRC_512="${REPO_ROOT}/Assets/Icons/amatsubame-512.png"
REVISION=""

if [[ "${PREBUILT}" -eq 1 ]]; then
  if [[ "$(uname -s)" != "Linux" ]]; then
    echo "error: --prebuilt は現在 Linux (x86_64) のみ対応しています。" >&2
    exit 1
  fi
  ARCH="$(uname -m)"
  if [[ "${ARCH}" != "x86_64" ]]; then
    echo "error: --prebuilt は現在 x86_64 のみ対応しています（検出: ${ARCH}）。" >&2
    exit 1
  fi
  if ! command -v curl >/dev/null 2>&1; then
    echo "error: 'curl' コマンドが見つかりません。" >&2
    exit 1
  fi

  if [[ -n "${TARGET_REF}" ]]; then
    if [[ ! "${TARGET_REF}" =~ ^v[0-9]+\.[0-9]+\.[0-9]+$ ]]; then
      echo "error: 不正なリリースタグ指定です: ${TARGET_REF}" >&2
      exit 1
    fi
    RESOLVED_RELEASE_TAG="${TARGET_REF}"
  else
    echo "[1/3] 最新の安定版リリースを確認しています..."
    LATEST_JSON="$(curl -fsSL -H "Accept: application/vnd.github+json" "${RELEASE_LATEST_API}")"
    RESOLVED_RELEASE_TAG="$(printf '%s' "${LATEST_JSON}" | sed -n 's/.*"tag_name"[[:space:]]*:[[:space:]]*"\([^"]*\)".*/\1/p' | head -n 1)"
    if [[ ! "${RESOLVED_RELEASE_TAG}" =~ ^v[0-9]+\.[0-9]+\.[0-9]+$ ]]; then
      echo "error: 最新安定版リリースタグを取得できませんでした。--ref vX.Y.Z で明示指定してください。" >&2
      exit 1
    fi
  fi

  ARCHIVE_NAME="amatsubame-${RESOLVED_RELEASE_TAG}-linux-${ARCH}.tar.gz"
  BASE_TRIMMED="${RELEASE_BASE_URL%/}"
  ARCHIVE_URL="${BASE_TRIMMED}/${RESOLVED_RELEASE_TAG}/${ARCHIVE_NAME}"
  SUMS_URL="${BASE_TRIMMED}/${RESOLVED_RELEASE_TAG}/SHA256SUMS.txt"

  DL_TMP="$(mktemp -d)"
  trap 'rm -rf -- "${DL_TMP}"' EXIT

  echo "[1/3] プリビルドアーカイブを取得しています (${ARCHIVE_NAME})..."
  curl -fsSL "${ARCHIVE_URL}" -o "${DL_TMP}/${ARCHIVE_NAME}"
  curl -fsSL "${SUMS_URL}" -o "${DL_TMP}/SHA256SUMS.txt"

  EXPECTED_SHA="$(awk -v f="${ARCHIVE_NAME}" '$2 == f || $2 == ("*" f) { print $1; exit }' "${DL_TMP}/SHA256SUMS.txt")"
  if [[ ! "${EXPECTED_SHA}" =~ ^[0-9a-fA-F]{64}$ ]]; then
    echo "error: SHA256SUMS.txt に ${ARCHIVE_NAME} の有効なハッシュが見つかりません。" >&2
    exit 1
  fi
  if command -v sha256sum >/dev/null 2>&1; then
    ACTUAL_SHA="$(sha256sum "${DL_TMP}/${ARCHIVE_NAME}" | awk '{print $1}')"
  else
    ACTUAL_SHA="$(shasum -a 256 "${DL_TMP}/${ARCHIVE_NAME}" | awk '{print $1}')"
  fi
  if [[ "${ACTUAL_SHA,,}" != "${EXPECTED_SHA,,}" ]]; then
    echo "error: SHA-256 チェックサムが一致しません（expected=${EXPECTED_SHA}, actual=${ACTUAL_SHA}）。" >&2
    exit 1
  fi
  echo "  SHA-256 検証 OK (${ACTUAL_SHA:0:16}...)"

  EXTRACT_DIR="${DL_TMP}/extract"
  mkdir -p "${EXTRACT_DIR}"
  tar -xzf "${DL_TMP}/${ARCHIVE_NAME}" -C "${EXTRACT_DIR}"

  if [[ ! -x "${EXTRACT_DIR}/amatsubame" ]]; then
    echo "error: 展開したアーカイブ内に実行可能な amatsubame が見つかりません。" >&2
    exit 1
  fi

  echo "[2/3] バイナリ・ランタイム・Vulkan シェーダーバンドルを ${INSTALL_BIN_DIR} へ配置しています..."
  mkdir -p "${INSTALL_BIN_DIR}"
  install -m 755 "${EXTRACT_DIR}/amatsubame" "${INSTALL_BIN_DIR}/amatsubame"
  if [[ -d "${EXTRACT_DIR}/amatsubame.lib" ]]; then
    rm -rf "${INSTALL_BIN_DIR}/amatsubame.lib"
    cp -R "${EXTRACT_DIR}/amatsubame.lib" "${INSTALL_BIN_DIR}/amatsubame.lib"
  fi
  for bundle_name in "amatsubame_AmatsubameVulkan.bundle" "amatsubame_AmatsubameVulkan.resources"; do
    if [[ -d "${EXTRACT_DIR}/${bundle_name}" ]]; then
      rm -rf "${INSTALL_BIN_DIR}/${bundle_name}"
      cp -R "${EXTRACT_DIR}/${bundle_name}" "${INSTALL_BIN_DIR}/${bundle_name}"
    fi
  done
  if [[ -f "${EXTRACT_DIR}/amatsubame.commit" ]]; then
    REVISION="$(tr -d '[:space:]' < "${EXTRACT_DIR}/amatsubame.commit")"
  fi
  [[ -f "${EXTRACT_DIR}/assets/amatsubame-256.png" ]] && ICON_SRC_256="${EXTRACT_DIR}/assets/amatsubame-256.png"
  [[ -f "${EXTRACT_DIR}/assets/amatsubame-512.png" ]] && ICON_SRC_512="${EXTRACT_DIR}/assets/amatsubame-512.png"
  INSTALL_MODE="prebuilt"
else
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
fi

if [[ "$(uname -s)" == "Linux" ]]; then
  echo "[3/3] Linux デスクトップランチャー (amatsubame Studio) を登録しています..."
  mkdir -p "${DESKTOP_DIR}" "${ICON_DIR_256}" "${ICON_DIR_512}"

  # 同梱のアプリアイコン PNG を配置し、旧プレースホルダ SVG があれば削除する
  rm -f "${ICON_FILE_SVG}"
  if [[ -f "${ICON_SRC_256}" ]]; then
    install -m 644 "${ICON_SRC_256}" "${ICON_FILE_256}"
  fi
  if [[ -f "${ICON_SRC_512}" ]]; then
    install -m 644 "${ICON_SRC_512}" "${ICON_FILE_512}"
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
  "update_channel": "${UPDATE_CHANNEL}",
  "install_mode": "${INSTALL_MODE}",
  "release_tag": "${RESOLVED_RELEASE_TAG}"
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
