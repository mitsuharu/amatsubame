#!/usr/bin/env bash
# macOS (Apple Silicon arm64) 向けリリース成果物を生成するスクリプト。
#
# サポートするモード:
#   --mode direct (既定):
#     - CLI プリビルドアーカイブ: dist/amatsubame-<tag>-macos-<arch>.tar.gz (+ .sha256)
#     - Studio アプリ & DMG:      dist/amatsubame-<tag>-macos-<arch>.dmg (+ .sha256)
#     - --sign-identity 指定時は Developer ID Application 署名、--notarize 指定時は公証＋Staple を実行
#   --mode mas:
#     - Mac App Store 向けサンドボックス版 Amatsubame.app と提出用インストーラパッケージ
#       dist/amatsubame-<tag>-macos-<arch>-mas.pkg (+ .sha256) を生成
#   --mode cli:
#     - CLI プリビルドアーカイブ (.tar.gz + .sha256) のみ生成
#
# --stage-only を指定すると macOS 専用コマンド（iconutil / hdiutil / codesign / productbuild）を
# 呼ばずにバンドルツリーと Info.plist の生成のみ行うため、Linux CI 上でも構造検証できる。

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

TAG=""
BIN_DIR=""
OUT_DIR="${REPO_ROOT}/dist"
MODE="direct"
ARCH="arm64"
BUNDLE_ID="io.github.mitsuharu.amatsubame"
BUILD_NUMBER=""
COMMIT=""
SIGN_IDENTITY=""
INSTALLER_IDENTITY=""
PROVISIONING_PROFILE=""
NOTARIZE=0
STAGE_ONLY=0

usage() {
  cat <<'EOF'
Usage: Scripts/package-macos-release.sh --tag <vX.Y.Z> --bin-dir <dir> [options]

Options:
  --tag <vX.Y.Z>                 リリースバージョンタグ（必須）
  --bin-dir <dir>                ビルド済み amatsubame バイナリ格納ディレクトリ（必須）
  --out-dir <dir>                出力先ディレクトリ（既定: ./dist）
  --mode <direct|mas|cli>        配布形態（既定: direct）
  --arch <arm64|x86_64>          アーキテクチャ表記（既定: arm64）
  --bundle-id <id>               CFBundleIdentifier（既定: io.github.mitsuharu.amatsubame）
  --build-number <num>           CFBundleVersion（既定: VERSION）
  --commit <sha>                 amatsubame.commit に記録する 40 桁コミット SHA
  --sign-identity <name>         codesign 署名 ID（Direct: Developer ID Application / MAS: Apple Distribution）
  --installer-identity <name>    productbuild 署名 ID（MAS: 3rd Party Mac Developer Installer / Mac Installer Distribution）
  --provisioning-profile <path>  MAS 用 embedded.provisionprofile（任意）
  --notarize                     Direct モードで Apple 公証（xcrun notarytool）と Staple を実行
  --stage-only                   ステージングツリー生成のみ行い .dmg/.pkg 作成を省略（テスト用）
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --tag) TAG="$2"; shift 2 ;;
    --bin-dir) BIN_DIR="$2"; shift 2 ;;
    --out-dir) OUT_DIR="$2"; shift 2 ;;
    --mode) MODE="$2"; shift 2 ;;
    --arch) ARCH="$2"; shift 2 ;;
    --bundle-id) BUNDLE_ID="$2"; shift 2 ;;
    --build-number) BUILD_NUMBER="$2"; shift 2 ;;
    --commit) COMMIT="$2"; shift 2 ;;
    --sign-identity) SIGN_IDENTITY="$2"; shift 2 ;;
    --installer-identity) INSTALLER_IDENTITY="$2"; shift 2 ;;
    --provisioning-profile) PROVISIONING_PROFILE="$2"; shift 2 ;;
    --notarize) NOTARIZE=1; shift ;;
    --stage-only) STAGE_ONLY=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "error: unknown option '$1'" >&2; exit 1 ;;
  esac
done

if [[ ! "${TAG}" =~ ^v([0-9]+\.[0-9]+\.[0-9]+)$ ]]; then
  echo "error: --tag は vX.Y.Z 形式で指定してください（指定値: '${TAG}'）" >&2
  exit 1
fi
VERSION="${BASH_REMATCH[1]}"
if [[ -z "${BUILD_NUMBER}" ]]; then
  BUILD_NUMBER="${VERSION}"
fi

if [[ "${MODE}" != "direct" && "${MODE}" != "mas" && "${MODE}" != "cli" ]]; then
  echo "error: --mode は direct / mas / cli のいずれかを指定してください（指定値: '${MODE}'）" >&2
  exit 1
fi

if [[ -z "${BIN_DIR}" || ! -f "${BIN_DIR}/amatsubame" ]]; then
  echo "error: ビルド済み amatsubame バイナリが見つかりません: ${BIN_DIR}/amatsubame" >&2
  exit 1
fi

if [[ -z "${COMMIT}" ]] && [[ -d "${REPO_ROOT}/.git" ]]; then
  COMMIT="$(git -C "${REPO_ROOT}" rev-parse HEAD 2>/dev/null || true)"
fi

write_sha256() {
  local dir="$1"
  local file="$2"
  (
    cd "${dir}"
    if command -v shasum >/dev/null 2>&1; then
      shasum -a 256 "${file}" > "${file}.sha256"
    else
      sha256sum "${file}" > "${file}.sha256"
    fi
  )
}

generate_icns() {
  local src_png="$1"
  local dst_icns="$2"
  if [[ ! -f "${src_png}" ]] || ! command -v sips >/dev/null 2>&1 || ! command -v iconutil >/dev/null 2>&1; then
    return 0
  fi
  local iconset_dir="${WORK_DIR}/AppIcon.iconset"
  rm -rf "${iconset_dir}"
  mkdir -p "${iconset_dir}"
  sips -z 16 16     "${src_png}" --out "${iconset_dir}/icon_16x16.png" >/dev/null
  sips -z 32 32     "${src_png}" --out "${iconset_dir}/icon_16x16@2x.png" >/dev/null
  sips -z 32 32     "${src_png}" --out "${iconset_dir}/icon_32x32.png" >/dev/null
  sips -z 64 64     "${src_png}" --out "${iconset_dir}/icon_32x32@2x.png" >/dev/null
  sips -z 128 128   "${src_png}" --out "${iconset_dir}/icon_128x128.png" >/dev/null
  sips -z 256 256   "${src_png}" --out "${iconset_dir}/icon_128x128@2x.png" >/dev/null
  sips -z 256 256   "${src_png}" --out "${iconset_dir}/icon_256x256.png" >/dev/null
  sips -z 512 512   "${src_png}" --out "${iconset_dir}/icon_256x256@2x.png" >/dev/null
  sips -z 512 512   "${src_png}" --out "${iconset_dir}/icon_512x512.png" >/dev/null
  cp "${src_png}" "${iconset_dir}/icon_512x512@2x.png"
  iconutil -c icns "${iconset_dir}" -o "${dst_icns}"
}

notarize_file() {
  local target_path="$1"
  if [[ -z "${APPLE_API_KEY_PATH:-}" || -z "${APPLE_API_KEY_ID:-}" || -z "${APPLE_API_ISSUER_ID:-}" ]]; then
    echo "error: --notarize には APPLE_API_KEY_PATH / APPLE_API_KEY_ID / APPLE_API_ISSUER_ID が必要です" >&2
    exit 1
  fi
  xcrun notarytool submit "${target_path}" \
    --key "${APPLE_API_KEY_PATH}" \
    --key-id "${APPLE_API_KEY_ID}" \
    --issuer "${APPLE_API_ISSUER_ID}" \
    --wait
}

render_info_plist() {
  local out_plist="$1"
  local escaped_bundle_id
  escaped_bundle_id="$(printf '%s' "${BUNDLE_ID}" | sed 's/[&/]/\\&/g')"
  sed -e "s/{{BUNDLE_ID}}/${escaped_bundle_id}/g" \
      -e "s/{{VERSION}}/${VERSION}/g" \
      -e "s/{{BUILD_NUMBER}}/${BUILD_NUMBER}/g" \
      "${REPO_ROOT}/Packaging/macos/Info.plist.template" \
      > "${out_plist}"
}

build_app_bundle() {
  local app_dir="$1"
  local mode="$2"
  local entitlements_file="${REPO_ROOT}/Packaging/macos/Amatsubame-Direct.entitlements"
  if [[ "${mode}" == "mas" ]]; then
    entitlements_file="${REPO_ROOT}/Packaging/macos/Amatsubame-MAS.entitlements"
  fi

  mkdir -p "${app_dir}/Contents/MacOS" "${app_dir}/Contents/Resources"
  install -m 755 "${BIN_DIR}/amatsubame" "${app_dir}/Contents/MacOS/amatsubame"
  render_info_plist "${app_dir}/Contents/Info.plist"
  printf 'APPL????' > "${app_dir}/Contents/PkgInfo"

  if [[ "${COMMIT}" =~ ^[0-9a-f]{40}$ ]]; then
    printf '%s\n' "${COMMIT}" > "${app_dir}/Contents/Resources/amatsubame.commit"
  fi

  # AmatsubameMetal の SwiftPM リソースバンドルは Bundle.main.resourceURL (Contents/Resources) に配置する。
  for bundle_name in "amatsubame_AmatsubameMetal.bundle" "amatsubame_AmatsubameMetal.resources"; do
    if [[ -d "${BIN_DIR}/${bundle_name}" ]]; then
      cp -R "${BIN_DIR}/${bundle_name}" "${app_dir}/Contents/Resources/${bundle_name}"
    fi
  done

  if [[ -f "${REPO_ROOT}/Assets/Icons/amatsubame-512.png" ]]; then
    install -m 644 "${REPO_ROOT}/Assets/Icons/amatsubame-512.png" \
      "${app_dir}/Contents/Resources/amatsubame-512.png"
  fi

  if [[ "${STAGE_ONLY}" -eq 0 ]]; then
    generate_icns "${REPO_ROOT}/Assets/Icons/amatsubame-1024.png" "${app_dir}/Contents/Resources/AppIcon.icns"
  fi

  if [[ "${mode}" == "mas" && -n "${PROVISIONING_PROFILE}" ]]; then
    if [[ ! -f "${PROVISIONING_PROFILE}" ]]; then
      echo "error: プロビジョニングプロファイルが見つかりません: ${PROVISIONING_PROFILE}" >&2
      exit 1
    fi
    cp "${PROVISIONING_PROFILE}" "${app_dir}/Contents/embedded.provisionprofile"
  fi

  if [[ "${STAGE_ONLY}" -eq 0 && -n "${SIGN_IDENTITY}" ]]; then
    if [[ "${mode}" == "mas" ]]; then
      codesign --force --timestamp \
        --entitlements "${entitlements_file}" \
        --sign "${SIGN_IDENTITY}" \
        "${app_dir}/Contents/MacOS/amatsubame"
      codesign --force --timestamp \
        --entitlements "${entitlements_file}" \
        --sign "${SIGN_IDENTITY}" \
        "${app_dir}"
    else
      codesign --force --options runtime --timestamp \
        --entitlements "${entitlements_file}" \
        --sign "${SIGN_IDENTITY}" \
        "${app_dir}/Contents/MacOS/amatsubame"
      codesign --force --options runtime --timestamp \
        --entitlements "${entitlements_file}" \
        --sign "${SIGN_IDENTITY}" \
        "${app_dir}"
    fi
    codesign --verify --deep --strict --verbose=2 "${app_dir}"
  fi
}

WORK_DIR="$(mktemp -d)"
trap 'rm -rf -- "${WORK_DIR}"' EXIT
mkdir -p "${OUT_DIR}"

# 1. CLI プリビルドアーカイブ (.tar.gz) は direct / cli モードで生成
if [[ "${MODE}" == "direct" || "${MODE}" == "cli" ]]; then
  CLI_STAGE="${WORK_DIR}/cli"
  mkdir -p "${CLI_STAGE}/assets"
  install -m 755 "${BIN_DIR}/amatsubame" "${CLI_STAGE}/amatsubame"
  if [[ "${COMMIT}" =~ ^[0-9a-f]{40}$ ]]; then
    printf '%s\n' "${COMMIT}" > "${CLI_STAGE}/amatsubame.commit"
  fi
  for bundle_name in "amatsubame_AmatsubameMetal.bundle" "amatsubame_AmatsubameMetal.resources"; do
    if [[ -d "${BIN_DIR}/${bundle_name}" ]]; then
      cp -R "${BIN_DIR}/${bundle_name}" "${CLI_STAGE}/${bundle_name}"
    fi
  done
  for icon in "amatsubame-256.png" "amatsubame-512.png"; do
    if [[ -f "${REPO_ROOT}/Assets/Icons/${icon}" ]]; then
      install -m 644 "${REPO_ROOT}/Assets/Icons/${icon}" "${CLI_STAGE}/assets/${icon}"
    fi
  done

  if [[ "${STAGE_ONLY}" -eq 0 && -n "${SIGN_IDENTITY}" ]]; then
    codesign --force --options runtime --timestamp \
      --entitlements "${REPO_ROOT}/Packaging/macos/Amatsubame-Direct.entitlements" \
      --sign "${SIGN_IDENTITY}" \
      "${CLI_STAGE}/amatsubame"
    codesign --verify --strict --verbose=2 "${CLI_STAGE}/amatsubame"
    if [[ "${NOTARIZE}" -eq 1 ]]; then
      # Apple 公証サービスは .tar.gz を直接受け付けないため、一時 .zip で CDHash を公証登録する。
      CLI_ZIP="${WORK_DIR}/amatsubame-cli-notarize.zip"
      ditto -c -k --keepParent "${CLI_STAGE}/amatsubame" "${CLI_ZIP}"
      notarize_file "${CLI_ZIP}"
    fi
  fi

  CLI_ARCHIVE="amatsubame-${TAG}-macos-${ARCH}.tar.gz"
  tar -czf "${OUT_DIR}/${CLI_ARCHIVE}" -C "${CLI_STAGE}" .
  write_sha256 "${OUT_DIR}" "${CLI_ARCHIVE}"
  echo "Packaged macOS CLI archive: ${OUT_DIR}/${CLI_ARCHIVE}"
fi

# 2. Direct Studio .app & .dmg
if [[ "${MODE}" == "direct" ]]; then
  APP_DIR="${WORK_DIR}/Amatsubame.app"
  build_app_bundle "${APP_DIR}" "direct"

  if [[ "${STAGE_ONLY}" -eq 1 ]]; then
    STAGE_OUT="${OUT_DIR}/amatsubame-${TAG}-macos-${ARCH}-direct-stage"
    rm -rf "${STAGE_OUT}"
    mkdir -p "${STAGE_OUT}"
    cp -R "${APP_DIR}" "${STAGE_OUT}/Amatsubame.app"
    cp "${REPO_ROOT}/Packaging/macos/Amatsubame-Direct.entitlements" "${STAGE_OUT}/entitlements.plist"
    echo "Staged macOS Direct .app bundle: ${STAGE_OUT}/Amatsubame.app"
    exit 0
  fi

  DMG_STAGE="${WORK_DIR}/dmg-root"
  mkdir -p "${DMG_STAGE}"
  cp -R "${APP_DIR}" "${DMG_STAGE}/Amatsubame.app"
  ln -s /Applications "${DMG_STAGE}/Applications"

  DMG_NAME="amatsubame-${TAG}-macos-${ARCH}.dmg"
  DMG_PATH="${OUT_DIR}/${DMG_NAME}"
  rm -f "${DMG_PATH}"
  hdiutil create -volname "amatsubame ${VERSION}" -srcfolder "${DMG_STAGE}" -ov -format UDZO "${DMG_PATH}"

  if [[ -n "${SIGN_IDENTITY}" ]]; then
    codesign --force --timestamp --sign "${SIGN_IDENTITY}" "${DMG_PATH}"
    if [[ "${NOTARIZE}" -eq 1 ]]; then
      notarize_file "${DMG_PATH}"
      xcrun stapler staple "${DMG_PATH}"
      xcrun stapler validate "${DMG_PATH}"
    fi
  fi

  write_sha256 "${OUT_DIR}" "${DMG_NAME}"
  echo "Packaged macOS Direct DMG: ${DMG_PATH}"
fi

# 3. Mac App Store .app & .pkg
if [[ "${MODE}" == "mas" ]]; then
  APP_DIR="${WORK_DIR}/Amatsubame.app"
  build_app_bundle "${APP_DIR}" "mas"

  if [[ "${STAGE_ONLY}" -eq 1 ]]; then
    STAGE_OUT="${OUT_DIR}/amatsubame-${TAG}-macos-${ARCH}-mas-stage"
    rm -rf "${STAGE_OUT}"
    mkdir -p "${STAGE_OUT}"
    cp -R "${APP_DIR}" "${STAGE_OUT}/Amatsubame.app"
    cp "${REPO_ROOT}/Packaging/macos/Amatsubame-MAS.entitlements" "${STAGE_OUT}/entitlements.plist"
    echo "Staged Mac App Store .app bundle: ${STAGE_OUT}/Amatsubame.app"
    exit 0
  fi

  PKG_NAME="amatsubame-${TAG}-macos-${ARCH}-mas.pkg"
  PKG_PATH="${OUT_DIR}/${PKG_NAME}"
  rm -f "${PKG_PATH}"

  PRODUCTBUILD_ARGS=(--component "${APP_DIR}" /Applications)
  if [[ -n "${INSTALLER_IDENTITY}" ]]; then
    PRODUCTBUILD_ARGS+=(--sign "${INSTALLER_IDENTITY}")
  fi
  productbuild "${PRODUCTBUILD_ARGS[@]}" "${PKG_PATH}"

  write_sha256 "${OUT_DIR}" "${PKG_NAME}"
  echo "Packaged Mac App Store PKG: ${PKG_PATH}"
fi
