#!/usr/bin/env bash
# package-release.sh と install.sh --prebuilt / --uninstall の往復検証（ネットワーク・Swift 不要）。
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TMP_ROOT="$(mktemp -d)"
trap 'rm -rf -- "${TMP_ROOT}"' EXIT

MOCK_BIN="${TMP_ROOT}/mock-bin"
MOCK_RUNTIME="${TMP_ROOT}/mock-runtime"
DIST_ROOT="${TMP_ROOT}/releases"
TAG="v9.9.9"
TAG_DIST="${DIST_ROOT}/${TAG}"
PREFIX_DIR="${TMP_ROOT}/install/bin"
MOCK_HOME="${TMP_ROOT}/home"
FAKE_COMMIT="0123456789abcdef0123456789abcdef01234567"

mkdir -p "${MOCK_BIN}/amatsubame_AmatsubameVulkan.resources/Shaders" \
         "${MOCK_RUNTIME}" "${TAG_DIST}" "${MOCK_HOME}"

cat > "${MOCK_BIN}/amatsubame" <<'EOF'
#!/usr/bin/env bash
echo "amatsubame 9.9.9"
EOF
chmod +x "${MOCK_BIN}/amatsubame"
printf 'spirv-stub' > "${MOCK_BIN}/amatsubame_AmatsubameVulkan.resources/Shaders/stub.spv"
printf 'libswift-stub' > "${MOCK_RUNTIME}/libswiftCore.so"

# 1. アーカイブ生成と SHA256SUMS.txt 作成
bash "${SCRIPT_DIR}/package-release.sh" \
  --tag "${TAG}" \
  --bin-dir "${MOCK_BIN}" \
  --out-dir "${TAG_DIST}" \
  --commit "${FAKE_COMMIT}" \
  --runtime-lib-dir "${MOCK_RUNTIME}" \
  --arch "x86_64"

cp "${TAG_DIST}/amatsubame-${TAG}-linux-x86_64.tar.gz.sha256" "${TAG_DIST}/SHA256SUMS.txt"

# 2. Swift 未導入の模擬環境で --prebuilt インストールを実行（file:// 経由で配布 URL 抽象化も検証）
HOME="${MOCK_HOME}" \
XDG_DATA_HOME="${MOCK_HOME}/.local/share" \
AMATSUBAME_HOME="${MOCK_HOME}/.amatsubame" \
AMATSUBAME_RELEASE_BASE_URL="file://${DIST_ROOT}" \
  bash "${SCRIPT_DIR}/install.sh" --prebuilt --ref "${TAG}" --prefix "${PREFIX_DIR}"

[[ -x "${PREFIX_DIR}/amatsubame" ]]
[[ "$("${PREFIX_DIR}/amatsubame" --version)" == "amatsubame 9.9.9" ]]
[[ "$(cat "${PREFIX_DIR}/amatsubame.commit")" == "${FAKE_COMMIT}" ]]
[[ -f "${PREFIX_DIR}/amatsubame.lib/libswiftCore.so" ]]
[[ -f "${PREFIX_DIR}/amatsubame_AmatsubameVulkan.resources/Shaders/stub.spv" ]]
grep -q '"install_mode": "prebuilt"' "${MOCK_HOME}/.amatsubame/install.json"
grep -q "\"release_tag\": \"${TAG}\"" "${MOCK_HOME}/.amatsubame/install.json"

# 3. 改ざんされた SHA256SUMS.txt は検証失敗で拒否されること
printf '0000000000000000000000000000000000000000000000000000000000000000  amatsubame-%s-linux-x86_64.tar.gz\n' "${TAG}" \
  > "${TAG_DIST}/SHA256SUMS.txt"

if HOME="${MOCK_HOME}" \
   XDG_DATA_HOME="${MOCK_HOME}/.local/share" \
   AMATSUBAME_HOME="${MOCK_HOME}/.amatsubame" \
   AMATSUBAME_RELEASE_BASE_URL="file://${DIST_ROOT}" \
   bash "${SCRIPT_DIR}/install.sh" --prebuilt --ref "${TAG}" --prefix "${TMP_ROOT}/tampered/bin" 2>/dev/null; then
  echo "error: SHA-256 改ざん検出に失敗しました" >&2
  exit 1
fi

# 4. --uninstall でバイナリ・ランタイム・バンドル・アイコンキャッシュ・メタデータが綺麗に削除されること
mkdir -p "${MOCK_HOME}/.local/share/icons/hicolor"
touch "${MOCK_HOME}/.local/share/icons/hicolor/icon-theme.cache"
HOME="${MOCK_HOME}" \
XDG_DATA_HOME="${MOCK_HOME}/.local/share" \
AMATSUBAME_HOME="${MOCK_HOME}/.amatsubame" \
  bash "${SCRIPT_DIR}/install.sh" --uninstall

[[ ! -e "${PREFIX_DIR}/amatsubame" ]]
[[ ! -e "${PREFIX_DIR}/amatsubame.commit" ]]
[[ ! -e "${PREFIX_DIR}/amatsubame.lib" ]]
[[ ! -e "${PREFIX_DIR}/amatsubame_AmatsubameVulkan.resources" ]]
[[ ! -e "${MOCK_HOME}/.local/share/icons/hicolor/icon-theme.cache" ]]
[[ ! -e "${MOCK_HOME}/.amatsubame/install.json" ]]

# 5. Ubuntu .deb のステージング・.desktop・postinst/postrm フックを検証する
DEB_OUT="${TMP_ROOT}/deb-out"
bash "${SCRIPT_DIR}/build-deb.sh" \
  --tag "${TAG}" \
  --archive "${TAG_DIST}/amatsubame-${TAG}-linux-x86_64.tar.gz" \
  --out-dir "${DEB_OUT}" \
  --stage-only

DEB_STAGE="${DEB_OUT}/amatsubame_9.9.9_amd64_stage"
grep -qx 'Exec=/usr/bin/amatsubame app' "${DEB_STAGE}/usr/share/applications/amatsubame.desktop"
[[ -x "${DEB_STAGE}/DEBIAN/postinst" ]]
[[ -x "${DEB_STAGE}/DEBIAN/postrm" ]]
[[ -f "${DEB_STAGE}/usr/share/icons/hicolor/256x256/apps/amatsubame.png" ]]
[[ -f "${DEB_STAGE}/usr/share/icons/hicolor/512x512/apps/amatsubame.png" ]]

# .tar.gz ルートおよび .deb 内 /opt/amatsubame が 0700 ではなく一般ユーザー参照可能（755）であることを検証する
TAR_CONTENTS="$(tar -tzvf "${TAG_DIST}/amatsubame-${TAG}-linux-x86_64.tar.gz")"
printf '%s\n' "${TAR_CONTENTS}" | awk '$NF == "./" || $NF == "." { print $1 }' | grep -q '^drwxr-xr-x'
if [[ "$(uname -s)" == "Linux" ]]; then
  [[ "$(stat -c '%a' "${DEB_STAGE}/opt/amatsubame")" == "755" ]]
fi

if command -v dpkg-deb >/dev/null 2>&1; then
  bash "${SCRIPT_DIR}/build-deb.sh" \
    --tag "${TAG}" \
    --archive "${TAG_DIST}/amatsubame-${TAG}-linux-x86_64.tar.gz" \
    --out-dir "${DEB_OUT}"
  [[ -f "${DEB_OUT}/amatsubame_9.9.9_amd64.deb" ]]

  # .deb 内の全ディレクトリが rwxr-xr-x であり、./opt/amatsubame/ が一般ユーザーからアクセス可能であること
  DEB_CONTENTS="$(dpkg-deb -c "${DEB_OUT}/amatsubame_9.9.9_amd64.deb")"
  printf '%s\n' "${DEB_CONTENTS}" | grep -q '^drwxr-xr-x .*\./opt/amatsubame/$'
  if printf '%s\n' "${DEB_CONTENTS}" | grep -q '^drwx------'; then
    echo "error: .deb 内に 0700 (drwx------) のディレクトリが含まれています" >&2
    exit 1
  fi

  bash "${SCRIPT_DIR}/build-deb.sh" \
    --tag "${TAG}" \
    --archive "${TAG_DIST}/amatsubame-${TAG}-linux-x86_64.tar.gz" \
    --distro "ubuntu24.04" \
    --out-dir "${DEB_OUT}"
  [[ -f "${DEB_OUT}/amatsubame_9.9.9_ubuntu24.04_amd64.deb" ]]
fi

echo "OK: prebuilt release packaging, SHA-256 check, install, uninstall, and .deb verified."
