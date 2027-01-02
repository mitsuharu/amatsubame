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

  # --apt-keyring 未指定の .deb には壊れた .sources / .gpg が混入しないこと
  if dpkg-deb -c "${DEB_OUT}/amatsubame_9.9.9_ubuntu24.04_amd64.deb" | grep -q 'amatsubame\.sources'; then
    echo "error: --apt-keyring 未指定時に amatsubame.sources が同梱されました" >&2
    exit 1
  fi

  # 6. 公開鍵指定時の .deb 同梱（amatsubame.sources / amatsubame.gpg / conffiles）と
  #    署名付き APT リポジトリ（noble / resolute）生成・gpgv 検証をテストする
  if command -v gpg >/dev/null 2>&1 && command -v apt-ftparchive >/dev/null 2>&1; then
    export GNUPGHOME="${TMP_ROOT}/gnupg"
    mkdir -p "${GNUPGHOME}"
    chmod 700 "${GNUPGHOME}"
    gpg --batch --passphrase '' --quick-generate-key \
      "amatsubame Test Signing Key <test@example.com>" ed25519 sign 1y >/dev/null 2>&1
    TEST_PUBKEY="${TMP_ROOT}/test-pubkey.asc"
    gpg --batch --yes --armor --export > "${TEST_PUBKEY}"

    DEB_APT_OUT="${TMP_ROOT}/deb-apt-out"
    bash "${SCRIPT_DIR}/build-deb.sh" \
      --tag "${TAG}" \
      --archive "${TAG_DIST}/amatsubame-${TAG}-linux-x86_64.tar.gz" \
      --distro "ubuntu24.04" \
      --apt-keyring "${TEST_PUBKEY}" \
      --out-dir "${DEB_APT_OUT}"
    bash "${SCRIPT_DIR}/build-deb.sh" \
      --tag "${TAG}" \
      --archive "${TAG_DIST}/amatsubame-${TAG}-linux-x86_64.tar.gz" \
      --distro "ubuntu26.04" \
      --apt-keyring "${TEST_PUBKEY}" \
      --out-dir "${DEB_APT_OUT}"

    NOBLE_DEB="${DEB_APT_OUT}/amatsubame_9.9.9_ubuntu24.04_amd64.deb"
    RESOLUTE_DEB="${DEB_APT_OUT}/amatsubame_9.9.9_ubuntu26.04_amd64.deb"
    [[ -f "${NOBLE_DEB}" && -f "${RESOLUTE_DEB}" ]]

    # DEB822 .sources とキーリング・conffiles の同梱およびスイート自動推論を検証
    EXTRACT_NOBLE="${TMP_ROOT}/extract-noble"
    EXTRACT_RESOLUTE="${TMP_ROOT}/extract-resolute"
    dpkg-deb -R "${NOBLE_DEB}" "${EXTRACT_NOBLE}"
    dpkg-deb -R "${RESOLUTE_DEB}" "${EXTRACT_RESOLUTE}"
    [[ -s "${EXTRACT_NOBLE}/usr/share/keyrings/amatsubame.gpg" ]]
    grep -qx 'Suites: noble' "${EXTRACT_NOBLE}/etc/apt/sources.list.d/amatsubame.sources"
    grep -qx 'Signed-By: /usr/share/keyrings/amatsubame.gpg' "${EXTRACT_NOBLE}/etc/apt/sources.list.d/amatsubame.sources"
    grep -qx '/etc/apt/sources.list.d/amatsubame.sources' "${EXTRACT_NOBLE}/DEBIAN/conffiles"
    grep -qx 'Suites: resolute' "${EXTRACT_RESOLUTE}/etc/apt/sources.list.d/amatsubame.sources"

    # 署名付き APT リポジトリ生成と Packages / Release / InRelease / gpgv 検証
    APT_REPO_OUT="${TMP_ROOT}/apt-repo"
    bash "${SCRIPT_DIR}/build-apt-repo.sh" \
      --out-dir "${APT_REPO_OUT}" \
      --deb "noble:${NOBLE_DEB}" \
      --deb "resolute:${RESOLUTE_DEB}" \
      --expected-pubkey "${TEST_PUBKEY}"

    [[ -s "${APT_REPO_OUT}/amatsubame.gpg" ]]
    [[ -s "${APT_REPO_OUT}/amatsubame.asc" ]]
    [[ -f "${APT_REPO_OUT}/.nojekyll" ]]
    [[ -f "${APT_REPO_OUT}/index.html" ]]
    for suite in noble resolute; do
      [[ -s "${APT_REPO_OUT}/dists/${suite}/Release" ]]
      [[ -s "${APT_REPO_OUT}/dists/${suite}/Release.gpg" ]]
      [[ -s "${APT_REPO_OUT}/dists/${suite}/InRelease" ]]
      [[ -s "${APT_REPO_OUT}/dists/${suite}/main/binary-amd64/Packages" ]]
      [[ -s "${APT_REPO_OUT}/dists/${suite}/main/binary-amd64/Packages.gz" ]]
    done
    grep -qx 'Filename: pool/noble/main/a/amatsubame/amatsubame_9.9.9_ubuntu24.04_amd64.deb' \
      "${APT_REPO_OUT}/dists/noble/main/binary-amd64/Packages"
    grep -qx 'Filename: pool/resolute/main/a/amatsubame/amatsubame_9.9.9_ubuntu26.04_amd64.deb' \
      "${APT_REPO_OUT}/dists/resolute/main/binary-amd64/Packages"

    # 公開鍵不一致ガード: 別鍵を渡した場合は確実にエラー停止すること
    OTHER_GNUPG="${TMP_ROOT}/gnupg-other"
    mkdir -p "${OTHER_GNUPG}"
    chmod 700 "${OTHER_GNUPG}"
    GNUPGHOME="${OTHER_GNUPG}" gpg --batch --passphrase '' --quick-generate-key \
      "Other Key <other@example.com>" ed25519 sign 1y >/dev/null 2>&1
    OTHER_PUBKEY="${TMP_ROOT}/other-pubkey.asc"
    GNUPGHOME="${OTHER_GNUPG}" gpg --batch --yes --armor --export > "${OTHER_PUBKEY}"

    if bash "${SCRIPT_DIR}/build-apt-repo.sh" \
         --out-dir "${TMP_ROOT}/apt-repo-mismatch" \
         --deb "noble:${NOBLE_DEB}" \
         --expected-pubkey "${OTHER_PUBKEY}" 2>/dev/null; then
      echo "error: 公開鍵フィンガープリント不一致ガードが作動しませんでした" >&2
      exit 1
    fi
  fi
fi

echo "OK: prebuilt release packaging, SHA-256 check, install, uninstall, .deb, and signed APT repo verified."
