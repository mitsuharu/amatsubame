#!/usr/bin/env bash
set -euo pipefail

# GLSL Compute Shader（Shaders/glsl/*.comp）を SPIR-V へコンパイルし、
# spirv-val で全シェーダーを厳密検証して Sources/AmatsubameVulkan/Shaders/*.spv へ出力する。
# Baseline カーネルは vulkan1.2、Cooperative Matrix カーネル（*_coopmat.comp）は vulkan1.3 を対象とする。
# --check を指定した場合は既存 .spv との完全一致（未再ビルド漏れがないこと）を検証する。

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
GLSL_DIR="${ROOT_DIR}/Shaders/glsl"
OUT_DIR="${ROOT_DIR}/Sources/AmatsubameVulkan/Shaders"

CHECK_MODE=0
if [[ "${1:-}" == "--check" ]]; then
  CHECK_MODE=1
fi

command -v glslc >/dev/null 2>&1 || { echo "Error: glslc not found." >&2; exit 1; }
command -v spirv-val >/dev/null 2>&1 || { echo "Error: spirv-val not found." >&2; exit 1; }

mkdir -p "${OUT_DIR}"

TMP_DIR=""
if [[ "${CHECK_MODE}" -eq 1 ]]; then
  TMP_DIR="$(mktemp -d)"
  trap 'rm -rf "${TMP_DIR}"' EXIT
fi

count=0
for src in "${GLSL_DIR}"/*.comp; do
  [[ -e "${src}" ]] || continue
  name="$(basename "${src}" .comp)"
  variants=("")
  case "$name" in
    linear_f32|linear_q4_k|linear_q5_k|linear_q6_k|linear_q8_0|linear_iq4_nl|linear_iq4_xs) variants+=("_id") ;;
    linear_q4_k_dp4a|linear_q5_k_dp4a|linear_q6_k_dp4a|linear_q8_0_dp4a|linear_iq4_xs_dp4a) variants+=("_id" "_gate_up_id") ;;
  esac
  for suffix in "${variants[@]}"; do
    base="$name$suffix"
    flags=()
    if [[ "$suffix" == "_id" ]]; then flags+=(-DEXPERT_ID); fi
    if [[ "$suffix" == "_gate_up_id" ]]; then flags+=(-DEXPERT_ID -DFUSED_GATE_UP); fi
    if [[ "${CHECK_MODE}" -eq 1 ]]; then
      target="${TMP_DIR}/${base}.spv"
    else
      target="${OUT_DIR}/${base}.spv"
    fi

    target_env="vulkan1.2"
    if [[ "${base}" == *_coopmat || "${base}" == *_dp4a || "${base}" == *_dp4a_* ]]; then
      target_env="vulkan1.3"
    fi

    glslc "${flags[@]}" --target-env="${target_env}" -O "${src}" -o "${target}"
    spirv-val --target-env "${target_env}" "${target}"

    if [[ "${CHECK_MODE}" -eq 1 ]]; then
      committed="${OUT_DIR}/${base}.spv"
      if [[ ! -f "${committed}" ]] || ! cmp -s "${target}" "${committed}"; then
        echo "Error: SPIR-V out of date for ${base}.comp. Run Shaders/compile.sh." >&2
        exit 1
      fi
    fi
    count=$((count + 1))
  done
done

echo "Compiled and validated ${count} SPIR-V compute shaders (baseline=vulkan1.2, coopmat=vulkan1.3)."
