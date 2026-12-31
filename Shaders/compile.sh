#!/usr/bin/env bash
set -euo pipefail

# GLSL Compute Shader（Shaders/glsl/*.comp）を SPIR-V へコンパイルし、
# spirv-val で全シェーダーを厳密検証して Sources/AmatsubameVulkan/Shaders/*.spv へ出力する。
# Baseline カーネルは vulkan1.2、Cooperative Matrix / dp4a カーネルは vulkan1.3 を対象とする。
# --check を指定した場合は以下を検証する:
#   1. 全 GLSL ソースのコンパイルおよび spirv-val 通過
#   2. コミット済み全 .spv の存在および spirv-val 通過
#   3. LF 正規化済み GLSL ソースの SHA-256 マニフェスト（Shaders/glsl.sha256）の一致
# 注: Windows Vulkan SDK（shaderc 2026.5 等）と Ubuntu 26.04 apt（shaderc 2026.1）では
#     vulkan1.3 -O の命令再結合が異なるため、生バイナリの cmp -s ではなく
#     ソースマニフェスト + 両側 spirv-val 検証でクロスプラットフォーム開発と更新漏れ防止を両立する。

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
GLSL_DIR="${ROOT_DIR}/Shaders/glsl"
OUT_DIR="${ROOT_DIR}/Sources/AmatsubameVulkan/Shaders"
MANIFEST="${SCRIPT_DIR}/glsl.sha256"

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

generate_manifest() {
  local out_file="$1"
  : > "${out_file}"
  local src
  while IFS= read -r src; do
    [[ -n "${src}" ]] || continue
    local rel="${src#${GLSL_DIR}/}"
    local hash
    hash="$(tr -d '\r' < "${src}" | sha256sum | awk '{print $1}')"
    printf '%s  glsl/%s\n' "${hash}" "${rel}" >> "${out_file}"
  done < <(
    for f in "${GLSL_DIR}"/*.comp "${GLSL_DIR}"/*.glsl "${GLSL_DIR}"/common/*.glsl; do
      [[ -e "${f}" ]] && printf '%s\n' "${f}"
    done | LC_ALL=C sort
  )
}

count=0
for src in "${GLSL_DIR}"/*.comp; do
  [[ -e "${src}" ]] || continue
  name="$(basename "${src}" .comp)"
  if [[ "$name" == "linear_kquant_dp4a_2col" ]]; then
    for fmt_pair in \
      "q4_k:FORMAT_Q4_K" \
      "q5_k:FORMAT_Q5_K"
    do
      fmt="${fmt_pair%%:*}"
      macro="${fmt_pair##*:}"
      for batch_pair in \
        ":" \
        "_r4:-DBATCH4"
      do
        suffix="${batch_pair%%:*}"
        bflag="${batch_pair##*:}"
        base="linear_${fmt}_dp4a_2col${suffix}"
        if [[ "${CHECK_MODE}" -eq 1 ]]; then
          target="${TMP_DIR}/${base}.spv"
        else
          target="${OUT_DIR}/${base}.spv"
        fi
        if [[ -n "${bflag}" ]]; then
          glslc "-D${macro}" "${bflag}" --target-env=vulkan1.3 -O "${src}" -o "${target}"
        else
          glslc "-D${macro}" --target-env=vulkan1.3 -O "${src}" -o "${target}"
        fi
        spirv-val --target-env vulkan1.3 "${target}"
        if [[ "${CHECK_MODE}" -eq 1 ]]; then
          committed="${OUT_DIR}/${base}.spv"
          if [[ ! -f "${committed}" ]]; then
            echo "Error: Missing committed SPIR-V for ${base}. Run Shaders/compile.sh." >&2
            exit 1
          fi
          spirv-val --target-env vulkan1.3 "${committed}"
        fi
        count=$((count + 1))
      done
    done
    continue
  fi
  if [[ "$name" == "linear_kquant_coopmat" ]]; then
    for fmt_pair in \
      "q4_k:FORMAT_Q4_K" \
      "q5_k:FORMAT_Q5_K" \
      "q6_k:FORMAT_Q6_K"
    do
      fmt="${fmt_pair%%:*}"
      macro="${fmt_pair##*:}"
      for nTile in "" "_m64n32"; do
        base="linear_${fmt}_coopmat${nTile}"
        flags=("-D${macro}")
        if [[ "$nTile" == "_m64n32" ]]; then
          flags+=("-DTILE_N32")
        fi
        if [[ "${CHECK_MODE}" -eq 1 ]]; then
          target="${TMP_DIR}/${base}.spv"
        else
          target="${OUT_DIR}/${base}.spv"
        fi
        glslc "${flags[@]}" --target-env=vulkan1.3 -O "${src}" -o "${target}"
        spirv-val --target-env vulkan1.3 "${target}"
        if [[ "${CHECK_MODE}" -eq 1 ]]; then
          committed="${OUT_DIR}/${base}.spv"
          if [[ ! -f "${committed}" ]]; then
            echo "Error: Missing committed SPIR-V for ${base}. Run Shaders/compile.sh." >&2
            exit 1
          fi
          spirv-val --target-env vulkan1.3 "${committed}"
        fi
        count=$((count + 1))
      done
    done
    continue
  fi
  if [[ "$name" == "linear_moe_kquant_coopmat" ]]; then
    for fmt_pair in \
      "q2_k:FORMAT_Q2_K" \
      "q3_k:FORMAT_Q3_K" \
      "q4_k:FORMAT_Q4_K" \
      "q5_k:FORMAT_Q5_K" \
      "q6_k:FORMAT_Q6_K" \
      "iq4_xs:FORMAT_IQ4_XS" \
      "iq2_xxs:FORMAT_IQ2_XXS" \
      "iq2_xs:FORMAT_IQ2_XS" \
      "iq2_s:FORMAT_IQ2_S" \
      "iq3_xxs:FORMAT_IQ3_XXS" \
      "iq3_s:FORMAT_IQ3_S" \
      "mxfp4:FORMAT_MXFP4" \
      "nvfp4:FORMAT_NVFP4"
    do
      fmt="${fmt_pair%%:*}"
      macro="${fmt_pair##*:}"
      for mode in "" "_gate_up"; do
        mTiles=("" "32")
        if [[ "$mode" == "" && "$fmt" == "q6_k" ]]; then
          mTiles+=("64")
        fi
        for mTile in "${mTiles[@]}"; do
          base="linear_${fmt}_moe${mode}_coopmat${mTile}"
          flags=("-D${macro}")
          if [[ "$fmt" == iq2_* || "$fmt" == iq3_* ]]; then
            flags+=("-DUSE_IQ_GRID")
          fi
          if [[ "$mode" == "_gate_up" ]]; then
            flags+=("-DFUSED_GATE_UP")
          fi
          if [[ "$mTile" == "32" ]]; then
            flags+=("-DTILE_M32")
          elif [[ "$mTile" == "64" ]]; then
            flags+=("-DTILE_M64")
          fi
          if [[ "${CHECK_MODE}" -eq 1 ]]; then
            target="${TMP_DIR}/${base}.spv"
          else
            target="${OUT_DIR}/${base}.spv"
          fi
          glslc "${flags[@]}" --target-env=vulkan1.3 -O "${src}" -o "${target}"
          spirv-val --target-env vulkan1.3 "${target}"
          if [[ "${CHECK_MODE}" -eq 1 ]]; then
            committed="${OUT_DIR}/${base}.spv"
            if [[ ! -f "${committed}" ]]; then
              echo "Error: Missing committed SPIR-V for ${base}. Run Shaders/compile.sh." >&2
              exit 1
            fi
            spirv-val --target-env vulkan1.3 "${committed}"
          fi
          count=$((count + 1))
        done
      done
    done
    continue
  fi
  if [[ "$name" == "linear_iq_grouped_gate_up_dp4a_2col" ]]; then
    for fmt_pair in \
      "iq2_xxs:FORMAT_IQ2_XXS" \
      "iq2_xs:FORMAT_IQ2_XS" \
      "iq2_s:FORMAT_IQ2_S" \
      "iq3_xxs:FORMAT_IQ3_XXS" \
      "iq3_s:FORMAT_IQ3_S"
    do
      fmt="${fmt_pair%%:*}"
      macro="${fmt_pair##*:}"
      base="linear_${fmt}_dp4a_gate_up_grouped_2col_id"
      if [[ "${CHECK_MODE}" -eq 1 ]]; then
        target="${TMP_DIR}/${base}.spv"
      else
        target="${OUT_DIR}/${base}.spv"
      fi
      glslc "-D${macro}" --target-env=vulkan1.3 -O "${src}" -o "${target}"
      spirv-val --target-env vulkan1.3 "${target}"
      if [[ "${CHECK_MODE}" -eq 1 ]]; then
        committed="${OUT_DIR}/${base}.spv"
        if [[ ! -f "${committed}" ]]; then
          echo "Error: Missing committed SPIR-V for ${base}. Run Shaders/compile.sh." >&2
          exit 1
        fi
        spirv-val --target-env vulkan1.3 "${committed}"
      fi
      count=$((count + 1))
    done
    continue
  fi
  if [[ "$name" == "linear_kquant_grouped_gate_up_dp4a_2col" ]]; then
    for fmt_pair in \
      "q4_k:FORMAT_Q4_K" \
      "q5_k:FORMAT_Q5_K" \
      "iq4_xs:FORMAT_IQ4_XS"
    do
      fmt="${fmt_pair%%:*}"
      macro="${fmt_pair##*:}"
      base="linear_${fmt}_dp4a_gate_up_grouped_2col_id"
      if [[ "${CHECK_MODE}" -eq 1 ]]; then
        target="${TMP_DIR}/${base}.spv"
      else
        target="${OUT_DIR}/${base}.spv"
      fi
      glslc "-D${macro}" --target-env=vulkan1.3 -O "${src}" -o "${target}"
      spirv-val --target-env vulkan1.3 "${target}"
      if [[ "${CHECK_MODE}" -eq 1 ]]; then
        committed="${OUT_DIR}/${base}.spv"
        if [[ ! -f "${committed}" ]]; then
          echo "Error: Missing committed SPIR-V for ${base}. Run Shaders/compile.sh." >&2
          exit 1
        fi
        spirv-val --target-env vulkan1.3 "${committed}"
      fi
      count=$((count + 1))
    done
    continue
  fi
  if [[ "$name" == "linear_shared_gate_up_q81_dp4a" ]]; then
    for fmt_pair in \
      "q4_k:FORMAT_Q4_K" \
      "q5_k:FORMAT_Q5_K"
    do
      fmt="${fmt_pair%%:*}"
      macro="${fmt_pair##*:}"
      base="linear_${fmt}_shared_gate_up_q81_dp4a"
      if [[ "${CHECK_MODE}" -eq 1 ]]; then
        target="${TMP_DIR}/${base}.spv"
      else
        target="${OUT_DIR}/${base}.spv"
      fi
      glslc -D"${macro}" --target-env=vulkan1.3 -O "${src}" -o "${target}"
      spirv-val --target-env vulkan1.3 "${target}"
      if [[ "${CHECK_MODE}" -eq 1 ]]; then
        committed="${OUT_DIR}/${base}.spv"
        if [[ ! -f "${committed}" ]]; then
          echo "Error: Missing committed SPIR-V for ${base}. Run Shaders/compile.sh." >&2
          exit 1
        fi
        spirv-val --target-env vulkan1.3 "${committed}"
      fi
      count=$((count + 1))
    done
    continue
  fi
  if [[ "$name" == "linear_moe_gate_up_q81_dp4a_b4" || "$name" == "linear_moe_down_reduce_dp4a_b4" ]]; then
    suffix_name="moe_gate_up_q81_dp4a_b4"
    if [[ "$name" == "linear_moe_down_reduce_dp4a_b4" ]]; then
      suffix_name="moe_down_reduce_dp4a_b4"
    fi
    for fmt_pair in \
      "q4_k:FORMAT_Q4_K" \
      "q5_k:FORMAT_Q5_K" \
      "q6_k:FORMAT_Q6_K" \
      "iq4_xs:FORMAT_IQ4_XS" \
      "iq2_xxs:FORMAT_IQ2_XXS" \
      "iq2_xs:FORMAT_IQ2_XS" \
      "iq2_s:FORMAT_IQ2_S" \
      "iq3_xxs:FORMAT_IQ3_XXS" \
      "iq3_s:FORMAT_IQ3_S"
    do
      fmt="${fmt_pair%%:*}"
      macro="${fmt_pair##*:}"
      base="linear_${fmt}_${suffix_name}"
      flags=("-D${macro}")
      if [[ "$fmt" == iq2_* || "$fmt" == iq3_* ]]; then
        flags+=("-DUSE_IQ_GRID")
      fi
      if [[ "${CHECK_MODE}" -eq 1 ]]; then
        target="${TMP_DIR}/${base}.spv"
      else
        target="${OUT_DIR}/${base}.spv"
      fi
      glslc "${flags[@]}" --target-env=vulkan1.3 -O "${src}" -o "${target}"
      spirv-val --target-env vulkan1.3 "${target}"
      if [[ "${CHECK_MODE}" -eq 1 ]]; then
        committed="${OUT_DIR}/${base}.spv"
        if [[ ! -f "${committed}" ]]; then
          echo "Error: Missing committed SPIR-V for ${base}. Run Shaders/compile.sh." >&2
          exit 1
        fi
        spirv-val --target-env vulkan1.3 "${committed}"
      fi
      count=$((count + 1))
    done
    continue
  fi
  if [[ "$name" == "linear_moe_gate_up_q81_dp4a" || "$name" == "linear_moe_down_reduce_dp4a" ]]; then
    suffix_name="moe_gate_up_q81_dp4a"
    if [[ "$name" == "linear_moe_down_reduce_dp4a" ]]; then
      suffix_name="moe_down_reduce_dp4a"
    fi
    for fmt_pair in \
      "q2_k:FORMAT_Q2_K" \
      "q3_k:FORMAT_Q3_K" \
      "q4_k:FORMAT_Q4_K" \
      "q5_k:FORMAT_Q5_K" \
      "q6_k:FORMAT_Q6_K" \
      "iq4_xs:FORMAT_IQ4_XS" \
      "iq2_xxs:FORMAT_IQ2_XXS" \
      "iq2_xs:FORMAT_IQ2_XS" \
      "iq2_s:FORMAT_IQ2_S" \
      "iq3_xxs:FORMAT_IQ3_XXS" \
      "iq3_s:FORMAT_IQ3_S" \
      "mxfp4:FORMAT_MXFP4" \
      "nvfp4:FORMAT_NVFP4"
    do
      fmt="${fmt_pair%%:*}"
      macro="${fmt_pair##*:}"
      base="linear_${fmt}_${suffix_name}"
      flags=("-D${macro}")
      if [[ "$fmt" == iq2_* || "$fmt" == iq3_* ]]; then
        flags+=("-DUSE_IQ_GRID")
      fi
      if [[ "${CHECK_MODE}" -eq 1 ]]; then
        target="${TMP_DIR}/${base}.spv"
      else
        target="${OUT_DIR}/${base}.spv"
      fi
      glslc "${flags[@]}" --target-env=vulkan1.3 -O "${src}" -o "${target}"
      spirv-val --target-env vulkan1.3 "${target}"
      if [[ "${CHECK_MODE}" -eq 1 ]]; then
        committed="${OUT_DIR}/${base}.spv"
        if [[ ! -f "${committed}" ]]; then
          echo "Error: Missing committed SPIR-V for ${base}. Run Shaders/compile.sh." >&2
          exit 1
        fi
        spirv-val --target-env vulkan1.3 "${committed}"
      fi
      count=$((count + 1))
    done
    continue
  fi
  if [[ "$name" == "linear_fp4_coopmat" ]]; then
    for fmt_pair in \
      "mxfp4:FORMAT_MXFP4" \
      "nvfp4:FORMAT_NVFP4"
    do
      fmt="${fmt_pair%%:*}"
      macro="${fmt_pair##*:}"
      for nTile in "" "_m64n32"; do
        base="linear_${fmt}_coopmat${nTile}"
        flags=("-D${macro}")
        if [[ "$nTile" == "_m64n32" ]]; then
          flags+=("-DTILE_N32")
        fi
        if [[ "${CHECK_MODE}" -eq 1 ]]; then
          target="${TMP_DIR}/${base}.spv"
        else
          target="${OUT_DIR}/${base}.spv"
        fi
        glslc "${flags[@]}" --target-env=vulkan1.3 -O "${src}" -o "${target}"
        spirv-val --target-env vulkan1.3 "${target}"
        if [[ "${CHECK_MODE}" -eq 1 ]]; then
          committed="${OUT_DIR}/${base}.spv"
          if [[ ! -f "${committed}" ]]; then
            echo "Error: Missing committed SPIR-V for ${base}. Run Shaders/compile.sh." >&2
            exit 1
          fi
          spirv-val --target-env vulkan1.3 "${committed}"
        fi
        count=$((count + 1))
      done
    done
    continue
  fi
  if [[ "$name" == "linear_fp4" || "$name" == "linear_fp4_dp4a" ]]; then
    is_dp4a=0
    if [[ "$name" == "linear_fp4_dp4a" ]]; then
      is_dp4a=1
    fi
    for fmt_pair in \
      "mxfp4:FORMAT_MXFP4" \
      "nvfp4:FORMAT_NVFP4"
    do
      fmt="${fmt_pair%%:*}"
      macro="${fmt_pair##*:}"
      if [[ "${is_dp4a}" -eq 1 ]]; then
        fp4_variants=("" "_id" "_gate_up_id" "_grouped_id" "_gate_up_grouped_id")
        target_env="vulkan1.3"
        prefix="linear_${fmt}_dp4a"
      else
        fp4_variants=("" "_id")
        target_env="vulkan1.2"
        prefix="linear_${fmt}"
      fi
      for suffix in "${fp4_variants[@]}"; do
        base="${prefix}${suffix}"
        flags=("-D${macro}")
        if [[ "$suffix" == "_id" ]]; then flags+=(-DEXPERT_ID); fi
    if [[ "$suffix" == "_dual" ]]; then flags+=(-DDUAL_SHARED_GATE); fi
        if [[ "$suffix" == "_gate_up" ]]; then flags+=(-DFUSED_GATE_UP); fi
    if [[ "$suffix" == "_gate_up_id" ]]; then flags+=(-DEXPERT_ID -DFUSED_GATE_UP); fi
        if [[ "$suffix" == "_grouped_id" ]]; then flags+=(-DEXPERT_ID -DGROUPED_TILES); fi
        if [[ "$suffix" == "_gate_up_grouped_id" ]]; then flags+=(-DEXPERT_ID -DFUSED_GATE_UP -DGROUPED_TILES); fi
        if [[ "${CHECK_MODE}" -eq 1 ]]; then
          target="${TMP_DIR}/${base}.spv"
        else
          target="${OUT_DIR}/${base}.spv"
        fi
        glslc "${flags[@]}" --target-env="${target_env}" -O "${src}" -o "${target}"
        spirv-val --target-env "${target_env}" "${target}"
        if [[ "${CHECK_MODE}" -eq 1 ]]; then
          committed="${OUT_DIR}/${base}.spv"
          if [[ ! -f "${committed}" ]]; then
            echo "Error: Missing committed SPIR-V for ${base}. Run Shaders/compile.sh." >&2
            exit 1
          fi
          spirv-val --target-env "${target_env}" "${committed}"
        fi
        count=$((count + 1))
      done
    done
    continue
  fi
  if [[ "$name" == "linear_ultralow" || "$name" == "linear_ultralow_dp4a" ]]; then
    is_dp4a=0
    if [[ "$name" == "linear_ultralow_dp4a" ]]; then
      is_dp4a=1
    fi
    for fmt_pair in \
      "q8_k:FORMAT_Q8_K" \
      "iq1_s:FORMAT_IQ1_S" \
      "iq1_m:FORMAT_IQ1_M" \
      "tq1_0:FORMAT_TQ1_0" \
      "tq2_0:FORMAT_TQ2_0"
    do
      fmt="${fmt_pair%%:*}"
      macro="${fmt_pair##*:}"
      if [[ "${is_dp4a}" -eq 1 ]]; then
        ul_variants=("" "_id" "_gate_up_id" "_grouped_id" "_gate_up_grouped_id")
        target_env="vulkan1.3"
        prefix="linear_${fmt}_dp4a"
      else
        ul_variants=("" "_id")
        target_env="vulkan1.2"
        prefix="linear_${fmt}"
      fi
      for suffix in "${ul_variants[@]}"; do
        base="${prefix}${suffix}"
        flags=("-D${macro}")
        if [[ "$fmt" == iq1_* ]]; then flags+=(-DUSE_IQ_GRID); fi
        if [[ "$suffix" == "_id" ]]; then flags+=(-DEXPERT_ID); fi
    if [[ "$suffix" == "_dual" ]]; then flags+=(-DDUAL_SHARED_GATE); fi
        if [[ "$suffix" == "_gate_up" ]]; then flags+=(-DFUSED_GATE_UP); fi
    if [[ "$suffix" == "_gate_up_id" ]]; then flags+=(-DEXPERT_ID -DFUSED_GATE_UP); fi
        if [[ "$suffix" == "_grouped_id" ]]; then flags+=(-DEXPERT_ID -DGROUPED_TILES); fi
        if [[ "$suffix" == "_gate_up_grouped_id" ]]; then flags+=(-DEXPERT_ID -DFUSED_GATE_UP -DGROUPED_TILES); fi
        if [[ "${CHECK_MODE}" -eq 1 ]]; then
          target="${TMP_DIR}/${base}.spv"
        else
          target="${OUT_DIR}/${base}.spv"
        fi
        glslc "${flags[@]}" --target-env="${target_env}" -O "${src}" -o "${target}"
        spirv-val --target-env "${target_env}" "${target}"
        if [[ "${CHECK_MODE}" -eq 1 ]]; then
          committed="${OUT_DIR}/${base}.spv"
          if [[ ! -f "${committed}" ]]; then
            echo "Error: Missing committed SPIR-V for ${base}. Run Shaders/compile.sh." >&2
            exit 1
          fi
          spirv-val --target-env "${target_env}" "${committed}"
        fi
        count=$((count + 1))
      done
    done
    continue
  fi
  if [[ "$name" == "linear_iq" || "$name" == "linear_iq_dp4a" ]]; then
    is_dp4a=0
    if [[ "$name" == "linear_iq_dp4a" ]]; then
      is_dp4a=1
    fi
    for fmt_pair in \
      "iq2_xxs:FORMAT_IQ2_XXS" \
      "iq2_xs:FORMAT_IQ2_XS" \
      "iq2_s:FORMAT_IQ2_S" \
      "iq3_xxs:FORMAT_IQ3_XXS" \
      "iq3_s:FORMAT_IQ3_S"
    do
      fmt="${fmt_pair%%:*}"
      macro="${fmt_pair##*:}"
      if [[ "${is_dp4a}" -eq 1 ]]; then
        iq_variants=("" "_id" "_gate_up_id" "_grouped_id" "_gate_up_grouped_id")
        target_env="vulkan1.3"
        prefix="linear_${fmt}_dp4a"
      else
        iq_variants=("" "_id")
        target_env="vulkan1.2"
        prefix="linear_${fmt}"
      fi
      for suffix in "${iq_variants[@]}"; do
        base="${prefix}${suffix}"
        flags=("-D${macro}")
        if [[ "$suffix" == "_id" ]]; then flags+=(-DEXPERT_ID); fi
    if [[ "$suffix" == "_dual" ]]; then flags+=(-DDUAL_SHARED_GATE); fi
        if [[ "$suffix" == "_gate_up" ]]; then flags+=(-DFUSED_GATE_UP); fi
    if [[ "$suffix" == "_gate_up_id" ]]; then flags+=(-DEXPERT_ID -DFUSED_GATE_UP); fi
        if [[ "$suffix" == "_grouped_id" ]]; then flags+=(-DEXPERT_ID -DGROUPED_TILES); fi
        if [[ "$suffix" == "_gate_up_grouped_id" ]]; then flags+=(-DEXPERT_ID -DFUSED_GATE_UP -DGROUPED_TILES); fi
        if [[ "${CHECK_MODE}" -eq 1 ]]; then
          target="${TMP_DIR}/${base}.spv"
        else
          target="${OUT_DIR}/${base}.spv"
        fi
        glslc "${flags[@]}" --target-env="${target_env}" -O "${src}" -o "${target}"
        spirv-val --target-env "${target_env}" "${target}"
        if [[ "${CHECK_MODE}" -eq 1 ]]; then
          committed="${OUT_DIR}/${base}.spv"
          if [[ ! -f "${committed}" ]]; then
            echo "Error: Missing committed SPIR-V for ${base}. Run Shaders/compile.sh." >&2
            exit 1
          fi
          spirv-val --target-env "${target_env}" "${committed}"
        fi
        count=$((count + 1))
      done
    done
    continue
  fi
  variants=("")
  case "$name" in
    linear_f32|linear_q2_k|linear_q3_k|linear_q4_k|linear_q5_k|linear_q6_k|linear_iq4_nl|linear_iq4_xs) variants+=("_id") ;;
    linear_f32_vec4) variants+=("_dual") ;;
    linear_q8_0) variants+=("_id" "_vec4") ;;
    linear_q8_0_vec1) variants+=("_vec4") ;;
    linear_q8_0_vec1_2col_vec4) variants+=("_r4") ;;
    linear_q8_0_coopmat32) variants+=("_m64") ;;
    moe_group_tiles_split) variants=("_16" "_32" "_32_d64") ;;
    silu_mul_tiles) variants=("_16" "_32" "_16_vec4" "_32_vec4") ;;
    rmsnorm|elementwise_unary|elementwise_binary|reduce_splitk_f32|moe_reduce_weighted_id|hc_sigmoid_mul_reduce|split_q_gate) variants+=("_vec4") ;;
    gdn_rmsnorm_silu_mul) variants+=("_q81" "_vec4" "_vec4_q81") ;;
    hc_stream_inject_rmsnorm) variants+=("_vec4" "_vec4_ms4") ;;
    hc_up_sigmoid_mul_mean_q8_0) variants+=("_4warp") ;;
    gated_deltanet_step|gated_deltanet_step_vec4|gated_deltanet_conv_step_vec4) variants+=("_snap") ;;
    causal_conv1d_silu) variants+=("_snap" "_tiled_vec4") ;;
    kv_cache_append) variants+=("_vec4") ;;
    gqa_attention_gqa8|gqa_attention_splitk_gqa8_stage1|gqa_attention_sparse_gqa8|gqa_attention_sparse_splitk_gqa8_stage1) variants+=("_q8") ;;
    gqa_attention_gqa8_coopmat) variants+=("_q8" "_sparse" "_sparse_q8") ;;
    linear_q2_k_dp4a|linear_q3_k_dp4a|linear_q6_k_dp4a|linear_q8_0_dp4a|linear_iq4_xs_dp4a) variants+=("_id" "_gate_up_id" "_grouped_id" "_gate_up_grouped_id") ;;
    linear_q6_k_dp4a_2col) variants+=("_r4") ;;
    linear_q4_k_dp4a|linear_q5_k_dp4a) variants+=("_id" "_gate_up" "_gate_up_id" "_grouped_id" "_gate_up_grouped_id") ;;
  esac
  for suffix in "${variants[@]}"; do
    base="$name$suffix"
    flags=()
    if [[ "$suffix" == "_id" ]]; then flags+=(-DEXPERT_ID); fi
    if [[ "$suffix" == "_dual" ]]; then flags+=(-DDUAL_SHARED_GATE); fi
    if [[ "$suffix" == "_vec4_ms4" ]]; then flags+=(-DVEC4_IO -DMULTI_STREAM_4); fi
    if [[ "$suffix" == "_vec4_q81" ]]; then flags+=(-DVEC4_WARP -DOUTPUT_Q8_1); fi
    if [[ "$suffix" == "_q81" ]]; then flags+=(-DOUTPUT_Q8_1); fi
    if [[ "$suffix" == "_vec4" ]]; then
      if [[ "$name" == "gdn_rmsnorm_silu_mul" ]]; then
        flags+=(-DVEC4_WARP)
      elif [[ "$name" == "rmsnorm" || "$name" == "hc_stream_inject_rmsnorm" || "$name" == "hc_sigmoid_mul_reduce" || "$name" == "split_q_gate" || "$name" == "elementwise_unary" || "$name" == "elementwise_binary" || "$name" == "reduce_splitk_f32" || "$name" == "moe_reduce_weighted_id" ]]; then
        flags+=(-DVEC4_IO)
      elif [[ "$name" == "kv_cache_append" ]]; then
        flags+=(-DVEC4_COPY)
      else
        flags+=(-DVEC4_INPUT)
      fi
    fi
    if [[ "$suffix" == "_4warp" ]]; then flags+=(-DSTREAM_PARALLEL); fi
    if [[ "$suffix" == "_r4" ]]; then flags+=(-DBATCH4); fi
    if [[ "$suffix" == "_m64" ]]; then flags+=(-DTILE_M64); fi
    if [[ "$suffix" == "_16" ]]; then flags+=(); fi
    if [[ "$suffix" == "_16_vec4" ]]; then flags+=(-DVEC4_IO); fi
    if [[ "$suffix" == "_32" ]]; then flags+=(-DCOOP_M32 -DDOWN_M32); fi
    if [[ "$suffix" == "_32_vec4" ]]; then flags+=(-DCOOP_M32 -DVEC4_IO); fi
    if [[ "$suffix" == "_32_d64" ]]; then flags+=(-DCOOP_M32 -DDOWN_M64); fi
    if [[ "$suffix" == "_snap" ]]; then flags+=(-DCAPTURE_SNAPSHOTS); fi
    if [[ "$suffix" == "_tiled_vec4" ]]; then flags+=(-DTILED_VEC4); fi
    if [[ "$suffix" == "_q8" ]]; then flags+=(-DKV_Q8); fi
    if [[ "$suffix" == "_sparse" ]]; then flags+=(-DSPARSE_ATTN); fi
    if [[ "$suffix" == "_sparse_q8" ]]; then flags+=(-DSPARSE_ATTN -DKV_Q8); fi
    if [[ "$suffix" == "_gate_up" ]]; then flags+=(-DFUSED_GATE_UP); fi
    if [[ "$suffix" == "_gate_up_id" ]]; then flags+=(-DEXPERT_ID -DFUSED_GATE_UP); fi
    if [[ "$suffix" == "_grouped_id" ]]; then flags+=(-DEXPERT_ID -DGROUPED_TILES); fi
    if [[ "$suffix" == "_gate_up_grouped_id" ]]; then flags+=(-DEXPERT_ID -DFUSED_GATE_UP -DGROUPED_TILES); fi
    if [[ "${CHECK_MODE}" -eq 1 ]]; then
      target="${TMP_DIR}/${base}.spv"
    else
      target="${OUT_DIR}/${base}.spv"
    fi

    target_env="vulkan1.2"
    if [[ "${base}" == *_coopmat || "${base}" == *_coopmat_* || "${base}" == *_coopmat32 || "${base}" == *_coopmat32_* || "${base}" == *_coopmat64 || "${base}" == *_dp4a || "${base}" == *_dp4a_* ]]; then
      target_env="vulkan1.3"
    fi

    glslc "${flags[@]}" --target-env="${target_env}" -O "${src}" -o "${target}"
    spirv-val --target-env "${target_env}" "${target}"

    if [[ "${CHECK_MODE}" -eq 1 ]]; then
      committed="${OUT_DIR}/${base}.spv"
      if [[ ! -f "${committed}" ]]; then
        echo "Error: Missing committed SPIR-V for ${base}.comp. Run Shaders/compile.sh." >&2
        exit 1
      fi
      spirv-val --target-env "${target_env}" "${committed}"
    fi
    count=$((count + 1))
  done
done

if [[ "${CHECK_MODE}" -eq 1 ]]; then
  current_manifest="${TMP_DIR}/glsl.sha256"
  generate_manifest "${current_manifest}"
  if [[ ! -f "${MANIFEST}" ]] || ! cmp -s "${current_manifest}" "${MANIFEST}"; then
    echo "Error: Shaders/glsl.sha256 is out of date. Recompile SPIR-V and update Shaders/glsl.sha256." >&2
    exit 1
  fi
else
  generate_manifest "${MANIFEST}"
fi

echo "Compiled and validated ${count} SPIR-V compute shaders (baseline=vulkan1.2, coopmat/dp4a=vulkan1.3)."
