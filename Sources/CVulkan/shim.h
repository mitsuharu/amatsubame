#pragma once

#include <vulkan/vulkan.h>

// Swift の Clang インポータは関数形式マクロを展開できないため、
// Vulkan API バージョン計算マクロをインライン関数として公開する。
static inline uint32_t amatsubame_vk_make_api_version(
  uint32_t variant,
  uint32_t major,
  uint32_t minor,
  uint32_t patch
) {
  return VK_MAKE_API_VERSION(variant, major, minor, patch);
}

static inline uint32_t amatsubame_vk_api_version_major(uint32_t version) {
  return VK_API_VERSION_MAJOR(version);
}

static inline uint32_t amatsubame_vk_api_version_minor(uint32_t version) {
  return VK_API_VERSION_MINOR(version);
}

static inline uint32_t amatsubame_vk_api_version_patch(uint32_t version) {
  return VK_API_VERSION_PATCH(version);
}
