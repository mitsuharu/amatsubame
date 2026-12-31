// swift-tools-version: 6.0
// Swift 6.x 全環境（Ubuntu 26.04 / Windows / macOS Xcode 26.x）でビルドできるよう
// ツールバージョン下限を 6.0 にしつつ、Swift 6 言語モード（Strict Concurrency）を有効化する。

import Foundation
import PackageDescription

// Linux では標準の pkg-config (libvulkan-dev) 経由で CVulkan をリンクする。
// Windows は VULKAN_SDK 環境変数が設定されている場合のみ CVulkan を有効化し、
// macOS および Vulkan SDK 未導入の Windows 環境でも Tier 1 ビルド・テストを通せるようにする。
#if os(Linux)
  let enableCVulkan = true
  let vulkanPkgConfig: String? = "vulkan"
#elseif os(Windows)
  let vulkanPkgConfig: String? = nil
  let enableCVulkan = ProcessInfo.processInfo.environment["VULKAN_SDK"] != nil
#else
  let vulkanPkgConfig: String? = nil
  let enableCVulkan = false
#endif

#if os(macOS)
  let enableMetal = true
#else
  let enableMetal = false
#endif

var vulkanTargetDependencies: [Target.Dependency] = [
  "AmatsubameCore",
  "AmatsubameBackend",
]
if enableCVulkan {
  vulkanTargetDependencies.append("CVulkan")
}

var targets: [Target] = [
  .target(
    name: "CAmatsubameSIMD",
    publicHeadersPath: "include"
  ),
  .target(
    name: "AmatsubameCore",
    dependencies: ["CAmatsubameSIMD"]
  ),
  .target(
    name: "AmatsubameWeights",
    dependencies: ["AmatsubameCore"]
  ),
  .target(
    name: "AmatsubameTokenizer",
    dependencies: ["AmatsubameCore"]
  ),
  .target(
    name: "AmatsubameBackend",
    dependencies: ["AmatsubameCore"]
  ),
  .target(
    name: "AmatsubameCPU",
    dependencies: ["AmatsubameCore", "AmatsubameBackend"]
  ),
  .target(
    name: "AmatsubameVulkan",
    dependencies: vulkanTargetDependencies,
    exclude: enableCVulkan ? [] : ["Shaders"],
    resources: enableCVulkan ? [.copy("Shaders")] : [],
    linkerSettings: enableCVulkan ? [
      .linkedLibrary("vulkan-1", .when(platforms: [.windows])),
      .linkedLibrary("vulkan", .when(platforms: [.linux])),
    ] : []
  ),
  .target(
    name: "AmatsubameMetal",
    dependencies: ["AmatsubameCore", "AmatsubameBackend"],
    exclude: enableMetal ? [] : ["Shaders"],
    resources: enableMetal ? [.copy("Shaders")] : [],
    linkerSettings: enableMetal ? [.linkedFramework("Metal")] : []
  ),
  .target(
    name: "AmatsubameModel",
    dependencies: ["AmatsubameCore", "AmatsubameWeights", "AmatsubameBackend"]
  ),
  .target(
    name: "AmatsubameServer",
    dependencies: [
      "AmatsubameCore",
      "AmatsubameWeights",
      "AmatsubameBackend",
      "AmatsubameModel",
      "AmatsubameTokenizer",
    ],
    linkerSettings: [
      // Windows のシステムトレイ（Shell_NotifyIconW / RegisterHotKey / ポップアップメニュー / クリップボード）用。
      .linkedLibrary("user32", .when(platforms: [.windows])),
      .linkedLibrary("shell32", .when(platforms: [.windows])),
    ]
  ),
  .executableTarget(
    name: "amatsubame",
    dependencies: [
      "AmatsubameCore",
      "AmatsubameWeights",
      "AmatsubameTokenizer",
      "AmatsubameBackend",
      "AmatsubameCPU",
      "AmatsubameVulkan",
      "AmatsubameMetal",
      "AmatsubameModel",
      "AmatsubameServer",
    ]
  ),
  .testTarget(
    name: "AmatsubameCoreTests",
    dependencies: [
      "AmatsubameCore",
      "AmatsubameWeights",
      "AmatsubameTokenizer",
      "AmatsubameBackend",
      "AmatsubameCPU",
      "AmatsubameModel",
      "AmatsubameServer",
    ]
  ),
  .testTarget(
    name: "AmatsubameWeightsTests",
    dependencies: [
      "AmatsubameCore",
      "AmatsubameWeights",
    ]
  ),
  .testTarget(
    name: "AmatsubameTokenizerTests",
    dependencies: [
      "AmatsubameCore",
      "AmatsubameTokenizer",
    ]
  ),
  .testTarget(
    name: "AmatsubameBackendTests",
    dependencies: [
      "AmatsubameCore",
      "AmatsubameBackend",
      "AmatsubameCPU",
    ]
  ),
  .testTarget(
    name: "AmatsubameCPUTests",
    dependencies: [
      "AmatsubameCore",
      "AmatsubameBackend",
      "AmatsubameCPU",
    ]
  ),
  .testTarget(
    name: "AmatsubameVulkanTests",
    dependencies: [
      "AmatsubameCore",
      "AmatsubameWeights",
      "AmatsubameBackend",
      "AmatsubameCPU",
      "AmatsubameVulkan",
      "AmatsubameModel",
    ]
  ),
  .testTarget(
    name: "AmatsubameMetalTests",
    dependencies: [
      "AmatsubameCore",
      "AmatsubameWeights",
      "AmatsubameBackend",
      "AmatsubameCPU",
      "AmatsubameMetal",
      "AmatsubameModel",
    ]
  ),
  .testTarget(
    name: "AmatsubameModelTests",
    dependencies: [
      "AmatsubameCore",
      "AmatsubameWeights",
      "AmatsubameBackend",
      "AmatsubameCPU",
      "AmatsubameModel",
    ],
    resources: [
      .copy("Fixtures")
    ]
  ),
  .testTarget(
    name: "AmatsubameServerTests",
    dependencies: [
      "AmatsubameCore",
      "AmatsubameWeights",
      "AmatsubameBackend",
      "AmatsubameCPU",
      "AmatsubameModel",
      "AmatsubameTokenizer",
      "AmatsubameServer",
    ]
  ),
]

if enableCVulkan {
  targets.insert(
    .systemLibrary(
      name: "CVulkan",
      pkgConfig: vulkanPkgConfig
    ),
    at: 0
  )
}

let package = Package(
  name: "amatsubame",
  // macOS は Apple Silicon + Metal 3 / Swift Concurrency (`MainActor.assumeIsolated`) を前提に macOS 14+ とする。
  platforms: [.macOS(.v14)],
  products: [
    .executable(name: "amatsubame", targets: ["amatsubame"]),
    .library(name: "AmatsubameCore", targets: ["AmatsubameCore"]),
    .library(name: "AmatsubameWeights", targets: ["AmatsubameWeights"]),
    .library(name: "AmatsubameTokenizer", targets: ["AmatsubameTokenizer"]),
    .library(name: "AmatsubameBackend", targets: ["AmatsubameBackend"]),
    .library(name: "AmatsubameCPU", targets: ["AmatsubameCPU"]),
    .library(name: "AmatsubameVulkan", targets: ["AmatsubameVulkan"]),
    .library(name: "AmatsubameMetal", targets: ["AmatsubameMetal"]),
    .library(name: "AmatsubameModel", targets: ["AmatsubameModel"]),
    .library(name: "AmatsubameServer", targets: ["AmatsubameServer"]),
  ],
  targets: targets
)
