// swift-tools-version: 6.0
// Swift 6.x 全環境（Ubuntu 26.04 / Windows / macOS Xcode 26.x）でビルドできるよう
// ツールバージョン下限を 6.0 にしつつ、Swift 6 言語モード（Strict Concurrency）を有効化する。

import PackageDescription

let package = Package(
  name: "amatsubame",
  products: [
    .executable(name: "amatsubame", targets: ["amatsubame"]),
    .library(name: "AmatsubameCore", targets: ["AmatsubameCore"]),
    .library(name: "AmatsubameWeights", targets: ["AmatsubameWeights"]),
    .library(name: "AmatsubameTokenizer", targets: ["AmatsubameTokenizer"]),
    .library(name: "AmatsubameBackend", targets: ["AmatsubameBackend"]),
    .library(name: "AmatsubameCPU", targets: ["AmatsubameCPU"]),
    .library(name: "AmatsubameModel", targets: ["AmatsubameModel"]),
    .library(name: "AmatsubameServer", targets: ["AmatsubameServer"]),
  ],
  targets: [
    .target(name: "AmatsubameCore"),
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
      name: "AmatsubameModel",
      dependencies: ["AmatsubameCore", "AmatsubameWeights", "AmatsubameBackend"]
    ),
    .target(
      name: "AmatsubameServer",
      dependencies: ["AmatsubameCore", "AmatsubameModel", "AmatsubameTokenizer"]
    ),
    .executableTarget(
      name: "amatsubame",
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
  ]
)
