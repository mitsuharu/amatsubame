import Foundation
import Testing

@Suite("Phase 37-2: macOS / MSIX / Dual-OS Homebrew Packaging Tests")
struct Phase37PackagingTests {
  private func repoRootURL() -> URL {
    URL(fileURLWithPath: #filePath)
      .deletingLastPathComponent()
      .deletingLastPathComponent()
      .deletingLastPathComponent()
  }

  @Test("macOS / MSIX テンプレートファイルがすべて揃っている")
  func templatesExist() {
    let root = repoRootURL()
    let fm = FileManager.default
    let requiredPaths = [
      "Packaging/macos/Info.plist.template",
      "Packaging/macos/Amatsubame-Direct.entitlements",
      "Packaging/macos/Amatsubame-MAS.entitlements",
      "Packaging/msix/AppxManifest.xml.template",
      "Packaging/windows/amatsubame.iss.template",
      "Packaging/windows/amatsubame.rc",
      "Scripts/package-macos-release.sh",
      "Scripts/build-msix.ps1",
      "Scripts/build-windows-installer.ps1",
      "site/index.html",
      "site/privacy.html",
      "site/styles.css",
      "site/app.js",
      "site/assets/icon.png",
      "site/.nojekyll",
      ".github/workflows/pages.yml",
    ]
    for rel in requiredPaths {
      #expect(fm.fileExists(atPath: root.appendingPathComponent(rel).path), "Missing \(rel)")
    }
    let privacyHtml = try? String(
      contentsOf: root.appendingPathComponent("site/privacy.html"), encoding: .utf8)
    #expect(privacyHtml?.contains("app.amatsubame.studio") == true)
  }

  @Test("macOS Direct / MAS ステージングおよび Dual-OS Homebrew Formula が正しく生成される")
  func macOSStagingAndDualOSHomebrew() throws {
    #if !os(Windows)
      let root = repoRootURL()
      let fm = FileManager.default
      let work = fm.temporaryDirectory.appendingPathComponent(
        "amatsubame-phase37-pkg-\(UUID().uuidString)")
      defer { try? fm.removeItem(at: work) }
      try fm.createDirectory(at: work, withIntermediateDirectories: true)

      // 1. 擬似 macOS ビルド出力（バイナリ + Metal リソースバンドル）
      let fakeBin = work.appendingPathComponent("fake-macos-bin")
      let fakeMetalBundle = fakeBin.appendingPathComponent("amatsubame_AmatsubameMetal.bundle")
      try fm.createDirectory(at: fakeMetalBundle, withIntermediateDirectories: true)
      let binPath = fakeBin.appendingPathComponent("amatsubame")
      try Data("#!/bin/sh\necho amatsubame 1.0.0\n".utf8).write(to: binPath)
      try fm.setAttributes([.posixPermissions: 0o755], ofItemAtPath: binPath.path)
      try Data("// fake shader\n".utf8).write(
        to: fakeMetalBundle.appendingPathComponent("metal_common.h"))

      // 2. Direct モード --stage-only 検証（CLI .tar.gz + .app バンドル）
      let directOut = work.appendingPathComponent("direct-out")
      let directProc = Process()
      directProc.executableURL = URL(fileURLWithPath: "/usr/bin/env")
      directProc.arguments = [
        "bash",
        root.appendingPathComponent("Scripts/package-macos-release.sh").path,
        "--tag", "v1.0.0",
        "--bin-dir", fakeBin.path,
        "--out-dir", directOut.path,
        "--mode", "direct",
        "--build-number", "100",
        "--stage-only",
      ]
      try directProc.run()
      directProc.waitUntilExit()
      #expect(directProc.terminationStatus == 0)

      #expect(
        fm.fileExists(
          atPath: directOut.appendingPathComponent("amatsubame-v1.0.0-macos-arm64.tar.gz").path))
      let directInfoPlist = try String(
        contentsOf: directOut.appendingPathComponent(
          "amatsubame-v1.0.0-macos-arm64-direct-stage/Amatsubame.app/Contents/Info.plist"),
        encoding: .utf8
      )
      #expect(directInfoPlist.contains("<string>app.amatsubame.studio</string>"))
      #expect(directInfoPlist.contains("<string>1.0.0</string>"))
      #expect(directInfoPlist.contains("<string>100</string>"))
      #expect(directInfoPlist.contains("ITSAppUsesNonExemptEncryption"))
      #expect(directInfoPlist.contains("NSAllowsLocalNetworking"))
      #expect(
        fm.fileExists(
          atPath: directOut.appendingPathComponent(
            "amatsubame-v1.0.0-macos-arm64-direct-stage/Amatsubame.app/Contents/Resources/amatsubame_AmatsubameMetal.bundle/metal_common.h"
          ).path
        )
      )

      // 3. MAS モード --stage-only 検証（App Sandbox エンタイトルメント確認）
      let masOut = work.appendingPathComponent("mas-out")
      let masProc = Process()
      masProc.executableURL = URL(fileURLWithPath: "/usr/bin/env")
      masProc.arguments = [
        "bash",
        root.appendingPathComponent("Scripts/package-macos-release.sh").path,
        "--tag", "v1.0.0",
        "--bin-dir", fakeBin.path,
        "--out-dir", masOut.path,
        "--mode", "mas",
        "--stage-only",
      ]
      try masProc.run()
      masProc.waitUntilExit()
      #expect(masProc.terminationStatus == 0)

      let masEnt = try String(
        contentsOf: masOut.appendingPathComponent(
          "amatsubame-v1.0.0-macos-arm64-mas-stage/entitlements.plist"),
        encoding: .utf8
      )
      #expect(masEnt.contains("com.apple.security.app-sandbox"))
      #expect(masEnt.contains("com.apple.security.files.user-selected.read-write"))

      // 4. Dual-OS Homebrew Formula（macOS arm64 + Linux x86_64）生成検証
      let linuxHash = "1111111111111111111111111111111111111111111111111111111111111111"
      let macHash = "3333333333333333333333333333333333333333333333333333333333333333"
      let sumsFile = work.appendingPathComponent("SHA256SUMS.txt")
      try Data(
        """
        \(linuxHash)  amatsubame-v1.0.0-linux-x86_64.tar.gz
        \(macHash)  amatsubame-v1.0.0-macos-arm64.tar.gz
        """.utf8
      ).write(to: sumsFile)

      let formulaOut = work.appendingPathComponent("amatsubame.rb")
      let brewProc = Process()
      brewProc.executableURL = URL(fileURLWithPath: "/usr/bin/env")
      brewProc.arguments = [
        "bash",
        root.appendingPathComponent("Scripts/generate-homebrew-formula.sh").path,
        "--version", "1.0.0",
        "--sha256-file", sumsFile.path,
        "--out-file", formulaOut.path,
      ]
      try brewProc.run()
      brewProc.waitUntilExit()
      #expect(brewProc.terminationStatus == 0)

      let formulaText = try String(contentsOf: formulaOut, encoding: .utf8)
      #expect(formulaText.contains("on_macos do"))
      #expect(formulaText.contains("amatsubame-v1.0.0-macos-arm64.tar.gz"))
      #expect(formulaText.contains(#"sha256 "\#(macHash)""#))
      #expect(formulaText.contains("on_linux do"))
      #expect(formulaText.contains("amatsubame-v1.0.0-linux-x86_64.tar.gz"))
      #expect(formulaText.contains(#"sha256 "\#(linuxHash)""#))
    #endif
  }

  @Test("Windows MSIX ステージングと AppxManifest.xml 生成（makeappx 導入時は実 .msix 梱包）が成功する")
  func windowsMsixStagingAndPacking() throws {
    #if os(Windows)
      let root = repoRootURL()
      let fm = FileManager.default
      let work = fm.temporaryDirectory.appendingPathComponent(
        "amatsubame-phase37-msix-\(UUID().uuidString)")
      defer { try? fm.removeItem(at: work) }

      let fakeSrc = work.appendingPathComponent("fake-win-bin")
      try fm.createDirectory(at: fakeSrc, withIntermediateDirectories: true)
      try Data("MZ-fake-exe".utf8).write(to: fakeSrc.appendingPathComponent("amatsubame.exe"))

      let stageOut = work.appendingPathComponent("stage-out")
      let stageProc = Process()
      stageProc.executableURL = URL(
        fileURLWithPath: "C:\\Windows\\System32\\WindowsPowerShell\\v1.0\\powershell.exe")
      stageProc.arguments = [
        "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass",
        "-File", root.appendingPathComponent("Scripts/build-msix.ps1").path,
        "-Tag", "v1.0.0",
        "-SourceDir", fakeSrc.path,
        "-OutDir", stageOut.path,
        "-Publisher", "CN=12345678-1234-1234-1234-1234567890AB",
        "-StageOnly",
      ]
      try stageProc.run()
      stageProc.waitUntilExit()
      #expect(stageProc.terminationStatus == 0)

      let stagedDir = stageOut.appendingPathComponent("amatsubame-v1.0.0-windows-x64-msix-stage")
      let manifest = try String(
        contentsOf: stagedDir.appendingPathComponent("AppxManifest.xml"), encoding: .utf8)
      #expect(manifest.contains(#"Version="1.0.0.0""#))
      #expect(manifest.contains(#"Publisher="CN=12345678-1234-1234-1234-1234567890AB""#))
      #expect(manifest.contains(#"uap10:Parameters="app""#))
      #expect(manifest.contains(#"Alias="amatsubame.exe""#))
      #expect(manifest.contains(#"rescap:Capability Name="runFullTrust""#))
      #expect(fm.fileExists(atPath: stagedDir.appendingPathComponent("Assets/StoreLogo.png").path))
      #expect(
        fm.fileExists(atPath: stagedDir.appendingPathComponent("Assets/Wide310x150Logo.png").path))

      // Windows SDK の makeappx.exe が存在する環境では実際の .msix パッケージ生成も検証する。
      let kitsRoot = "C:\\Program Files (x86)\\Windows Kits\\10\\bin"
      if fm.fileExists(atPath: kitsRoot) {
        let packOut = work.appendingPathComponent("pack-out")
        let packProc = Process()
        packProc.executableURL = URL(
          fileURLWithPath: "C:\\Windows\\System32\\WindowsPowerShell\\v1.0\\powershell.exe")
        packProc.arguments = [
          "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass",
          "-File", root.appendingPathComponent("Scripts/build-msix.ps1").path,
          "-Tag", "v1.0.0",
          "-SourceDir", fakeSrc.path,
          "-OutDir", packOut.path,
        ]
        try packProc.run()
        packProc.waitUntilExit()
        #expect(packProc.terminationStatus == 0)
        #expect(
          fm.fileExists(
            atPath: packOut.appendingPathComponent("amatsubame-v1.0.0-windows-x86_64.msix").path))
        #expect(
          fm.fileExists(
            atPath: packOut.appendingPathComponent("amatsubame-v1.0.0-windows-x86_64.msix.sha256")
              .path))
      }
    #endif
  }
}
