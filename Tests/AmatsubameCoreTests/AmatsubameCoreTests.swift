import AmatsubameBackend
import AmatsubameCPU
import AmatsubameCore
import AmatsubameModel
import AmatsubameServer
import AmatsubameTokenizer
import AmatsubameWeights
import Testing

@Test("パッケージの基本メタデータと各モジュール名を参照できる")
func packageMetadataAndModuleLinkage() {
  #expect(AmatsubameInfo.name == "amatsubame")
  #expect(!AmatsubameInfo.version.isEmpty)
  #expect(AmatsubameInfo.targetModel == "Qwen4-35B-A3B")

  let modules = [
    WeightsModule.moduleName,
    TokenizerModule.moduleName,
    BackendModule.moduleName,
    CPUModule.moduleName,
    ModelModule.moduleName,
    ServerModule.moduleName,
  ]
  #expect(modules.count == 6)
  #expect(Set(modules).count == 6)
}
