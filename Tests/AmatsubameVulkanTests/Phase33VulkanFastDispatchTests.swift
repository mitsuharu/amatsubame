import Foundation
import Testing

#if canImport(CVulkan)
  @testable import AmatsubameVulkan

  @Suite("Phase 33-1 Vulkan FastASCIIStringMap & Subgroup Size Tests")
  struct Phase33VulkanFastDispatchTests {
    @Test("FastASCIIStringMap handles insert, lookup, update, auto-grow, and removeAll")
    func testFastASCIIStringMap() {
      var map = FastASCIIStringMap<Int>(initialCapacity: 16)
      #expect(map.count == 0)
      #expect(map.lookup("missing") == nil)

      for i in 0..<200 {
        let key = "linear_q8_0_coopmat_variant_\(i)"
        map.insert(i * 10, forKey: key)
      }
      #expect(map.count == 200)
      for i in 0..<200 {
        #expect(map.lookup("linear_q8_0_coopmat_variant_\(i)") == i * 10)
      }
      #expect(map.lookup("linear_q8_0_coopmat_variant_999") == nil)

      // 既存キーの上書き更新
      map.insert(777, forKey: "linear_q8_0_coopmat_variant_42")
      #expect(map.count == 200)
      #expect(map.lookup("linear_q8_0_coopmat_variant_42") == 777)

      // 空文字列や短いキー、異なる長さの接頭辞一致キーを区別できること
      map.insert(1, forKey: "")
      map.insert(2, forKey: "a")
      map.insert(3, forKey: "ab")
      map.insert(4, forKey: "abc")
      #expect(map.lookup("") == 1)
      #expect(map.lookup("a") == 2)
      #expect(map.lookup("ab") == 3)
      #expect(map.lookup("abc") == 4)
      #expect(map.lookup("abcd") == nil)

      map.removeAll()
      #expect(map.count == 0)
      #expect(map.lookup("linear_q8_0_coopmat_variant_0") == nil)
      map.insert(99, forKey: "reused_key")
      #expect(map.lookup("reused_key") == 99)
    }

    @Test("requiresSubgroupSize32 covers fused GDN conv+step kernels")
    func testRequiresSubgroupSize32CoversGDNConvStep() {
      #expect(VulkanPipelineCache.requiresSubgroupSize32(named: "gated_deltanet_conv_step_vec4"))
      #expect(
        VulkanPipelineCache.requiresSubgroupSize32(named: "gated_deltanet_conv_step_vec4_snap"))
      #expect(VulkanPipelineCache.requiresSubgroupSize32(named: "gated_deltanet_step_vec4"))
      #expect(!VulkanPipelineCache.requiresSubgroupSize32(named: "causal_conv1d_silu"))
    }
  }
#endif
