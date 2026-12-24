import AmatsubameCore
import AmatsubameWeights
import Foundation
import Testing

@Suite("Safetensors mmap リーダーと WeightStore")
struct SafetensorsTests {
  private func makeTempDirectory() throws -> URL {
    let dir = FileManager.default.temporaryDirectory
      .appendingPathComponent("amatsubame-weights-test-\(UUID().uuidString)")
    try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
    return dir
  }

  private func float32Data(_ values: [Float]) -> Data {
    var data = Data(capacity: values.count * 4)
    for value in values {
      var bits = value.bitPattern.littleEndian
      withUnsafeBytes(of: &bits) { data.append(contentsOf: $0) }
    }
    return data
  }

  private func bfloat16Data(_ values: [Float]) -> Data {
    var data = Data(capacity: values.count * 2)
    for value in values {
      var bits = BFloat16Bits(value).bitPattern.littleEndian
      withUnsafeBytes(of: &bits) { data.append(contentsOf: $0) }
    }
    return data
  }

  private func float16Data(_ values: [Float]) -> Data {
    var data = Data(capacity: values.count * 2)
    for value in values {
      var bits = Float16Bits(value).bitPattern.littleEndian
      withUnsafeBytes(of: &bits) { data.append(contentsOf: $0) }
    }
    return data
  }

  @Test("単一 Safetensors ファイルの書き出しと mmap 読み込みで F32/BF16/FP16 が正確に復元される")
  func singleFileRoundTrip() throws {
    let dir = try makeTempDirectory()
    defer { try? FileManager.default.removeItem(at: dir) }

    let fileURL = dir.appendingPathComponent("model.safetensors")
    let f32Values: [Float] = [1.25, -3.5, 0.0, 42.0]
    let bf16Values: [Float] = [1.0, -2.5, 0.5, 8.0]
    let f16Values: [Float] = [0.25, -1.5, 3.0, 16.0]

    let entries = [
      try SafetensorsWriteEntry(
        name: "weight.f32",
        dtype: .float32,
        shape: try TensorShape([2, 2]),
        data: float32Data(f32Values)
      ),
      try SafetensorsWriteEntry(
        name: "weight.bf16",
        dtype: .bfloat16,
        shape: try TensorShape([4]),
        data: bfloat16Data(bf16Values)
      ),
      try SafetensorsWriteEntry(
        name: "weight.f16",
        dtype: .float16,
        shape: try TensorShape([2, 2]),
        data: float16Data(f16Values)
      ),
      try SafetensorsWriteEntry(
        name: "empty.f32",
        dtype: .float32,
        shape: try TensorShape([0, 4]),
        data: Data()
      ),
    ]
    try SafetensorsWriter.write(
      entries: entries,
      metadata: ["format": "pt", "model": "tiny-qwen4"],
      to: fileURL
    )

    let file = try SafetensorsFile(contentsOf: fileURL)
    file.advise(.sequential)
    #expect(file.metadataHeader["format"] == "pt")
    #expect(file.tensorNames == ["empty.f32", "weight.bf16", "weight.f16", "weight.f32"])

    let store = try SafetensorsWeightStore(url: fileURL)
    #expect(store.shardNames == ["model.safetensors"])
    #expect(store.totalWeightBytes == 16 + 8 + 8)
    #expect(try store.loadFloat32(for: "weight.f32") == f32Values)
    #expect(try store.loadFloat32(for: "weight.bf16") == bf16Values)
    #expect(try store.loadFloat32(for: "weight.f16") == f16Values)
    #expect(try store.loadFloat32(for: "empty.f32").isEmpty)
  }

  @Test("複数シャード model.safetensors.index.json から各テンソルを透過的に読み込める")
  func shardedIndexLoading() throws {
    let dir = try makeTempDirectory()
    defer { try? FileManager.default.removeItem(at: dir) }

    let shard1 = "model-00001-of-00002.safetensors"
    let shard2 = "model-00002-of-00002.safetensors"

    try SafetensorsWriter.write(
      entries: [
        try SafetensorsWriteEntry(
          name: "layers.0.norm.weight",
          dtype: .float32,
          shape: try TensorShape([3]),
          data: float32Data([1.0, 2.0, 3.0])
        )
      ],
      to: dir.appendingPathComponent(shard1)
    )
    try SafetensorsWriter.write(
      entries: [
        try SafetensorsWriteEntry(
          name: "layers.1.ple.weight",
          dtype: .bfloat16,
          shape: try TensorShape([2]),
          data: bfloat16Data([-4.0, 5.0])
        )
      ],
      to: dir.appendingPathComponent(shard2)
    )

    let indexJSON = """
      {
        "weight_map": {
          "layers.0.norm.weight": "\(shard1)",
          "layers.1.ple.weight": "\(shard2)"
        }
      }
      """
    try Data(indexJSON.utf8).write(
      to: dir.appendingPathComponent("model.safetensors.index.json")
    )

    let store = try SafetensorsWeightStore(url: dir)
    store.advise(.random, forShard: shard2)
    #expect(store.shardNames == [shard1, shard2])
    #expect(store.tensorNames == ["layers.0.norm.weight", "layers.1.ple.weight"])
    #expect(try store.loadFloat32(for: "layers.0.norm.weight") == [1.0, 2.0, 3.0])
    #expect(try store.loadFloat32(for: "layers.1.ple.weight") == [-4.0, 5.0])
  }

  @Test("複数タスクから同時に mmap テンソルを読み取っても安全に一致する")
  func concurrentReadsAreSafe() async throws {
    let dir = try makeTempDirectory()
    defer { try? FileManager.default.removeItem(at: dir) }

    let fileURL = dir.appendingPathComponent("concurrent.safetensors")
    let expected: [Float] = (0..<128).map { Float($0) * 0.5 }
    try SafetensorsWriter.write(
      entries: [
        try SafetensorsWriteEntry(
          name: "shared.weight",
          dtype: .float32,
          shape: try TensorShape([128]),
          data: float32Data(expected)
        )
      ],
      to: fileURL
    )

    let store = try SafetensorsWeightStore(url: fileURL)
    try await withThrowingTaskGroup(of: [Float].self) { group in
      for _ in 0..<8 {
        group.addTask {
          try store.loadFloat32(for: "shared.weight")
        }
      }
      for try await values in group {
        #expect(values == expected)
      }
    }
  }

  @Test("破損ヘッダ・範囲外オフセット・バイト長不一致・パストラバーサルを拒否する")
  func malformedInputsThrow() throws {
    let dir = try makeTempDirectory()
    defer { try? FileManager.default.removeItem(at: dir) }

    // 1. 8 バイト未満のファイル
    let tinyURL = dir.appendingPathComponent("tiny.safetensors")
    try Data([1, 2, 3]).write(to: tinyURL)
    #expect(throws: WeightsError.self) {
      _ = try SafetensorsFile(contentsOf: tinyURL)
    }

    // 2. ヘッダ長がファイルサイズを超過
    let badLenURL = dir.appendingPathComponent("badlen.safetensors")
    var badLenData = Data()
    var hugeLen = UInt64(9999).littleEndian
    withUnsafeBytes(of: &hugeLen) { badLenData.append(contentsOf: $0) }
    badLenData.append(Data("{}".utf8))
    try badLenData.write(to: badLenURL)
    #expect(throws: WeightsError.self) {
      _ = try SafetensorsFile(contentsOf: badLenURL)
    }

    // 3. data_offsets と shape * dtype のバイト長不一致
    let mismatchURL = dir.appendingPathComponent("mismatch.safetensors")
    let header = Data(#"{"w":{"dtype":"F32","shape":[4],"data_offsets":[0,8]}}"#.utf8)
    var mismatchData = Data()
    var headerLen = UInt64(header.count).littleEndian
    withUnsafeBytes(of: &headerLen) { mismatchData.append(contentsOf: $0) }
    mismatchData.append(header)
    mismatchData.append(Data(repeating: 0, count: 16))
    try mismatchData.write(to: mismatchURL)
    #expect(
      throws: WeightsError.tensorByteLengthMismatch(tensor: "w", expected: 16, actual: 8)
    ) {
      _ = try SafetensorsFile(contentsOf: mismatchURL)
    }

    // 4. index.json のパストラバーサル拒否
    let badIndexURL = dir.appendingPathComponent("bad.index.json")
    try Data(#"{"weight_map":{"w":"../escape.safetensors"}}"#.utf8).write(to: badIndexURL)
    #expect(throws: WeightsError.unsafeShardPath(shard: "../escape.safetensors")) {
      _ = try SafetensorsWeightStore(url: badIndexURL)
    }
  }

  @Test("MappedFile が空ファイル・大容量スライス・複数スレッド同時参照・存在しないファイルを正しく扱う")
  func mappedFileHandlesEmptyConcurrentAndMissingFiles() async throws {
    let dir = try makeTempDirectory()
    defer { try? FileManager.default.removeItem(at: dir) }

    // 1. 空ファイルは 0 バイトとして安全に開ける
    let emptyURL = dir.appendingPathComponent("empty.bin")
    try Data().write(to: emptyURL)
    let emptyMapped = try MappedFile(contentsOf: emptyURL)
    #expect(emptyMapped.byteCount == 0)
    emptyMapped.withUnsafeBytes { raw in
      #expect(raw.isEmpty)
    }

    // 2. 非存在ファイルは fileOpenFailed を投げる
    let missingURL = dir.appendingPathComponent("does-not-exist.bin")
    #expect(throws: WeightsError.self) {
      _ = try MappedFile(contentsOf: missingURL)
    }

    // 3. 1 MiB データの複数スレッド同時読み取りで全バイトが一致する
    let payloadURL = dir.appendingPathComponent("payload.bin")
    let byteCount = 1024 * 1024
    var payload = Data(count: byteCount)
    payload.withUnsafeMutableBytes { raw in
      let ptr = raw.bindMemory(to: UInt8.self)
      for i in 0..<byteCount {
        ptr[i] = UInt8((i &* 31 &+ 7) & 0xFF)
      }
    }
    try payload.write(to: payloadURL)

    let mapped = try MappedFile(contentsOf: payloadURL)
    #expect(mapped.byteCount == byteCount)
    try await withThrowingTaskGroup(of: Bool.self) { group in
      for worker in 0..<8 {
        group.addTask {
          mapped.withUnsafeBytes { raw in
            guard raw.count == byteCount else { return false }
            let strideStart = worker * (byteCount / 8)
            let strideEnd = strideStart + (byteCount / 8)
            for i in strideStart..<strideEnd {
              if raw[i] != UInt8((i &* 31 &+ 7) & 0xFF) {
                return false
              }
            }
            return true
          }
        }
      }
      for try await ok in group {
        #expect(ok)
      }
    }
  }
}
