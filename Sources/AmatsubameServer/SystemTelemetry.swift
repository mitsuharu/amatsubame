import AmatsubameModel
// リアルタイムパフォーマンスモニター向けの GPU / CPU / RAM ハードウェアメトリクス。
import Foundation

// Linux (/proc/stat, /proc/meminfo) + Windows (Win32) + NVIDIA (nvidia-smi) + 非 NVIDIA Vulkan GPU の軽量テレメトリ収集器。
// 推論スループットへ影響しないよう最小 0.8 秒間隔で結果をキャッシュし、
// nvidia-smi 未導入環境（AMD / Intel Arc / CI / macOS）でもフォールバックプロバイダ（Vulkan 直接列挙）で GPU を認識する。
#if os(Windows)
  import WinSDK
#elseif os(macOS)
  import Darwin
#endif

public struct GPUHardwareMetrics: Sendable, Codable, Equatable {
  public let index: Int?
  public let uuid: String?
  public let name: String
  public let utilizationPercent: Double?
  public let vramUsedBytes: UInt64?
  public let vramTotalBytes: UInt64?
  public let temperatureC: Double?
  public let powerWatts: Double?
  public let powerLimitWatts: Double?
  public let smClockMHz: Double?
  public let maxSmClockMHz: Double?
  public let throttleReasons: String?

  enum CodingKeys: String, CodingKey {
    case name, index, uuid
    case utilizationPercent = "utilization_percent"
    case vramUsedBytes = "vram_used_bytes"
    case vramTotalBytes = "vram_total_bytes"
    case temperatureC = "temperature_c"
    case powerWatts = "power_watts"
    case powerLimitWatts = "power_limit_watts"
    case smClockMHz = "sm_clock_mhz"
    case maxSmClockMHz = "max_sm_clock_mhz"
    case throttleReasons = "throttle_reasons"
  }

  public init(
    name: String,
    index: Int? = nil,
    uuid: String? = nil,
    utilizationPercent: Double? = nil,
    vramUsedBytes: UInt64? = nil,
    vramTotalBytes: UInt64? = nil,
    temperatureC: Double? = nil,
    powerWatts: Double? = nil,
    powerLimitWatts: Double? = nil,
    smClockMHz: Double? = nil,
    maxSmClockMHz: Double? = nil,
    throttleReasons: String? = nil
  ) {
    self.name = name
    self.index = index
    self.uuid = uuid
    self.utilizationPercent = utilizationPercent
    self.vramUsedBytes = vramUsedBytes
    self.vramTotalBytes = vramTotalBytes
    self.temperatureC = temperatureC
    self.powerWatts = powerWatts
    self.powerLimitWatts = powerLimitWatts
    self.smClockMHz = smClockMHz
    self.maxSmClockMHz = maxSmClockMHz
    self.throttleReasons = throttleReasons
  }

  /// 現在の SM クロック対最大 SM クロック比（`0.0...1.0`）。
  public var clockRatio: Double? {
    guard let cur = smClockMHz, let maxClk = maxSmClockMHz, maxClk > 0, cur >= 0 else {
      return nil
    }
    return min(1.0, max(0.0, cur / maxClk))
  }

  /// NVML `clocks_event_reasons.active` ビットマスクまたは文字列から電力・熱スロットル発生中か判定する。
  /// アイドル（`0x01`）やディスプレイクロック（`0x400`）は正常状態として除外する。
  public var hasActiveThrottling: Bool {
    guard let raw = throttleReasons?.trimmingCharacters(in: .whitespacesAndNewlines),
      !raw.isEmpty
    else {
      return false
    }
    let lowered = raw.lowercased()
    if lowered.hasPrefix("0x"), let mask = UInt64(lowered.dropFirst(2), radix: 16) {
      // SwPowerCap(0x04) | HwSlowdown(0x08) | SwThermal(0x20) | HwThermal(0x40) | HwPowerBrake(0x80)
      let throttleMask: UInt64 = 0x00EC
      return (mask & throttleMask) != 0
    }
    return lowered.contains("thermal") || lowered.contains("power") || lowered.contains("slowdown")
  }

  /// クロック実測・スロットル状態・温度から算出する相対性能スコア（`0.25...1.0`）。
  /// アイドル P8 状態（稼働率 < 25% かつスロットルなし）やテレメトリ未取得 GPU（非 NVIDIA 等）では 1.0 を返す。
  public var effectivePerformanceScore: Double {
    var score = 1.0
    let isUnderLoad = (utilizationPercent ?? 0) >= 25.0
    let throttling = hasActiveThrottling

    if let ratio = clockRatio, isUnderLoad || throttling {
      // 稼働中またはスロットル中の SM クロック低下（例: WDDM 1,530 MHz 固定）を重みへ反映する。
      score *= max(0.25, min(1.0, ratio))
    } else if throttling {
      // クロック未取得だがスロットルフラグのみ立っている場合の安全側ペナルティ。
      let isHardThrottle: Bool
      if let raw = throttleReasons?.lowercased(), raw.hasPrefix("0x"),
        let mask = UInt64(raw.dropFirst(2), radix: 16)
      {
        isHardThrottle = (mask & 0x0048) != 0
      } else {
        isHardThrottle = false
      }
      score *= isHardThrottle ? 0.70 : 0.85
    }

    if let temp = temperatureC {
      if temp >= 85.0 {
        score *= 0.80
      } else if temp >= 80.0 {
        score *= 0.90
      }
    }
    return min(1.0, max(0.25, score))
  }
}
public struct SystemHardwareSnapshot: Sendable, Codable, Equatable {
  public let cpuUsagePercent: Double?
  public let cpuCoreCount: Int
  public let ramUsedBytes: UInt64?
  public let ramTotalBytes: UInt64
  public let processRSSBytes: UInt64?
  public let gpu: GPUHardwareMetrics?
  public let gpus: [GPUHardwareMetrics]

  enum CodingKeys: String, CodingKey {
    case cpuUsagePercent = "cpu_usage_percent"
    case cpuCoreCount = "cpu_core_count"
    case ramUsedBytes = "ram_used_bytes"
    case ramTotalBytes = "ram_total_bytes"
    case processRSSBytes = "process_rss_bytes"
    case gpu, gpus
  }

  public init(
    cpuUsagePercent: Double? = nil,
    cpuCoreCount: Int = ProcessInfo.processInfo.processorCount,
    ramUsedBytes: UInt64? = nil,
    ramTotalBytes: UInt64 = ProcessInfo.processInfo.physicalMemory,
    processRSSBytes: UInt64? = nil,
    gpu: GPUHardwareMetrics? = nil,
    gpus: [GPUHardwareMetrics] = []
  ) {
    self.cpuUsagePercent = cpuUsagePercent
    self.cpuCoreCount = cpuCoreCount
    self.ramUsedBytes = ramUsedBytes
    self.ramTotalBytes = ramTotalBytes
    self.processRSSBytes = processRSSBytes
    self.gpus = gpus.isEmpty ? [gpu].compactMap { $0 } : gpus
    self.gpu = self.gpus.first
  }
}
public final class SystemTelemetryCollector: @unchecked Sendable {
  public typealias FallbackGPUProvider = @Sendable () -> [GPUHardwareMetrics]

  public static let shared = SystemTelemetryCollector()

  private let lock = NSLock()
  private var lastSampleUptime: TimeInterval = 0
  private var cachedSnapshot: SystemHardwareSnapshot?
  private var previousCPUTicks: (total: UInt64, idle: UInt64)?
  private var nvidiaSmiChecked = false
  private var nvidiaSmiPath: String?
  private var fallbackGPUProvider: FallbackGPUProvider?

  public init(fallbackGPUProvider: FallbackGPUProvider? = nil) {
    self.fallbackGPUProvider = fallbackGPUProvider
  }

  /// `nvidia-smi` 非対応 GPU（AMD Radeon / Intel Arc 等）を列挙するフォールバックプロバイダを登録する。
  /// 既存のキャッシュは即座に破棄され、次回の `sample()` から反映される。
  public func setFallbackGPUProvider(_ provider: FallbackGPUProvider?) {
    lock.lock()
    fallbackGPUProvider = provider
    cachedSnapshot = nil
    lastSampleUptime = 0
    lock.unlock()
  }

  public func sample(minIntervalSec: TimeInterval = 0.8) -> SystemHardwareSnapshot {
    let now = ProcessInfo.processInfo.systemUptime
    lock.lock()
    if let cached = cachedSnapshot, (now - lastSampleUptime) < minIntervalSec {
      lock.unlock()
      return cached
    }
    let prevCPU = previousCPUTicks
    let smiPath = resolveNvidiaSmiPathLocked()
    let fallbackProvider = fallbackGPUProvider
    lock.unlock()

    var cpuPercent: Double?
    var newCPUTicks: (total: UInt64, idle: UInt64)?
    var ramUsed: UInt64?
    var ramTotal = ProcessInfo.processInfo.physicalMemory

    #if os(Linux)
      if let statText = try? String(contentsOfFile: "/proc/stat", encoding: .utf8),
        let ticks = Self.parseLinuxCPUStat(statText)
      {
        newCPUTicks = ticks
        if let prevCPU {
          cpuPercent = Self.computeCPUUsagePercent(previous: prevCPU, current: ticks)
        }
      }
      if let memText = try? String(contentsOfFile: "/proc/meminfo", encoding: .utf8),
        let mem = Self.parseLinuxMemInfo(memText)
      {
        ramTotal = mem.totalBytes
        ramUsed = mem.usedBytes
      }
    #elseif os(Windows)
      var idleFT = FILETIME()
      var kernelFT = FILETIME()
      var userFT = FILETIME()
      if GetSystemTimes(&idleFT, &kernelFT, &userFT) {
        let idle = Self.fileTimeToUInt64(idleFT)
        // Win32 GetSystemTimes の kernelTime は idleTime を含むため、total = kernel + user とする。
        let total = Self.fileTimeToUInt64(kernelFT) &+ Self.fileTimeToUInt64(userFT)
        let ticks = (total: total, idle: idle)
        newCPUTicks = ticks
        if let prevCPU {
          cpuPercent = Self.computeCPUUsagePercent(previous: prevCPU, current: ticks)
        }
      }
      var memStatus = MEMORYSTATUSEX()
      memStatus.dwLength = DWORD(MemoryLayout<MEMORYSTATUSEX>.size)
      if GlobalMemoryStatusEx(&memStatus) {
        ramTotal = memStatus.ullTotalPhys
        ramUsed = memStatus.ullTotalPhys &- min(memStatus.ullTotalPhys, memStatus.ullAvailPhys)
      }
    #elseif os(macOS)
      if let ticks = Self.readMacOSCPUTicks() {
        newCPUTicks = ticks
        if let prevCPU {
          cpuPercent = Self.computeCPUUsagePercent(previous: prevCPU, current: ticks)
        }
      }
      if let used = Self.readMacOSMemoryUsedBytes(totalBytes: ramTotal) {
        ramUsed = used
      }
    #endif

    let nvidiaGPUs = smiPath.map { Self.queryNvidiaSmi(executablePath: $0) } ?? []
    let fallbackGPUs = fallbackProvider?() ?? []
    let gpus = Self.mergeGPUDevices(nvidia: nvidiaGPUs, fallback: fallbackGPUs)

    let snapshot = SystemHardwareSnapshot(
      cpuUsagePercent: cpuPercent,
      cpuCoreCount: ProcessInfo.processInfo.processorCount,
      ramUsedBytes: ramUsed,
      ramTotalBytes: ramTotal,
      processRSSBytes: ModelBenchmark.readHostRSSBytes(),
      gpus: gpus
    )

    lock.lock()
    if let newCPUTicks { previousCPUTicks = newCPUTicks }
    cachedSnapshot = snapshot
    lastSampleUptime = now
    lock.unlock()
    return snapshot
  }

  // MARK: - テスト可能な純粋パーサ群

  #if os(Windows)
    private static func fileTimeToUInt64(_ ft: FILETIME) -> UInt64 {
      (UInt64(ft.dwHighDateTime) << 32) | UInt64(ft.dwLowDateTime)
    }
  #elseif os(macOS)
    private static func readMacOSCPUTicks() -> (total: UInt64, idle: UInt64)? {
      var cpuInfo = host_cpu_load_info_data_t()
      var count = mach_msg_type_number_t(
        MemoryLayout<host_cpu_load_info_data_t>.size / MemoryLayout<integer_t>.size
      )
      let kr = withUnsafeMutablePointer(to: &cpuInfo) { ptr in
        ptr.withMemoryRebound(to: integer_t.self, capacity: Int(count)) { intPtr in
          host_statistics(mach_host_self(), HOST_CPU_LOAD_INFO, intPtr, &count)
        }
      }
      guard kr == KERN_SUCCESS else { return nil }
      let user = UInt64(cpuInfo.cpu_ticks.0)
      let sys = UInt64(cpuInfo.cpu_ticks.1)
      let idle = UInt64(cpuInfo.cpu_ticks.2)
      let nice = UInt64(cpuInfo.cpu_ticks.3)
      let total = user &+ sys &+ idle &+ nice
      return (total: total, idle: idle)
    }

    private static func readMacOSMemoryUsedBytes(totalBytes: UInt64) -> UInt64? {
      var stats = vm_statistics64_data_t()
      var count = mach_msg_type_number_t(
        MemoryLayout<vm_statistics64_data_t>.size / MemoryLayout<integer_t>.size
      )
      let kr = withUnsafeMutablePointer(to: &stats) { ptr in
        ptr.withMemoryRebound(to: integer_t.self, capacity: Int(count)) { intPtr in
          host_statistics64(mach_host_self(), HOST_VM_INFO64, intPtr, &count)
        }
      }
      guard kr == KERN_SUCCESS else { return nil }
      let pageSize = UInt64(getpagesize())
      let active = UInt64(stats.active_count)
      let wired = UInt64(stats.wire_count)
      let compressed = UInt64(stats.compressor_page_count)
      let used = (active &+ wired &+ compressed) &* pageSize
      return min(totalBytes, used)
    }
  #endif

  public static func parseNvidiaSmiCSV(_ output: String) -> GPUHardwareMetrics? {
    parseNvidiaDevices(output).first
  }

  public static func parseNvidiaDevices(_ output: String) -> [GPUHardwareMetrics] {
    output.split(whereSeparator: \.isNewline).enumerated().compactMap { offset, line in
      parseDevice(line, offset: offset)
    }
  }

  /// `nvidia-smi` で取得した GPU 群（温度・電力・使用率付き）を優先保持しつつ、
  /// Vulkan 直接列挙等から得た非 NVIDIA GPU（AMD / Intel Arc 等）を UUID 重複排除のうえ統合する。
  public static func mergeGPUDevices(
    nvidia: [GPUHardwareMetrics],
    fallback: [GPUHardwareMetrics]
  ) -> [GPUHardwareMetrics] {
    func normalizedUUID(_ raw: String?) -> String? {
      guard let raw = raw?.trimmingCharacters(in: .whitespacesAndNewlines), !raw.isEmpty else {
        return nil
      }
      let low = raw.lowercased()
      return low.hasPrefix("gpu-") ? String(low.dropFirst(4)) : low
    }

    var merged = nvidia
    var seenUUIDs: Set<String> = Set(nvidia.compactMap { normalizedUUID($0.uuid) })
    for gpu in fallback {
      let loweredName = gpu.name.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
      if loweredName.hasPrefix("microsoft direct3d12")
        || loweredName.hasPrefix("microsoft basic render driver")
      {
        continue
      }
      if let norm = normalizedUUID(gpu.uuid) {
        guard seenUUIDs.insert(norm).inserted else { continue }
      }
      let assignedIndex = nvidia.isEmpty ? (gpu.index ?? merged.count) : merged.count
      merged.append(
        GPUHardwareMetrics(
          name: gpu.name,
          index: assignedIndex,
          uuid: normalizedUUID(gpu.uuid),
          utilizationPercent: gpu.utilizationPercent,
          vramUsedBytes: gpu.vramUsedBytes,
          vramTotalBytes: gpu.vramTotalBytes,
          temperatureC: gpu.temperatureC,
          powerWatts: gpu.powerWatts,
          powerLimitWatts: gpu.powerLimitWatts,
          smClockMHz: gpu.smClockMHz,
          maxSmClockMHz: gpu.maxSmClockMHz,
          throttleReasons: gpu.throttleReasons
        )
      )
    }
    return merged
  }

  private static func parseDevice(_ line: Substring, offset: Int) -> GPUHardwareMetrics? {
    var cols = line.split(separator: ",", omittingEmptySubsequences: false).map {
      $0.trimmingCharacters(in: .whitespaces)
    }
    // 7 列（旧: index/uuid なし）・8 列（index あり）・9 列（index+uuid）・12 列（+SMクロック/最大クロック/スロットル理由）に対応。
    let index: Int
    var uuid: String? = nil
    var rawSmClock: String? = nil
    var rawMaxSmClock: String? = nil
    var rawThrottle: String? = nil

    if cols.count == 12 {
      rawThrottle = cols.removeLast()
      rawMaxSmClock = cols.removeLast()
      rawSmClock = cols.removeLast()
      uuid = cols.removeLast()
      guard let id = Int(cols.removeFirst()), id >= 0 else { return nil }
      index = id
    } else {
      if cols.count == 9 {
        uuid = cols.removeLast()
      }
      if cols.count == 8 {
        guard let id = Int(cols.removeFirst()), id >= 0 else { return nil }
        index = id
      } else if cols.count == 7, Int(cols[0]) == nil {
        index = offset
      } else {
        return nil
      }
    }
    guard !cols[0].isEmpty else { return nil }

    func parseRawDouble(_ raw: String?) -> Double? {
      guard let v = raw, !v.isEmpty, v.uppercased() != "N/A", !v.contains("Not Supported") else {
        return nil
      }
      guard let value = Double(v), value.isFinite, value >= 0 else { return nil }
      return value
    }

    func parseDouble(_ idx: Int) -> Double? {
      guard idx < cols.count else { return nil }
      return parseRawDouble(cols[idx])
    }

    let name = cols[0]
    let util = parseDouble(1)
    let memUsedMiB = parseDouble(2)
    let memTotalMiB = parseDouble(3)
    let temp = parseDouble(4)
    let power = parseDouble(5)
    let powerLimit = parseDouble(6)
    let smClock = parseRawDouble(rawSmClock)
    let maxSmClock = parseRawDouble(rawMaxSmClock)
    let throttle: String? = rawThrottle.flatMap { raw in
      let upper = raw.uppercased()
      if raw.isEmpty || upper == "N/A" || raw.contains("Not Supported") {
        return nil
      }
      return raw
    }

    return GPUHardwareMetrics(
      name: name,
      index: index,
      uuid: uuid.flatMap { $0.hasPrefix("GPU-") ? String($0.dropFirst(4)).lowercased() : nil },
      utilizationPercent: util,
      vramUsedBytes: memUsedMiB.flatMap { UInt64(exactly: $0 * 1024.0 * 1024.0) },
      vramTotalBytes: memTotalMiB.flatMap { UInt64(exactly: $0 * 1024.0 * 1024.0) },
      temperatureC: temp,
      powerWatts: power,
      powerLimitWatts: powerLimit,
      smClockMHz: smClock,
      maxSmClockMHz: maxSmClock,
      throttleReasons: throttle
    )
  }

  public static func parseLinuxCPUStat(_ content: String) -> (total: UInt64, idle: UInt64)? {
    guard let firstLine = content.split(whereSeparator: \.isNewline).first else { return nil }
    let parts = firstLine.split(whereSeparator: \.isWhitespace)
    guard parts.count >= 5, parts[0] == "cpu" else { return nil }
    let values = parts.dropFirst().compactMap { UInt64($0) }
    guard values.count >= 4 else { return nil }
    let idle = values[3] + (values.count > 4 ? values[4] : 0)
    let total = values.reduce(0, +)
    return (total, idle)
  }

  public static func computeCPUUsagePercent(
    previous: (total: UInt64, idle: UInt64),
    current: (total: UInt64, idle: UInt64)
  ) -> Double? {
    guard current.total > previous.total, current.idle >= previous.idle else { return nil }
    let dTotal = Double(current.total - previous.total)
    let dIdle = Double(current.idle - previous.idle)
    guard dTotal > 0 else { return nil }
    let busy = max(0, min(100.0, (1.0 - (dIdle / dTotal)) * 100.0))
    return busy
  }

  public static func parseLinuxMemInfo(_ content: String) -> (
    totalBytes: UInt64, usedBytes: UInt64
  )? {
    var memTotalKB: UInt64?
    var memAvailableKB: UInt64?
    for line in content.split(whereSeparator: \.isNewline) {
      if line.hasPrefix("MemTotal:") {
        memTotalKB = line.split(whereSeparator: \.isWhitespace).dropFirst().first.flatMap {
          UInt64($0)
        }
      } else if line.hasPrefix("MemAvailable:") {
        memAvailableKB = line.split(whereSeparator: \.isWhitespace).dropFirst().first.flatMap {
          UInt64($0)
        }
      }
      if memTotalKB != nil && memAvailableKB != nil { break }
    }
    guard let totalKB = memTotalKB, let availKB = memAvailableKB else { return nil }
    let totalBytes = totalKB * 1024
    let availBytes = min(totalBytes, availKB * 1024)
    return (totalBytes, totalBytes - availBytes)
  }

  private func resolveNvidiaSmiPathLocked() -> String? {
    if nvidiaSmiChecked { return nvidiaSmiPath }
    nvidiaSmiChecked = true
    #if os(Windows)
      let candidates = [
        "C:\\Windows\\System32\\nvidia-smi.exe",
        "C:\\Program Files\\NVIDIA Corporation\\NVSMI\\nvidia-smi.exe",
      ]
    #elseif os(Linux)
      let candidates = [
        "/usr/bin/nvidia-smi",
        "/usr/local/bin/nvidia-smi",
      ]
    #else
      let candidates: [String] = []
    #endif
    for path in candidates where FileManager.default.isExecutableFile(atPath: path) {
      nvidiaSmiPath = path
      return path
    }
    return nil
  }

  private static func queryNvidiaSmi(executablePath: String) -> [GPUHardwareMetrics] {
    let extendedFields =
      "index,name,utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw,power.limit,uuid,clocks.current.sm,clocks.max.sm,clocks_event_reasons.active"
    let legacyFields =
      "index,name,utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw,power.limit,uuid"

    for fields in [extendedFields, legacyFields] {
      let process = Process()
      process.executableURL = URL(fileURLWithPath: executablePath)
      process.arguments = [
        "--query-gpu=\(fields)",
        "--format=csv,noheader,nounits",
      ]
      let outPipe = Pipe()
      process.standardOutput = outPipe
      process.standardError = FileHandle.nullDevice
      do {
        try process.run()
        let data = outPipe.fileHandleForReading.readDataToEndOfFile()
        process.waitUntilExit()
        if process.terminationStatus == 0,
          let text = String(data: data, encoding: .utf8)
        {
          let parsed = parseNvidiaDevices(text)
          if !parsed.isEmpty {
            return parsed
          }
        }
      } catch {
        return []
      }
    }
    return []
  }
}
