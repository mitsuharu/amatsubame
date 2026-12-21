import AmatsubameModel
import Foundation

// リアルタイムパフォーマンスモニター向けの GPU / CPU / RAM ハードウェアメトリクス。
public struct GPUHardwareMetrics: Sendable, Codable, Equatable {
  public let name: String
  public let utilizationPercent: Double?
  public let vramUsedBytes: UInt64?
  public let vramTotalBytes: UInt64?
  public let temperatureC: Double?
  public let powerWatts: Double?
  public let powerLimitWatts: Double?

  enum CodingKeys: String, CodingKey {
    case name
    case utilizationPercent = "utilization_percent"
    case vramUsedBytes = "vram_used_bytes"
    case vramTotalBytes = "vram_total_bytes"
    case temperatureC = "temperature_c"
    case powerWatts = "power_watts"
    case powerLimitWatts = "power_limit_watts"
  }

  public init(
    name: String,
    utilizationPercent: Double? = nil,
    vramUsedBytes: UInt64? = nil,
    vramTotalBytes: UInt64? = nil,
    temperatureC: Double? = nil,
    powerWatts: Double? = nil,
    powerLimitWatts: Double? = nil
  ) {
    self.name = name
    self.utilizationPercent = utilizationPercent
    self.vramUsedBytes = vramUsedBytes
    self.vramTotalBytes = vramTotalBytes
    self.temperatureC = temperatureC
    self.powerWatts = powerWatts
    self.powerLimitWatts = powerLimitWatts
  }
}

public struct SystemHardwareSnapshot: Sendable, Codable, Equatable {
  public let cpuUsagePercent: Double?
  public let cpuCoreCount: Int
  public let ramUsedBytes: UInt64?
  public let ramTotalBytes: UInt64
  public let processRSSBytes: UInt64?
  public let gpu: GPUHardwareMetrics?

  enum CodingKeys: String, CodingKey {
    case cpuUsagePercent = "cpu_usage_percent"
    case cpuCoreCount = "cpu_core_count"
    case ramUsedBytes = "ram_used_bytes"
    case ramTotalBytes = "ram_total_bytes"
    case processRSSBytes = "process_rss_bytes"
    case gpu
  }

  public init(
    cpuUsagePercent: Double? = nil,
    cpuCoreCount: Int = ProcessInfo.processInfo.processorCount,
    ramUsedBytes: UInt64? = nil,
    ramTotalBytes: UInt64 = ProcessInfo.processInfo.physicalMemory,
    processRSSBytes: UInt64? = nil,
    gpu: GPUHardwareMetrics? = nil
  ) {
    self.cpuUsagePercent = cpuUsagePercent
    self.cpuCoreCount = cpuCoreCount
    self.ramUsedBytes = ramUsedBytes
    self.ramTotalBytes = ramTotalBytes
    self.processRSSBytes = processRSSBytes
    self.gpu = gpu
  }
}

// Linux (/proc/stat, /proc/meminfo) + NVIDIA GPU (nvidia-smi) の軽量テレメトリ収集器。
// 推論スループットへ影響しないよう最小 0.8 秒間隔で結果をキャッシュし、
// nvidia-smi 未導入環境（CI / CPU 専用機 / macOS）では初回判定後に呼び出しをスキップする。
public final class SystemTelemetryCollector: @unchecked Sendable {
  public static let shared = SystemTelemetryCollector()

  private let lock = NSLock()
  private var lastSampleUptime: TimeInterval = 0
  private var cachedSnapshot: SystemHardwareSnapshot?
  private var previousCPUTicks: (total: UInt64, idle: UInt64)?
  private var nvidiaSmiChecked = false
  private var nvidiaSmiPath: String?

  public init() {}

  public func sample(minIntervalSec: TimeInterval = 0.8) -> SystemHardwareSnapshot {
    let now = ProcessInfo.processInfo.systemUptime
    lock.lock()
    if let cached = cachedSnapshot, (now - lastSampleUptime) < minIntervalSec {
      lock.unlock()
      return cached
    }
    let prevCPU = previousCPUTicks
    let smiPath = resolveNvidiaSmiPathLocked()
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
    #endif

    let gpu: GPUHardwareMetrics?
    if let smiPath {
      gpu = Self.queryNvidiaSmi(executablePath: smiPath)
    } else {
      gpu = nil
    }

    let snapshot = SystemHardwareSnapshot(
      cpuUsagePercent: cpuPercent,
      cpuCoreCount: ProcessInfo.processInfo.processorCount,
      ramUsedBytes: ramUsed,
      ramTotalBytes: ramTotal,
      processRSSBytes: ModelBenchmark.readHostRSSBytes(),
      gpu: gpu
    )

    lock.lock()
    if let newCPUTicks { previousCPUTicks = newCPUTicks }
    cachedSnapshot = snapshot
    lastSampleUptime = now
    lock.unlock()
    return snapshot
  }

  // MARK: - テスト可能な純粋パーサ群

  public static func parseNvidiaSmiCSV(_ output: String) -> GPUHardwareMetrics? {
    guard
      let firstLine = output.split(whereSeparator: \.isNewline)
        .map({ $0.trimmingCharacters(in: .whitespaces) })
        .first(where: { !$0.isEmpty })
    else {
      return nil
    }
    let cols = firstLine.split(separator: ",").map {
      $0.trimmingCharacters(in: .whitespaces)
    }
    guard cols.count >= 4 else { return nil }

    func parseDouble(_ idx: Int) -> Double? {
      guard idx < cols.count else { return nil }
      let v = cols[idx]
      if v.isEmpty || v.uppercased() == "N/A" || v.contains("Not Supported") { return nil }
      return Double(v)
    }

    let name = cols[0]
    let util = parseDouble(1)
    let memUsedMiB = parseDouble(2)
    let memTotalMiB = parseDouble(3)
    let temp = parseDouble(4)
    let power = parseDouble(5)
    let powerLimit = parseDouble(6)

    return GPUHardwareMetrics(
      name: name,
      utilizationPercent: util,
      vramUsedBytes: memUsedMiB.map { UInt64($0 * 1024.0 * 1024.0) },
      vramTotalBytes: memTotalMiB.map { UInt64($0 * 1024.0 * 1024.0) },
      temperatureC: temp,
      powerWatts: power,
      powerLimitWatts: powerLimit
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

  private static func queryNvidiaSmi(executablePath: String) -> GPUHardwareMetrics? {
    let process = Process()
    process.executableURL = URL(fileURLWithPath: executablePath)
    process.arguments = [
      "--query-gpu=name,utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw,power.limit",
      "--format=csv,noheader,nounits",
    ]
    let outPipe = Pipe()
    process.standardOutput = outPipe
    process.standardError = Pipe()
    do {
      try process.run()
      process.waitUntilExit()
      guard process.terminationStatus == 0 else { return nil }
      let data = outPipe.fileHandleForReading.readDataToEndOfFile()
      guard let text = String(data: data, encoding: .utf8) else { return nil }
      return parseNvidiaSmiCSV(text)
    } catch {
      return nil
    }
  }
}
