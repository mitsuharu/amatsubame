import Foundation

#if canImport(Darwin)
  import Darwin
#elseif canImport(Glibc)
  import Glibc
#endif

public enum MemoryAdvice: Sendable, Hashable {
  case normal
  case sequential
  case random
  case willNeed
}

// 読み取り専用のメモリマップ領域を管理する。
// 初期化後は不変であるため複数スレッドから安全に同時読み取りできる。
public final class MappedFile: @unchecked Sendable {
  public let url: URL
  public let byteCount: Int

  #if canImport(Darwin) || canImport(Glibc)
    private let basePointer: UnsafeMutableRawPointer?
  #else
    private let mappedData: Data
  #endif

  public init(contentsOf url: URL) throws {
    self.url = url

    #if canImport(Darwin) || canImport(Glibc)
      let path = url.path
      let fd = open(path, O_RDONLY)
      guard fd >= 0 else {
        throw WeightsError.fileOpenFailed(path: path, reason: String(cString: strerror(errno)))
      }
      defer { close(fd) }

      var statInfo = stat()
      guard fstat(fd, &statInfo) == 0 else {
        throw WeightsError.fileOpenFailed(path: path, reason: String(cString: strerror(errno)))
      }
      guard statInfo.st_size >= 0 else {
        throw WeightsError.fileOpenFailed(path: path, reason: "Negative file size reported.")
      }
      let size = Int(statInfo.st_size)
      self.byteCount = size

      // POSIX mmap はサイズ 0 に対して EINVAL を返すため、空ファイルはマップせず nil を保持する。
      if size == 0 {
        self.basePointer = nil
        return
      }

      let mapped = mmap(nil, size, PROT_READ, MAP_PRIVATE, fd, 0)
      if mapped == MAP_FAILED || mapped == nil {
        throw WeightsError.memoryMapFailed(path: path, reason: String(cString: strerror(errno)))
      }
      self.basePointer = mapped
    #else
      // Windows では Foundation の mappedIfSafe を用いてファイルマッピングを行う。
      do {
        let data = try Data(contentsOf: url, options: .mappedIfSafe)
        self.mappedData = data
        self.byteCount = data.count
      } catch {
        throw WeightsError.fileOpenFailed(path: url.path, reason: String(describing: error))
      }
    #endif
  }

  deinit {
    #if canImport(Darwin) || canImport(Glibc)
      if let pointer = basePointer, byteCount > 0 {
        munmap(pointer, byteCount)
      }
    #endif
  }

  public func withUnsafeBytes<R>(_ body: (UnsafeRawBufferPointer) throws -> R) rethrows -> R {
    #if canImport(Darwin) || canImport(Glibc)
      let buffer = UnsafeRawBufferPointer(start: basePointer, count: byteCount)
      return try body(buffer)
    #else
      return try mappedData.withUnsafeBytes(body)
    #endif
  }

  // OS のページキャッシュ先読み挙動へヒントを与える（Engram のランダム参照などに有効）。
  public func advise(_ advice: MemoryAdvice) {
    #if canImport(Darwin) || canImport(Glibc)
      guard let pointer = basePointer, byteCount > 0 else { return }
      let flag: Int32
      switch advice {
      case .normal: flag = MADV_NORMAL
      case .sequential: flag = MADV_SEQUENTIAL
      case .random: flag = MADV_RANDOM
      case .willNeed: flag = MADV_WILLNEED
      }
      _ = madvise(pointer, byteCount, flag)
    #endif
  }
}
