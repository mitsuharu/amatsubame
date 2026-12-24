import Foundation

#if canImport(Darwin)
  import Darwin
#elseif canImport(Glibc)
  import Glibc
#elseif os(Windows)
  import WinSDK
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
  #elseif os(Windows)
    private let basePointer: UnsafeMutableRawPointer?
    private let mappingHandle: HANDLE?
    private let fileHandle: HANDLE?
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
    #elseif os(Windows)
      // Windows では Swift Foundation の Data(contentsOf:options:.mappedIfSafe) が大容量ファイルを
      // 真のメモリマップにせず全量ヒープコピーするため、Win32 CreateFileMappingW / MapViewOfFile を直接使う。
      let widePath: [UInt16] = url.standardizedFileURL.withUnsafeFileSystemRepresentation { cStr in
        guard let cStr else {
          return Array(url.path.utf16) + [0]
        }
        return Array(String(cString: cStr).utf16) + [0]
      }
      let shareFlags = DWORD(FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE)
      let flags = DWORD(FILE_ATTRIBUTE_NORMAL | FILE_FLAG_SEQUENTIAL_SCAN)
      let hFile = widePath.withUnsafeBufferPointer { ptr in
        CreateFileW(
          ptr.baseAddress,
          DWORD(GENERIC_READ),
          shareFlags,
          nil,
          DWORD(OPEN_EXISTING),
          flags,
          nil
        )
      }
      guard let hFile, hFile != INVALID_HANDLE_VALUE else {
        throw WeightsError.fileOpenFailed(
          path: url.path,
          reason: "CreateFileW failed (error \(GetLastError()))"
        )
      }

      var fileSize = LARGE_INTEGER()
      guard GetFileSizeEx(hFile, &fileSize) else {
        let err = GetLastError()
        CloseHandle(hFile)
        throw WeightsError.fileOpenFailed(
          path: url.path,
          reason: "GetFileSizeEx failed (error \(err))"
        )
      }
      guard fileSize.QuadPart >= 0 else {
        CloseHandle(hFile)
        throw WeightsError.fileOpenFailed(path: url.path, reason: "Negative file size reported.")
      }
      let size = Int(fileSize.QuadPart)
      self.byteCount = size

      // Win32 CreateFileMappingW はサイズ 0 に対してエラーを返すため、空ファイルはマップせず nil を保持する。
      if size == 0 {
        CloseHandle(hFile)
        self.basePointer = nil
        self.mappingHandle = nil
        self.fileHandle = nil
        return
      }

      guard let hMap = CreateFileMappingW(hFile, nil, DWORD(PAGE_READONLY), 0, 0, nil) else {
        let err = GetLastError()
        CloseHandle(hFile)
        throw WeightsError.memoryMapFailed(
          path: url.path,
          reason: "CreateFileMappingW failed (error \(err))"
        )
      }

      guard let view = MapViewOfFile(hMap, DWORD(FILE_MAP_READ), 0, 0, 0) else {
        let err = GetLastError()
        CloseHandle(hMap)
        CloseHandle(hFile)
        throw WeightsError.memoryMapFailed(
          path: url.path,
          reason: "MapViewOfFile failed (error \(err))"
        )
      }

      self.basePointer = view
      self.mappingHandle = hMap
      self.fileHandle = hFile
    #else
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
    #elseif os(Windows)
      if let pointer = basePointer {
        UnmapViewOfFile(pointer)
      }
      if let hMap = mappingHandle {
        CloseHandle(hMap)
      }
      if let hFile = fileHandle {
        CloseHandle(hFile)
      }
    #endif
  }

  public func withUnsafeBytes<R>(_ body: (UnsafeRawBufferPointer) throws -> R) rethrows -> R {
    #if canImport(Darwin) || canImport(Glibc) || os(Windows)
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
