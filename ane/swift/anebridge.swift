// Minimal C ABI over Core ML for Python ctypes. Zero-copy input (MLMultiArray wraps the caller's fp16 buffer),
// output written into the caller's buffer through outputBackings. ctypes releases the GIL during the call, so a
// Python worker thread running ANE predictions does not block the main thread's MLX work.
import CoreML
import Foundation

final class Box { let m: MLModel; init(_ m: MLModel) { self.m = m } }

@_cdecl("ane_load")
public func ane_load(_ path: UnsafePointer<CChar>, _ units: Int32) -> UnsafeMutableRawPointer? {
    let cfg = MLModelConfiguration()
    cfg.computeUnits = units == 0 ? .cpuAndNeuralEngine : (units == 1 ? .cpuAndGPU : .cpuOnly)
    guard let m = try? MLModel(contentsOf: URL(fileURLWithPath: String(cString: path)), configuration: cfg) else { return nil }
    return Unmanaged.passRetained(Box(m)).toOpaque()
}

@_cdecl("ane_free")
public func ane_free(_ h: UnsafeMutableRawPointer) { Unmanaged<Box>.fromOpaque(h).release() }

func arr(_ p: UnsafeMutableRawPointer, _ shape: UnsafePointer<Int64>, _ nd: Int32) throws -> MLMultiArray {
    let s = (0..<Int(nd)).map { Int(shape[$0]) }
    var strides = [Int](repeating: 1, count: s.count)
    if s.count > 1 { for i in stride(from: s.count - 2, through: 0, by: -1) { strides[i] = strides[i + 1] * s[i + 1] } }
    return try MLMultiArray(dataPointer: p, shape: s.map { NSNumber(value: $0) }, dataType: .float16,
                            strides: strides.map { NSNumber(value: $0) }, deallocator: nil)
}

// returns 0 ok, 1 error. If the output was not written in place (Core ML ignored the backing), copies it.
@_cdecl("ane_predict")
public func ane_predict(_ h: UnsafeMutableRawPointer, _ x: UnsafeMutableRawPointer, _ xs: UnsafePointer<Int64>, _ xnd: Int32,
                        _ y: UnsafeMutableRawPointer, _ ys: UnsafePointer<Int64>, _ ynd: Int32) -> Int32 {
    let m = Unmanaged<Box>.fromOpaque(h).takeUnretainedValue().m
    do {
        let xa = try arr(x, xs, xnd), ya = try arr(y, ys, ynd)
        let prov = try MLDictionaryFeatureProvider(dictionary: ["x": MLFeatureValue(multiArray: xa)])
        let opts = MLPredictionOptions()
        // outputBackings must match the output shape in the model description; flexible-shape models skip it (copy).
        if let c = m.modelDescription.outputDescriptionsByName["y"]?.multiArrayConstraint, c.shape == ya.shape {
            opts.outputBackings = ["y": ya]
        }
        let out = try m.prediction(from: prov, options: opts)
        if let o = out.featureValue(for: "y")?.multiArrayValue, o.dataPointer != y {
            _ = o.withUnsafeBytes { src in memcpy(y, src.baseAddress!, ya.count * 2) }
        }
        return 0
    } catch { fputs("ane_predict: \(error)\n", stderr); return 1 }
}

// Day 3: several named fp16 inputs and outputs (zero-copy inputs, outputs into caller buffers when shapes match).
// names: n_in + n_out C strings (inputs first); ptrs likewise; shapes: all dims concatenated; nds: rank of each.
@_cdecl("ane_predict_multi")
public func ane_predict_multi(_ h: UnsafeMutableRawPointer, _ nIn: Int32, _ nOut: Int32,
                              _ names: UnsafePointer<UnsafePointer<CChar>>, _ ptrs: UnsafePointer<UnsafeMutableRawPointer>,
                              _ shapes: UnsafePointer<Int64>, _ nds: UnsafePointer<Int32>) -> Int32 {
    let m = Unmanaged<Box>.fromOpaque(h).takeUnretainedValue().m
    do {
        var off = 0
        var arrays: [(String, MLMultiArray, UnsafeMutableRawPointer)] = []
        for i in 0..<Int(nIn + nOut) {
            let a = try arr(ptrs[i], shapes + off, nds[i]); off += Int(nds[i])
            arrays.append((String(cString: names[i]), a, ptrs[i]))
        }
        var feats: [String: MLFeatureValue] = [:]
        for (n, a, _) in arrays[0..<Int(nIn)] { feats[n] = MLFeatureValue(multiArray: a) }
        let prov = try MLDictionaryFeatureProvider(dictionary: feats)
        let opts = MLPredictionOptions()
        var backings: [String: Any] = [:]
        for (n, a, _) in arrays[Int(nIn)...] {
            if let c = m.modelDescription.outputDescriptionsByName[n]?.multiArrayConstraint, c.shape == a.shape { backings[n] = a }
        }
        opts.outputBackings = backings
        let out = try m.prediction(from: prov, options: opts)
        for (n, a, p) in arrays[Int(nIn)...] {
            if let o = out.featureValue(for: n)?.multiArrayValue, o.dataPointer != p {
                let st = o.strides.map { $0.intValue }, sh = a.shape.map { $0.intValue }
                if st == a.strides.map({ $0.intValue }) {
                    _ = o.withUnsafeBytes { src in memcpy(p, src.baseAddress!, a.count * 2) }
                } else {  // padded strides: copy row by row along the last axis
                    let rows = a.count / sh.last!, last = sh.last!
                    _ = o.withUnsafeBytes { src in
                        for r in 0..<rows {
                            var rem = r, so = 0
                            for d in stride(from: sh.count - 2, through: 0, by: -1) { so += (rem % sh[d]) * st[d]; rem /= sh[d] }
                            memcpy(p + r * last * 2, src.baseAddress! + so * 2, last * 2)
                        }
                    }
                }
            }
        }
        return 0
    } catch { fputs("ane_predict_multi: \(error)\n", stderr); return 1 }
}

// Day 3: busy-wait for `us` microseconds (called through ctypes, so the GIL is released): keeps a CPU core awake
// just before an ANE call (results/day3_log.md sec. 10: the post-idle slowdown is CPU power state).
@_cdecl("spin_us")
public func spin_us(_ us: Int64) {
    let end = DispatchTime.now().uptimeNanoseconds + UInt64(us) * 1000
    var x: UInt64 = 0
    while DispatchTime.now().uptimeNanoseconds < end { x &+= 1 }
    if x == 42 { fputs("", stderr) }
}
