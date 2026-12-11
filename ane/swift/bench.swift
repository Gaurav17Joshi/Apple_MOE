// Times Core ML prediction from native code on the same compiled models as ane/call_overhead.py.
// Modes: plain (new input provider each call), reuse (same MLMultiArray input), backed (reuse + outputBackings,
// output written into a preallocated buffer, no allocation per call).
// Usage: bench DIR -> prints JSON lines.
import CoreML
import Foundation

func median(_ xs: [Double]) -> Double { let s = xs.sorted(); return s[s.count / 2] }

let dir = URL(fileURLWithPath: CommandLine.arguments[1])
let files = try FileManager.default.contentsOfDirectory(atPath: dir.path).filter { $0.hasSuffix(".mlmodelc") }.sorted()
let cfg = MLModelConfiguration(); cfg.computeUnits = .cpuAndNeuralEngine
for f in files {
    let m = try MLModel(contentsOf: dir.appendingPathComponent(f), configuration: cfg)
    let inDesc = m.modelDescription.inputDescriptionsByName["x"]!.multiArrayConstraint!
    let outDesc = m.modelDescription.outputDescriptionsByName["y"]!.multiArrayConstraint!
    let x = try MLMultiArray(shape: inDesc.shape, dataType: .float16)
    let ptr = x.dataPointer.bindMemory(to: UInt16.self, capacity: x.count)
    for i in 0..<x.count { ptr[i] = UInt16(0x3C00) } // 1.0
    let prov = try MLDictionaryFeatureProvider(dictionary: ["x": MLFeatureValue(multiArray: x)])
    let y = try MLMultiArray(shape: outDesc.shape, dataType: .float16)
    let opts = MLPredictionOptions(); opts.outputBackings = ["y": y]
    var res: [String: Double] = [:]
    for (name, fn) in [
        ("plain", { _ = try m.prediction(from: try MLDictionaryFeatureProvider(dictionary: ["x": MLFeatureValue(multiArray: x)])) }),
        ("reuse", { _ = try m.prediction(from: prov) }),
        ("backed", { _ = try m.prediction(from: prov, options: opts) }),
    ] as [(String, () throws -> Void)] {
        for _ in 0..<30 { try fn() }
        var ts: [Double] = []
        for _ in 0..<300 { let t = DispatchTime.now().uptimeNanoseconds; try fn(); ts.append(Double(DispatchTime.now().uptimeNanoseconds - t) / 1e6) }
        res[name] = median(ts)
    }
    print("{\"model\": \"\(f)\", \"plain_ms\": \(res["plain"]!), \"reuse_ms\": \(res["reuse"]!), \"backed_ms\": \(res["backed"]!)}")
}
