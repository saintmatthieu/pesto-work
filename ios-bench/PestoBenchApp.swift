// PESTO CPU benchmark for iOS — mirrors the Android pestobench (single-thread &
// 4-thread, back-to-back + paced, reports real-time factor) using ONNX Runtime.
//
// SwiftUI app: tap "Run", read the result on screen and in the Xcode console.
// IMPORTANT: run on a PHYSICAL iPhone, not the simulator (the simulator uses the
// Mac's CPU, which is meaningless here). iOS gives no core pinning (no taskset),
// so we report single-thread and 4-thread; the OS schedules the cores.
//
// Untested on-device (authored without a Mac); if an ORT API name differs in your
// onnxruntime-objc version, the fixes are tiny — see README.md.
import SwiftUI
import UIKit
import onnxruntime_objc

struct ModelCfg { let name: String; let sr: Int; let chunk: Int; let cache: Int }
let MODELS = [
    ModelCfg(name: "mir-1k_g7_44100_512",  sr: 44100, chunk: 512,  cache: 3840),  // 11.6 ms hop
    ModelCfg(name: "mir-1k_g7_44100_2205", sr: 44100, chunk: 2205, cache: 2994),  // 50 ms hop
]

private func makeValue(_ a: [Float], _ shape: [Int]) throws -> ORTValue {
    let d = NSMutableData(bytes: a, length: a.count * MemoryLayout<Float>.stride)
    return try ORTValue(tensorData: d, elementType: .float, shape: shape.map { NSNumber(value: $0) })
}
private func readFloats(_ v: ORTValue) throws -> [Float] {
    let d = try v.tensorData() as Data
    return d.withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }
}

func bench(_ m: ModelCfg, threads: Int32) -> String {
    guard let path = Bundle.main.path(forResource: m.name, ofType: "onnx") else {
        return "\(m.name): NOT bundled — add the .onnx to the app target"
    }
    do {
        let env = try ORTEnv(loggingLevel: ORTLoggingLevel.warning)
        let opts = try ORTSessionOptions()
        try opts.setIntraOpNumThreads(threads)
        let s = try ORTSession(env: env, modelPath: path, sessionOptions: opts)

        var cache = [Float](repeating: 0, count: m.cache)
        var audio = [Float](repeating: 0, count: m.chunk)
        for i in 0..<m.chunk { audio[i] = Float.random(in: -0.1...0.1) }
        let outNames: Set<String> = ["prediction", "confidence", "volume", "activations", "cache_out"]

        func run() throws {
            let av = try makeValue(audio, [1, m.chunk])
            let cv = try makeValue(cache, [1, m.cache])
            let outs = try s.run(withInputs: ["audio": av, "cache": cv],
                                 outputNames: outNames, runOptions: nil)
            cache = try readFloats(outs["cache_out"]!)
        }

        for _ in 0..<20 { try run() }                                  // warm up
        let frame = 1000.0 * Double(m.chunk) / Double(m.sr)

        var bt = [Double]()
        for _ in 0..<200 {
            let t = CFAbsoluteTimeGetCurrent(); try run()
            bt.append((CFAbsoluteTimeGetCurrent() - t) * 1000)
        }
        var pc = [Double]()
        for _ in 0..<Int(3000.0 / frame) {
            let t = CFAbsoluteTimeGetCurrent(); try run()
            let e = (CFAbsoluteTimeGetCurrent() - t) * 1000; pc.append(e)
            let rem = frame - e; if rem > 0 { Thread.sleep(forTimeInterval: rem / 1000) }
        }
        bt.sort(); pc.sort()
        let btm = bt[bt.count / 2], pcm = pc[pc.count / 2]
        return String(format: "%@ t=%d | frame=%.1fms | b2b %.2fms (RT %.2f) | PACED %.2fms (RT %.2f)",
                      m.name, threads, frame, btm, btm / frame, pcm, pcm / frame)
    } catch {
        return "\(m.name) t=\(threads): ERROR \(error)"
    }
}

@main
struct PestoBenchApp: App {
    var body: some Scene { WindowGroup { ContentView() } }
}

struct ContentView: View {
    @State private var out = "Tap Run.\nUse a PHYSICAL device (not the simulator)."
    @State private var running = false
    var body: some View {
        VStack(spacing: 16) {
            Text("PESTO CPU benchmark").font(.headline)
            Button(running ? "Running…" : "Run benchmark") {
                running = true; out = "Running…"
                DispatchQueue.global(qos: .userInitiated).async {
                    var lines = ["Device: \(UIDevice.current.model), iOS \(UIDevice.current.systemVersion)",
                                 "(RT factor < 1 = holds real-time)"]
                    for m in MODELS { for t in [Int32(1), Int32(4)] {
                        let r = bench(m, threads: t); print(r); lines.append(r)
                    } }
                    let text = lines.joined(separator: "\n")
                    DispatchQueue.main.async { out = text; running = false }
                }
            }.disabled(running)
            ScrollView { Text(out).font(.system(.footnote, design: .monospaced)).padding() }
        }.padding()
    }
}
