public import AetherCore
import Accelerate
import Foundation

/// The host half of `tdt-transcriber@1` (MANIFEST.md §5.11): the prediction network (an embedding, stacked LSTM
/// layers, a projection) and the joint network over float32 tables, and the greedy token-and-duration decode.
///
/// The decode is Transformers' `ParakeetTDTGenerationMixin` (the reference `Forge/parakeet/parakeet_graphs.Transducer`):
/// the prediction network starts by reading the blank from a zero state; each step takes the joint's best token and
/// best duration at the current encoder frame. A blank advances by its duration (at least 1); a token is emitted, fed
/// to the prediction network, and advances by its duration (0 stays on the frame). As NeMo does, `maxSymbolsPerStep`
/// tokens in a row on one frame force an advance by 1.
struct TDTTransducer: Sendable {
    /// One decode's result: per emitted token, its id, the encoder frame it was emitted at and the frames its step
    /// advanced.
    struct Decoded: Sendable, Hashable {
        var tokens: [Int] = []
        var frames: [Int] = []
        var durations: [Int] = []
    }

    /// The prediction network's recurrent state, per layer `hidden` values.
    struct State {
        var h: [[Float]]
        var c: [[Float]]
    }

    let vocabSize: Int
    let blankId: Int
    let durations: [Int]
    let maxSymbolsPerStep: Int
    let hidden: Int
    let layers: Int
    private let embedding: [Float]
    private let lstmWeights: [[Float]]
    private let lstmBiases: [[Float]]
    private let projectorWeight: [Float]
    private let projectorBias: [Float]
    private let jointWeight: [Float]
    private let jointBias: [Float]

    /// `read` returns a table's float32 values (the manifest checked the shapes; the counts are checked again here).
    init(_ tdt: Manifest.TDT, read: (String) throws(AetherError) -> [Float]) throws(AetherError) {
        vocabSize = tdt.vocabSize
        blankId = tdt.blankId
        durations = tdt.durations
        maxSymbolsPerStep = tdt.maxSymbolsPerStep
        hidden = tdt.decoder.hidden
        layers = tdt.decoder.layers
        let h = hidden, logits = vocabSize + durations.count
        func table(_ name: String, _ count: Int) throws(AetherError) -> [Float] {
            let values = try read(name)
            guard values.count == count, values.allSatisfy(\.isFinite) else {
                throw .tensor(name: name, reason: .unsupported("expected \(count) finite float32 values, found \(values.count)"))
            }
            return values
        }
        embedding = try table(tdt.tables.embedding, vocabSize * h)
        var weights: [[Float]] = [], biases: [[Float]] = []
        for name in tdt.tables.lstmWeights { weights.append(try table(name, 8 * h * h)) }
        for name in tdt.tables.lstmBiases { biases.append(try table(name, 4 * h)) }
        lstmWeights = weights
        lstmBiases = biases
        projectorWeight = try table(tdt.tables.projectorWeight, h * h)
        projectorBias = try table(tdt.tables.projectorBias, h)
        jointWeight = try table(tdt.tables.jointWeight, logits * h)
        jointBias = try table(tdt.tables.jointBias, logits)
    }

    /// Greedy decode of `frames` encoder frames (`encoded`: frame-major, `hidden` values each). Checks cancellation
    /// every 64 frames.
    func greedy(_ encoded: [Float], frames valid: Int) throws -> Decoded {
        precondition(encoded.count >= valid * hidden, "encoded holds fewer than \(valid) frames")
        var state = State(h: Array(repeating: Array(repeating: 0, count: hidden), count: layers),
                          c: Array(repeating: Array(repeating: 0, count: hidden), count: layers))
        var decoded = predict(blankId, &state)
        var result = Decoded()
        var frame = 0, run = 0, steps = 0
        var logits = [Float](repeating: 0, count: vocabSize + durations.count)
        var summed = [Float](repeating: 0, count: hidden)
        while frame < valid {
            steps += 1
            if steps % 64 == 0 { try Task.checkCancellation() }
            joint(encoded, frame: frame, decoded, summed: &summed, into: &logits)
            let token = Self.argmax(logits, 0..<vocabSize)
            var duration = durations[Self.argmax(logits, vocabSize..<logits.count) - vocabSize]
            if token == blankId {
                duration = max(duration, 1)
                run = 0
            } else {
                result.tokens.append(token)
                result.frames.append(frame)
                decoded = predict(token, &state)
                run = duration == 0 ? run + 1 : 0
                if run >= maxSymbolsPerStep {
                    duration = 1
                    run = 0
                }
                result.durations.append(duration)
            }
            frame += duration
        }
        return result
    }

    // MARK: - The networks

    /// Feeds `token` through the LSTM layers (updating `state`) and returns the projected output.
    func predict(_ token: Int, _ state: inout State) -> [Float] {
        let h = hidden
        var input = [Float](repeating: 0, count: 2 * h)
        var gates = [Float](repeating: 0, count: 4 * h)
        var x = Array(embedding[(token * h)..<((token + 1) * h)])
        for layer in 0..<layers {
            input.replaceSubrange(0..<h, with: x)
            input.replaceSubrange(h..<(2 * h), with: state.h[layer])
            Self.matvec(lstmWeights[layer], rows: 4 * h, columns: 2 * h, input, into: &gates)
            vDSP.add(gates, lstmBiases[layer], result: &gates)
            for j in 0..<h {
                let i = Self.sigmoid(gates[j]), f = Self.sigmoid(gates[h + j])
                let g = tanhf(gates[2 * h + j]), o = Self.sigmoid(gates[3 * h + j])
                let c = f * state.c[layer][j] + i * g
                state.c[layer][j] = c
                state.h[layer][j] = o * tanhf(c)
            }
            x = state.h[layer]
        }
        var out = [Float](repeating: 0, count: h)
        Self.matvec(projectorWeight, rows: h, columns: h, x, into: &out)
        vDSP.add(out, projectorBias, result: &out)
        return out
    }

    /// The joint network's logits at encoder frame `frame`: `vocabSize` token logits, then one per duration.
    func joint(_ encoded: [Float], frame: Int, _ decoded: [Float], summed: inout [Float], into logits: inout [Float]) {
        let h = hidden
        encoded.withUnsafeBufferPointer { e in
            decoded.withUnsafeBufferPointer { d in
                summed.withUnsafeMutableBufferPointer { s in
                    vDSP_vadd(e.baseAddress! + frame * h, 1, d.baseAddress!, 1, s.baseAddress!, 1, vDSP_Length(h))
                    var zero: Float = 0
                    vDSP_vthres(s.baseAddress!, 1, &zero, s.baseAddress!, 1, vDSP_Length(h))   // relu
                }
            }
        }
        Self.matvec(jointWeight, rows: logits.count, columns: h, summed, into: &logits)
        vDSP.add(logits, jointBias, result: &logits)
    }

    /// `out = matrix · vector`, `matrix` row-major `[rows, columns]`.
    static func matvec(_ matrix: [Float], rows: Int, columns: Int, _ vector: [Float], into out: inout [Float]) {
        matrix.withUnsafeBufferPointer { m in
            vector.withUnsafeBufferPointer { v in
                out.withUnsafeMutableBufferPointer { o in
                    vDSP_mmul(m.baseAddress!, 1, v.baseAddress!, 1, o.baseAddress!, 1,
                              vDSP_Length(rows), 1, vDSP_Length(columns))
                }
            }
        }
    }

    /// The first index of the largest value in `range` (numpy's `argmax` tie rule).
    static func argmax(_ values: [Float], _ range: Range<Int>) -> Int {
        var best = range.lowerBound
        for i in range where values[i] > values[best] { best = i }
        return best
    }

    static func sigmoid(_ x: Float) -> Float { 1 / (1 + expf(-x)) }
}
