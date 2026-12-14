import Foundation

/// Sample-rate conversion for the speech-recognition drivers' input (MANIFEST.md §2.5, `preprocess.audio`).
///
/// The one filter is SciPy's `scipy.signal.resample_poly(x, up, down)` with its default window (`("kaiser", 5.0)`),
/// reproduced in Double: the rates reduced by their GCD to `up / down`, a `firwin` low-pass of `2·half + 1` taps
/// (`half = 10·max(up, down)`, cutoff `1 / max(up, down)` of Nyquist, Kaiser β = 5, scaled to unit DC gain and then
/// by `up`), applied polyphase with zeros past both ends and aligned so output sample `m` sits at input time
/// `m · down / up`. The output has `ceil(count · up / down)` samples. It is a parity filter, not a fast one:
/// `Forge/audio/fixtures_preprocess.py` records SciPy's output and the hermetic suite checks it.
///
/// Reference preprocessing for the models varies (ffmpeg's resampler in Transformers' pipelines, soxr in librosa and
/// NeMo); none is exact, so the kit picks one filter it can check and keeps it.
public enum AudioResampler {
    /// The rates the resampler takes: as ``GeneratedAudio``'s.
    public static let sampleRates: ClosedRange<Int> = 1...768_000

    /// `samples` at `sourceRate` converted to `targetRate` (a copy when the rates are equal).
    public static func resample(_ samples: [Float], from sourceRate: Int, to targetRate: Int) throws(AetherError) -> [Float] {
        guard sampleRates.contains(sourceRate), sampleRates.contains(targetRate) else {
            throw .invalidInput("audio sample rates must be in \(sampleRates), not \(sourceRate) -> \(targetRate)")
        }
        if sourceRate == targetRate || samples.isEmpty { return samples }
        return Polyphase(up: targetRate, down: sourceRate).apply(samples)
    }

    /// The `resample_poly` filter for one rate pair, split into its `up` phases.
    struct Polyphase {
        let up: Int, down: Int
        /// Taps either side of the centre.
        let half: Int
        /// `phases[r][i]` is the filter's tap `r + i·up` (counted from its first), scaled by `up`.
        let phases: [[Double]]

        init(up rawUp: Int, down rawDown: Int) {
            let divisor = Self.gcd(rawUp, rawDown)
            up = rawUp / divisor
            down = rawDown / divisor
            let rate = max(up, down)
            half = 10 * rate
            let taps = Self.lowPass(half: half, cutoff: 1 / Double(rate))
            let (step, last, scale) = (up, 2 * half, Double(up))
            var phases = [[Double]](repeating: [], count: step)
            for r in 0..<step {
                phases[r] = stride(from: r, through: last, by: step).map { taps[$0] * scale }
            }
            self.phases = phases
        }

        /// `upfirdn` of the padded filter, trimmed as `resample_poly` trims it: output `m` sums input `k` with the
        /// centred tap at `m·down − k·up`.
        func apply(_ x: [Float]) -> [Float] {
            let count = x.count
            let outputs = (count * up + down - 1) / down
            let input = x.map(Double.init)
            var output = [Float](repeating: 0, count: outputs)
            input.withUnsafeBufferPointer { xs in
                for m in 0..<outputs {
                    // Taps `r + i·up` meet inputs `last − i`, where `last = floor((m·down + half) / up)`.
                    let position = m * down + half
                    let last = position / up
                    let r = position - last * up
                    let coefficients = phases[r]
                    let first = last - (coefficients.count - 1)
                    // Inputs outside 0..<count are zero.
                    let lo = max(first, 0), hi = min(last, count - 1)
                    guard lo <= hi else { continue }
                    var sum = 0.0
                    coefficients.withUnsafeBufferPointer { c in
                        // Input k pairs with tap index `last − k`.
                        for k in lo...hi { sum += xs[k] * c[last - k] }
                    }
                    output[m] = Float(sum)
                }
            }
            return output
        }

        /// SciPy's `firwin(2·half + 1, cutoff, window=("kaiser", 5.0))`: `cutoff · sinc(cutoff · n)` under a
        /// symmetric Kaiser window, scaled so the taps sum to one.
        static func lowPass(half: Int, cutoff: Double, beta: Double = 5) -> [Double] {
            let denominator = besselI0(beta)
            var taps = (-half...half).map { n -> Double in
                let t = Double(n)
                let x = cutoff * t
                let sinc = x == 0 ? 1 : sin(Double.pi * x) / (Double.pi * x)
                let ratio = t / Double(half)
                let window = besselI0(beta * (1 - ratio * ratio).squareRoot()) / denominator
                return cutoff * sinc * window
            }
            let sum = taps.reduce(0, +)
            for i in taps.indices { taps[i] /= sum }
            return taps
        }

        /// The modified Bessel function of the first kind, order 0 (its power series; β ≤ 5 converges in ~20 terms).
        static func besselI0(_ x: Double) -> Double {
            var sum = 1.0, term = 1.0, k = 1.0
            let quarter = x * x / 4
            while true {
                term *= quarter / (k * k)
                sum += term
                if term < sum * 1e-17 { return sum }
                k += 1
            }
        }

        static func gcd(_ a: Int, _ b: Int) -> Int {
            var (a, b) = (a, b)
            while b != 0 { (a, b) = (b, a % b) }
            return a
        }
    }
}
