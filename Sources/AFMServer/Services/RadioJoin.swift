/// Join two performances of the same bars. All offsets are in stereo frames.
public enum RadioJoin {
    /// Returns the entire result, including the tail to hold for the following join.
    /// The incoming section can lead or lag the outgoing one by a fraction of a beat.
    public static func merge(tail: [Float], next: [Float], bpm: Int, overlapBars: Int,
                             sampleRate: Int) -> [Float] {
        guard tail.count.isMultiple(of: 2), next.count.isMultiple(of: 2),
              bpm > 0, overlapBars > 0, sampleRate > 0 else { return [] }
        if tail.isEmpty { return next }
        if next.isEmpty { return tail }

        let beat = 60.0 * Double(sampleRate) / Double(bpm)
        let shared = (beat * 4 * Double(overlapBars)).rounded()
        let frames = Int(min(shared, Double(min(tail.count, next.count) / 2)))
        let base = tail.count / 2 - frames
        // Change players over two beats near the middle of the repeated phrase.
        // Keep the outgoing performance before it and only the incoming one after it.
        let width = Int(min((beat * 2).rounded(), Double(frames / 2)))
        guard width >= 2 else { return next }
        let start = (frames - width) / 2
        let hop = max(1, sampleRate / 200)
        let shift = offset(tail, next, base: base, frames: frames, hop: hop, beat: beat)
        let outgoing = (base + start) * 2
        let incoming = (start + shift) * 2

        // Equal power for independent takes, unity gain for identical audio.
        var dot = 0.0, aa = 0.0, bb = 0.0
        for i in 0..<(2 * width) {
            let a = Double(tail[outgoing + i])
            let b = Double(next[incoming + i])
            dot += a * b
            aa += a * a
            bb += b * b
        }
        let similarity = Float(max(0, min(1, dot / max(1e-16, (aa * bb).squareRoot()))))
        var result = [Float]()
        result.reserveCapacity(outgoing + next.count - incoming)
        result.append(contentsOf: tail.prefix(outgoing))
        for frame in 0..<width {
            let t = Float(frame) / Float(width - 1)
            let b = t * t * (3 - 2 * t)
            let a = 1 - b
            let gain = 1 / (a * a + b * b + 2 * similarity * a * b).squareRoot()
            for channel in 0..<2 {
                let i = 2 * frame + channel
                let mix = (tail[outgoing + i] * a + next[incoming + i] * b) * gain
                result.append(max(-1, min(1, mix)))
            }
        }
        result.append(contentsOf: next.dropFirst(incoming + 2 * width))
        return result
    }

    /// Correlate attacks, not waveforms. A different voicing of the same chord
    /// will have different phase but its attack should land on the same beat.
    private static func offset(_ tail: [Float], _ next: [Float], base: Int,
                               frames: Int, hop: Int, beat: Double) -> Int {
        let bins = frames / hop
        let margin = bins / 4
        let limit = Int(min(Double(margin), 0.45 * beat / Double(hop)))
        guard limit > 0 else { return 0 }

        func attacks(_ pcm: [Float], from first: Int) -> [Double] {
            var envelope = [Double](repeating: 0, count: bins)
            var previous = 0.0
            for bin in 0..<bins {
                let start = 2 * (first + bin * hop)
                var energy = 0.0
                for i in start..<(start + 2 * hop) {
                    let sample = Double(pcm[i])
                    energy += sample * sample
                }
                let level = (energy / Double(2 * hop)).squareRoot()
                // Allow some timing variation between the two performances.
                let rise = max(0, level - previous)
                if bin > 0 { envelope[bin - 1] += rise }
                envelope[bin] += 2 * rise
                if bin + 1 < bins { envelope[bin + 1] += rise }
                previous = level
            }
            return envelope
        }

        let a = attacks(tail, from: base)
        let b = attacks(next, from: 0)
        // Ignore intro/outro effects. Prefer the score timing for uncorrelated
        // performances, silence or a steady drone without useful transients.
        let middle = margin..<(bins - margin)
        let count = Double(middle.count)
        let sum = a[middle].reduce(0, +)
        let variance = a[middle].reduce(0.0) { $0 + $1 * $1 } - sum * sum / count
        guard variance > 1e-8 else { return 0 }
        var best = 0.25
        var shift = 0
        for lag in -limit...limit {
            var dot = 0.0, total = 0.0, squares = 0.0
            for i in middle {
                let y = b[i + lag]
                dot += a[i] * y
                total += y
                squares += y * y
            }
            let other = squares - total * total / count
            guard other > 1e-8 else { continue }
            let correlation = (dot - sum * total / count) / (variance * other).squareRoot()
            let score = correlation - 0.1 * Double(abs(lag)) / Double(limit)
            if score > best {
                best = score
                shift = lag * hop
            }
        }
        return shift
    }
}
