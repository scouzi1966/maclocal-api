import Foundation

/// The loopback service exports 48 kHz stereo PCM. Validate the complete format
/// before using any sample offsets from the RIFF container.
enum RadioPCM {
    static func decode(_ wav: Data, seconds: Double) throws -> [Float] {
        let invalid = ACEMusic.Failure.badAudio
        return try wav.withUnsafeBytes { (raw: UnsafeRawBufferPointer) -> [Float] in
            func u32(_ offset: Int) -> UInt32 {
                UInt32(littleEndian: raw.loadUnaligned(fromByteOffset: offset, as: UInt32.self))
            }
            func u16(_ offset: Int) -> Int {
                Int(UInt16(littleEndian: raw.loadUnaligned(fromByteOffset: offset, as: UInt16.self)))
            }
            guard raw.count >= 44, u32(0) == 0x46464952, u32(8) == 0x45564157,
                  Int(u32(4)) + 8 == raw.count else { throw invalid }
            var width = 0
            var offset = 12
            while offset + 8 <= raw.count {
                let id = u32(offset)
                let size = Int(u32(offset + 4))
                offset += 8
                guard size <= raw.count - offset else { throw invalid }
                if id == 0x20746d66 { // fmt
                    guard size >= 16, u16(offset) == 1, u16(offset + 2) == 2,
                          u32(offset + 4) == 48000, [16, 24].contains(u16(offset + 14)) else { throw invalid }
                    width = u16(offset + 14) / 8
                    guard u16(offset + 12) == 2 * width else { throw invalid }
                } else if id == 0x61746164 { // data
                    guard width > 0, size > 0, size.isMultiple(of: 2 * width),
                          abs(Double(size / (2 * width)) / 48000 - seconds) <= max(0.25, seconds / 8) else { throw invalid }
                    var pcm = [Float](repeating: 0, count: size / width)
                    for i in pcm.indices {
                        let p = offset + i * width
                        if width == 3 {
                            let high = Int32(Int8(bitPattern: raw[p + 2])) << 16
                            pcm[i] = Float(high | Int32(u16(p))) / 8388608
                        } else {
                            pcm[i] = Float(Int16(truncatingIfNeeded: u16(p))) / 32768
                        }
                    }
                    return pcm
                }
                offset += size + size % 2
            }
            throw invalid
        }
    }
}

/// Keeps only the bars needed for the next transition and one emergency turnaround.
public struct RadioStream: Sendable {
    public static let rate = 48000
    public static let overlap = 4
    private let bpm: Int
    private let count: Int
    private let expected: Int
    private var tail: [Float] = []
    public private(set) var vamp: [Float] = []

    public init(bpm: Int, bars: Int) {
        precondition((70...160).contains(bpm) && (16...48).contains(bars))
        self.bpm = bpm
        expected = Int((Double(Self.rate * 240 * bars) / Double(bpm)).rounded()) * 2
        count = Int((Double(Self.rate * 240 * Self.overlap) / Double(bpm)).rounded()) * 2
    }

    public mutating func append(_ section: [Float], last: Bool) throws -> [Float] {
        // ACE treats duration as a target. Hold from the actual score boundary,
        // even if the final note releases early. Require two shared bars.
        guard section.count >= expected - count / 2, section.count.isMultiple(of: 2) else {
            throw ACEMusic.Failure.badAudio
        }
        let take = section.count > expected ? Array(section.prefix(expected)) : section
        let carry = count - (expected - take.count)
        var joined = RadioJoin.merge(tail: tail, next: take, bpm: bpm,
                                     overlapBars: Self.overlap, sampleRate: Self.rate)
        if tail.isEmpty { Self.fade(&joined, frames: 2400, opening: true) }
        if last {
            Self.fade(&joined, frames: Self.rate, opening: false)
            tail = []
            vamp = []
        } else {
            tail = Array(joined.suffix(carry))
            joined.removeLast(carry)
            // A short loop, only when a late render would otherwise cause silence.
            // Blend into the natural continuation at the start of each extra pass.
            vamp = Array(joined.suffix(count))
            let transition = 2400
            for i in 0..<transition {
                let t = Float(i) / Float(transition - 1)
                for ch in 0..<2 {
                    let j = 2 * i + ch
                    vamp[j] = (1 - t) * tail[j] + t * vamp[j]
                }
            }
        }
        return joined
    }

    private static func fade(_ samples: inout [Float], frames: Int, opening: Bool) {
        for i in 0..<frames {
            let p = opening ? i * 2 : samples.count - 2 - i * 2
            let gain = Float(i) / Float(frames - 1)
            samples[p] *= gain
            samples[p + 1] *= gain
        }
    }
}
