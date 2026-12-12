/// A rolling ABC lead sheet. The quartet, voicings and swing feel are rendered by ACE.
/// Keep the phrase clock independent of the render size so a boundary never resets the tune.
public struct RadioScore: Sendable {
    private let bpm: Int
    private let bars: Int
    private let overlap: Int
    private var carry: [String] = []
    private var position = 0
    private var state: UInt64
    private let theme: [Int]
    private var motif: [Int]
    private var lastNote = 6

    /// The caller validates tempo and section lengths before starting the stream.
    public init(seed: UInt32, bpm: Int, bars: Int, overlap: Int) {
        precondition(bpm > 0 && bars > 0 && (0..<bars).contains(overlap))
        self.bpm = bpm
        self.bars = bars
        self.overlap = overlap
        state = UInt64(seed)
        theme = Self.contours[Int(seed) % Self.contours.count]
        motif = theme
    }

    public mutating func next() -> String {
        var measures = carry
        while measures.count < bars {
            measures.append(nextMeasure())
        }
        carry = Array(measures.suffix(overlap))
        let lines = stride(from: 0, to: bars, by: 4).map { start in
            measures[start..<min(start + 4, bars)].joined()
        }
        return "X:1\nM:4/4\nL:1/8\nQ:1/4=\(bpm)\nK:C\n" + lines.joined(separator: "\n")
    }

    // Guide tones (thirds, sevenths and the minor subdominant's sixth) in C-major scale steps.
    private enum Chord: String {
        case c = "Cmaj7", am = "Am7", dm = "Dm7", g = "G7", em = "Em7"
        case a = "A7", d = "D7", f = "Fmaj7", fm = "Fm6"

        var guides: (Int, Int) {
            switch self {
            case .c: (2, 6)
            case .am, .a: (4, 7)
            case .dm, .d: (3, 7)
            case .g: (3, 6)
            case .em: (4, 8)
            case .f: (5, 9)
            case .fm: (5, 8)
            }
        }

        private static let pitches = Array("CDEFGABcdefga")

        func note(_ index: Int) -> String {
            let accidental: String
            switch (self, index % 7) {
            case (.a, 0), (.d, 3): accidental = "^"
            case (.fm, 5): accidental = "_"
            default: accidental = ""
            }
            return accidental + String(Self.pitches[index])
        }
    }

    // AABA. Each section turns back into the next rather than landing on a final tonic.
    private static let changes: [Chord] = [
        .c, .am, .dm, .g, .em, .a, .dm, .g,
        .c, .a, .dm, .g, .c, .am, .dm, .g,
        .f, .fm, .em, .a, .dm, .d, .g, .g,
        .c, .am, .dm, .g, .c, .a, .dm, .g
    ]

    // Melodic shapes relative to a guide tone. A phrase answers its opening in inversion.
    private static let contours = [
        [0, 2, 1, 0, -1, 0, 1, 2], [0, -1, 0, 2, 3, 2, 1, 0],
        [0, 1, 3, 2, 1, 0, -2, -1], [0, -2, -1, 0, 2, 1, 0, -1],
        [0, 3, 2, 1, 0, 1, -1, 0], [0, 0, -1, -2, 0, 1, 2, 1]
    ]

    // Signed eighths. Negative lengths leave space for the rhythm section.
    private static let phrases = [
        [-1, 1, 2, 1, 1, 2], [2, 1, 1, -1, 2, 1], [-2, 1, 2, 1, 2],
        [3, 1, 1, 1, 2], [1, 1, 1, 1, 1, 1, 2], [1, 2, 1, 2, -1, 1]
    ]
    private static let breaths = [[1, 1, 3, -3], [3, -3, 1, 1], [-1, 1, 4, -2], [2, 2, -4]]

    private mutating func nextMeasure() -> String {
        let chord = Self.changes[position]
        let barInPhrase = position % 4
        if barInPhrase == 0 {
            let recallTheme = position % 8 == 0 && position != 16
            motif = recallTheme ? theme : Self.contours[pick(Self.contours.count)]
        }
        let choices = barInPhrase == 3 ? Self.breaths : Self.phrases
        let rhythm = choices[pick(choices.count)]
        let (low, high) = chord.guides
        var preferHigh = abs(lastNote - high) <= abs(lastNote - low)
        if pick(5) == 0 { preferHigh.toggle() } // occasional leap instead of stepwise voice leading
        let anchor = preferHigh ? high : low
        var measure = "\"\(chord.rawValue)\""
        var index = 0
        for length in rhythm {
            if length < 0 {
                measure += "z"
            } else {
                let offset = barInPhrase == 2 ? -motif[index] : motif[index]
                lastNote = min(12, max(0, anchor + offset))
                measure += chord.note(lastNote)
                index += 1
            }
            if abs(length) > 1 { measure += String(abs(length)) }
        }
        position = (position + 1) % Self.changes.count
        return measure + "|"
    }

    // SplitMix64 keeps seeded performances reproducible even after the first chorus.
    private mutating func pick(_ count: Int) -> Int {
        state &+= 0x9e3779b97f4a7c15
        var z = state
        z = (z ^ (z >> 30)) &* 0xbf58476d1ce4e5b9
        z = (z ^ (z >> 27)) &* 0x94d049bb133111eb
        return Int((z ^ (z >> 31)) % UInt64(count))
    }
}
