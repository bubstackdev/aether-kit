public import AetherCore
public import Foundation

/// A `tdt-transcriber@1` bundle's vocabulary (MANIFEST.md §5.11): SentencePiece pieces by token id, the special ids,
/// and the word-boundary mark. Turns tokens into text as the exporter's reference does
/// (`Forge/parakeet/parakeet_graphs.detokenize`): special tokens are dropped, the boundary mark is a space, `<0xHH>`
/// pieces are bytes, and the text is UTF-8 with surrounding whitespace trimmed.
public struct TDTVocabulary: Sendable, Hashable {
    struct File: Decodable {
        var pieces: [String]
        var special: [Int]
        var wordBoundary: String
    }

    /// Pieces by token id.
    public let pieces: [String]
    public let special: Set<Int>
    public let wordBoundary: String
    /// Each token's UTF-8 bytes; nil for a special token.
    private let bytes: [[UInt8]?]
    /// Whether a token's piece starts a word.
    private let startsWord: [Bool]

    public init(pieces: [String], special: Set<Int>, wordBoundary: String = "\u{2581}") throws(AetherError) {
        guard !pieces.isEmpty, !wordBoundary.isEmpty else {
            throw .manifestInvalid(field: "tdt.vocabulary", reason: "needs pieces and a word-boundary mark")
        }
        self.pieces = pieces
        self.special = special
        self.wordBoundary = wordBoundary
        bytes = pieces.enumerated().map { id, piece in
            if special.contains(id) { return nil }
            if let byte = Self.byteFallback(piece) { return [byte] }
            return Array(piece.replacingOccurrences(of: wordBoundary, with: " ").utf8)
        }
        startsWord = pieces.map { $0.hasPrefix(wordBoundary) }
    }

    /// Reads the vocabulary JSON file.
    public init(contentsOf url: URL) throws(AetherError) {
        let file: File
        do {
            file = try JSONDecoder().decode(File.self, from: Data(contentsOf: url))
        } catch {
            throw .manifestInvalid(field: "tdt.vocabulary", reason: "'\(url.lastPathComponent)' is not a vocabulary: \(error)")
        }
        try self.init(pieces: file.pieces, special: Set(file.special), wordBoundary: file.wordBoundary)
    }

    /// The text of `tokens`.
    public func text(_ tokens: some Sequence<Int>) -> String {
        var out: [UInt8] = []
        for token in tokens { out += tokenBytes(token) }
        return Self.decode(out)
    }

    /// Whether `token` starts a new word (its piece begins with the boundary mark).
    func startsWord(_ token: Int) -> Bool { token >= 0 && token < startsWord.count && startsWord[token] }

    /// Whether `token` is a special token or outside the vocabulary (it has no text).
    func isSilent(_ token: Int) -> Bool { token < 0 || token >= bytes.count || bytes[token] == nil }

    func tokenBytes(_ token: Int) -> [UInt8] {
        guard token >= 0, token < bytes.count, let value = bytes[token] else { return [] }
        return value
    }

    /// UTF-8 with replacement characters for invalid sequences, surrounding whitespace trimmed.
    static func decode(_ bytes: [UInt8]) -> String {
        String(decoding: bytes, as: UTF8.self).trimmingCharacters(in: .whitespacesAndNewlines)
    }

    /// `<0xHH>` → the byte.
    static func byteFallback(_ piece: String) -> UInt8? {
        let s = Array(piece.utf8)
        guard s.count == 6, piece.hasPrefix("<0x"), s[5] == UInt8(ascii: ">") else { return nil }
        return UInt8(String(decoding: s[3..<5], as: UTF8.self), radix: 16)
    }
}
