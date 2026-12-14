/// A small model that drafts tokens for a larger one (speculative decoding, issue #225): the draft proposes a few
/// tokens, the target checks them all in one feed, and every token the target agrees with costs one draft step instead
/// of one target step. Greedy output is the target's own (speculation changes how fast tokens come, never which ones);
/// sampled output keeps the target's distribution.
///
/// A `DraftModel` owns its engine and a mirror of the tokens that engine holds, so consecutive requests (and
/// consecutive rounds of one request) reuse the draft's state: by rewinding to the longest common prefix, or on a
/// hybrid draft (recurrent state, ``RecurrentCheckpointing``) by rolling back to the checkpoint taken where its last
/// proposals began. The draft must share the target's tokenizer (Qwen3 0.6B drafting for Qwen3 4B, Qwen3.5 0.8B for
/// Qwen3.6 27B): its token ids are read as the target's. One draft can serve several generators; its calls are
/// serialized by the actor, and a context switch costs a rewind and a prefill.
public actor DraftModel {
    public nonisolated let engine: any LanguageEngine
    /// The target drafts for itself with its MTP head (``init(multiTokenPredictionOf:)``): `engine` is the target, and
    /// the draft comes from its last verification feed rather than from steps of a model of its own.
    public nonisolated let isTargetHead: Bool
    /// The tokens the draft engine holds (its position, when `valid`).
    var mirror: [Int32] = []
    private var valid = true
    /// A hybrid draft's recurrent states where its last proposals began (or its last prefill ended), and the tokens
    /// held there.
    private var checkpoint: (state: EngineSnapshot, tokens: Int)?

    /// Forgets the state after a failure: the next call starts the draft over.
    func invalidate() {
        valid = false
        mirror = []
        checkpoint = nil
    }

    public init(engine: any LanguageEngine) throws(AetherError) {
        guard !engine.hasRecurrentState || engine is any RecurrentCheckpointing else {
            throw .unsupportedOperation("a draft model with recurrent state and no checkpoints (speculation rolls the draft back every round)")
        }
        self.engine = engine
        isTargetHead = false
    }

    /// The target's own multi-token prediction head as the draft (Qwen3.5/3.6 checkpoints carry one; Forge exports
    /// it with `--mtp`): each verification feed also returns the head's guess for the token after the target's next
    /// one, so a round checks one drafted token at no draft cost. Only `target`'s own replies can use it, and only
    /// with every logits row (`--logits-rows all`).
    public init(multiTokenPredictionOf target: DecoderEngine) throws(AetherError) {
        guard target.hasDraftHead else {
            throw .unsupportedOperation("the target's graph has no MTP head (outputs.draft); export it with --mtp")
        }
        engine = target
        isTargetHead = true
    }

    /// The tokens the draft engine holds (tests and diagnostics).
    public var mirroredTokens: [Int32] { mirror }

    /// Feeds the draft `context` (reusing the longest common prefix it holds), so the first ``propose(after:count:)``
    /// after it feeds nothing but its newest token. The Generator calls it beside the target's prefill, so a long
    /// prompt's draft prefill doesn't land in the first round.
    public func prefill(_ context: [Int32]) async throws(AetherError) {
        guard !isTargetHead, context.count < engine.maxCapacity else { return }
        try await sync(to: context, fed: context.count)
        try await mark()
    }

    /// Takes a hybrid draft's checkpoint at its position.
    func mark() async throws(AetherError) {
        guard engine.hasRecurrentState, let engine = engine as? any RecurrentCheckpointing else { return }
        do throws(AetherError) {
            checkpoint = (try await engine.checkpoint(), mirror.count)
        } catch {
            invalidate()
            throw error
        }
    }

    /// Brings the engine to `context.prefix(fed)`: back to the longest common prefix with the mirror (a rewind, or on
    /// a hybrid the checkpoint at or before it, else a reset), then feeds the rest.
    func sync(to context: [Int32], fed: Int) async throws(AetherError) {
        do throws(AetherError) {
            let position = await engine.position
            let ahead = await engine.stateRanAhead
            var keep = valid && !ahead && position == mirror.count ? Self.commonPrefix(mirror, context, limit: fed) : 0
            if keep > position { keep = position }
            if engine.hasRecurrentState {
                if keep < mirror.count || !valid || ahead {
                    if let checkpoint, checkpoint.tokens <= keep, let hybrid = engine as? any RecurrentCheckpointing {
                        try await hybrid.rollback(to: checkpoint.state)
                        keep = checkpoint.tokens
                    } else {
                        try await engine.reset()
                        keep = 0
                        checkpoint = nil
                    }
                }
            } else {
                try await engine.rewind(to: keep)
            }
            mirror = Array(context.prefix(keep))
            valid = true
            if keep < fed {
                _ = try await engine.prefill(Array(context[keep..<fed]), logits: .none)
                mirror = Array(context.prefix(fed))
            }
        } catch {
            invalidate()
            throw error
        }
    }

    /// Brings the draft to `context` and drafts up to `count` greedy tokens after it. The last token of `context` is
    /// the newest chosen one, not yet fed to either model. Returns fewer tokens at the draft's capacity, and none
    /// when `count` is 0.
    public func propose(after context: [Int32], count: Int) async throws(AetherError) -> [Int32] {
        guard !isTargetHead, count > 0, let first = context.last else { return [] }
        let fed = context.count - 1
        let room = engine.maxCapacity - fed
        let count = min(count, room - 1)
        guard count > 0 else { return [] }
        try await sync(to: context, fed: fed)
        try await mark()
        do throws(AetherError) {
            var drafted: [Int32] = []
            drafted.reserveCapacity(count)
            if engine.hasRecurrentState {
                // Host steps: a pipelined decode could run the recurrent state past the last token it returns.
                var last = first
                while drafted.count < count {
                    let row = try await engine.step(last)
                    mirror.append(last)
                    last = try Logits.argmax(row.last)
                    drafted.append(last)
                }
            } else {
                try await engine.beginGreedy(first: first, limit: count)
                do throws(AetherError) {
                    while drafted.count < count, let next = try await engine.nextGreedy() { drafted.append(next) }
                } catch {
                    _ = try? await engine.endGreedy()
                    throw error
                }
                try await engine.endGreedy()
                // Fed: `first` and every drafted token but the last.
                mirror = context + drafted.dropLast()
            }
            valid = await engine.position == mirror.count
            return drafted
        } catch {
            invalidate()
            throw error
        }
    }

    static func commonPrefix(_ a: [Int32], _ b: [Int32], limit: Int) -> Int {
        var n = 0
        while n < a.count, n < b.count, n < limit, a[n] == b[n] { n += 1 }
        return n
    }
}

/// The target side of a round, shared by the greedy and sampled decoders: a hybrid target (recurrent state) is
/// checkpointed before each verification feed and, when a proposal is rejected, rolled back and fed the kept tokens
/// again; an attention-only one is rewound.
enum SpeculationTarget {
    static func supports(_ target: any LanguageEngine) -> Bool {
        !target.hasRecurrentState || target is any RecurrentCheckpointing
    }

    /// Why a verification feed can't beat stepping on `target`, or nil: a graph that feeds one token per call (the
    /// hybrid zoo bundles' decode-only step) runs k + 1 tokens as k + 1 calls, as slow as decoding them.
    static func oneTokenPerCall(_ target: any LanguageEngine) -> String? {
        guard let engine = target as? DecoderEngine else { return nil }
        let calls = PrefillPlan(tokens: 4, shape: engine.description.schedule).calls.count
        return calls >= 4 ? "the target's graph feeds one token per call" : nil
    }

    static func checkpoint(_ target: any LanguageEngine) async throws(AetherError) -> EngineSnapshot? {
        guard target.hasRecurrentState else { return nil }
        guard let hybrid = target as? any RecurrentCheckpointing else {
            throw .unsupportedOperation("speculative decoding on a target with recurrent state and no checkpoints")
        }
        return try await hybrid.checkpoint()
    }

    /// After a verification feed of `fedCount` tokens from `base` that kept the first `kept`: an attention-only
    /// target rewinds past the rest. A hybrid that rejected some rolls back to the checkpoint and, while `kept` holds
    /// at most `deferUpTo` tokens, leaves them unfed: the next verification feed carries them for almost nothing (a
    /// feed of a few tokens costs about one step), where feeding them now would cost a whole extra call.
    static func settle(_ target: any LanguageEngine, fedCount: Int, kept: [Int32], after base: Int,
                       checkpoint: EngineSnapshot?, deferUpTo: Int) async throws(AetherError)
    {
        guard kept.count < fedCount else { return }
        if let checkpoint, let hybrid = target as? any RecurrentCheckpointing {
            try await hybrid.rollback(to: checkpoint)
            if kept.count > deferUpTo { _ = try await target.prefill(kept, logits: .none) }
        } else {
            try await target.rewind(to: base + kept.count)
        }
    }

    /// The MTP head's draft at the last row of the target's last feed of `rows` tokens, if it has one.
    static func headDraft(_ target: any LanguageEngine, rows: Int) async -> Int32? {
        guard let engine = target as? DecoderEngine else { return nil }
        let drafts = await engine.lastDraftTokens
        guard drafts.count == rows, let last = drafts.last, last >= 0, Int(last) < target.vocab else { return nil }
        return last
    }

    /// Feeds the chosen tokens the target doesn't hold yet, up to `end` (a hybrid's deferred tokens).
    static func catchUp(_ target: any LanguageEngine, _ chosen: [Int32], to end: Int) async throws(AetherError) {
        let position = await target.position
        if position < end { _ = try await target.prefill(Array(chosen[position..<end]), logits: .none) }
    }

    /// Leaves the target holding `kept` after `base` (the checkpoint's position), from wherever it is past there.
    static func keep(_ target: any LanguageEngine, _ kept: [Int32], after base: Int, checkpoint: EngineSnapshot?)
        async throws(AetherError)
    {
        guard await target.position != base + kept.count else { return }
        if let checkpoint, let hybrid = target as? any RecurrentCheckpointing {
            try await hybrid.rollback(to: checkpoint)
            if !kept.isEmpty { _ = try await target.prefill(kept, logits: .none) }
        } else {
            try await target.rewind(to: base + kept.count)
        }
    }
}

/// What speculation did for one reply: rounds, drafted and accepted tokens.
public struct SpeculationSummary: Sendable, Hashable {
    /// Verification feeds of the target.
    public var rounds: Int
    /// Tokens the draft proposed.
    public var drafted: Int
    /// Of `drafted`, those the target agreed with.
    public var accepted: Int
    /// Why speculation stopped for this reply (the target can't return a logits row per fed token, …); nil when it
    /// ran to the end.
    public var fallback: String?

    public init(rounds: Int = 0, drafted: Int = 0, accepted: Int = 0, fallback: String? = nil) {
        self.rounds = rounds
        self.drafted = drafted
        self.accepted = accepted
        self.fallback = fallback
    }

    /// Accepted over drafted (0 when nothing was drafted).
    public var acceptanceRate: Double { drafted == 0 ? 0 : Double(accepted) / Double(drafted) }
    /// Tokens produced per target feed: accepted plus the target's own token each round.
    public var tokensPerRound: Double { rounds == 0 ? 0 : Double(accepted + rounds) / Double(rounds) }
}

/// Greedy speculative decoding on a target engine, the same shape as the engine's own greedy decode
/// (``LanguageEngine/beginGreedy(first:limit:)``): create it after the prompt, call ``next()`` until it returns nil or
/// the caller stops, and always ``end()``.
///
/// Each round the draft proposes up to `draftTokens` tokens after the newest chosen one; the target is fed that token
/// and the proposals in one call, reading one logits row per fed token; the proposals are accepted while they equal
/// the target's argmax, and the target's own argmax at the first disagreement (or after the last proposal) follows
/// them. So every token returned is the target's greedy choice, exactly as stepping would produce, and each round
/// returns at least one. The target is then rewound past the rejected proposals; a hybrid target (recurrent state,
/// ``RecurrentCheckpointing``) is checkpointed before the feed and, after a rejection, rolled back, and the next
/// round's feed carries the kept tokens again ahead of its proposals.
///
/// Needs a target whose feeds can return every row (`LogitsSelection.all`). A target that
/// refuses that (a `rows: last` graph) is detected on the first round, before anything is fed, and the rest of the
/// reply runs on the target's own greedy path (``SpeculationSummary/fallback`` says why).
public struct SpeculativeGreedyDecoder {
    public let target: any LanguageEngine
    public let draft: DraftModel
    public let draftTokens: Int
    /// Speculation's accounting so far.
    public private(set) var summary = SpeculationSummary()

    /// The context the target held at ``init``, the first token and every token returned since.
    private var chosen: [Int32]
    /// Tokens of the current round's verification not yet returned (the target already holds all but the last).
    private var pending: [Int32] = []
    /// With an MTP head as the draft: its guess for the token after the newest chosen one, when the last feed gave one.
    private var headDraft: Int32?
    private var remaining: Int
    private var returned = 0
    private let start: Int
    /// The target's own greedy decode, once speculation fell back to it.
    private var fallback = false
    private var ended = false
    /// A hybrid target's recurrent states where the current round began, and that position.
    private var roundStart: (position: Int, checkpoint: EngineSnapshot?) = (0, nil)

    /// `context`: the tokens the target holds (its position must equal `context.count`); `first`: the caller's pick
    /// from the context's last logits, not yet fed; `limit`: the most tokens to return after it.
    public init(target: any LanguageEngine, draft: DraftModel, draftTokens: Int, context: [Int32], first: Int32, limit: Int)
        throws(AetherError)
    {
        guard SpeculationTarget.supports(target) else {
            throw .unsupportedOperation("speculative decoding on a target with recurrent state and no checkpoints")
        }
        guard draftTokens >= 1 else { throw .generation(.invalidParameters("draftTokens \(draftTokens); at least 1")) }
        guard !draft.isTargetHead || ObjectIdentifier(draft.engine as AnyObject) == ObjectIdentifier(target as AnyObject) else {
            throw .unsupportedOperation("an MTP head drafts only for its own model")
        }
        self.target = target
        self.draft = draft
        self.draftTokens = draftTokens
        self.chosen = context + [first]
        self.start = context.count
        self.remaining = max(0, limit)
    }

    /// The next greedy token of the target; nil at the limit or when the calling task is cancelled.
    public mutating func next() async throws(AetherError) -> Int32? {
        guard !ended, remaining > 0, !Task.isCancelled else { return nil }
        if fallback {
            guard let token = try await target.nextGreedy() else { return nil }
            return deliver(token)
        }
        if pending.isEmpty {
            // At capacity the newest chosen token can't be fed: the reply ends there, as stepping would end it.
            guard chosen.count <= target.maxCapacity else { return nil }
            try await round()
        }
        if fallback { return try await next() }
        return deliver(pending.removeFirst())
    }

    private mutating func deliver(_ token: Int32) -> Int32 {
        chosen.append(token)
        returned += 1
        remaining -= 1
        return token
    }

    /// One draft-and-verify round: fills `pending` with the accepted proposals and the target's next token, and
    /// leaves the target holding every chosen token and the accepted proposals (all of `pending` but its last).
    private mutating func round() async throws(AetherError) {
        if let reason = SpeculationTarget.oneTokenPerCall(target) {
            summary.fallback = reason
            fallback = true
            try await SpeculationTarget.catchUp(target, chosen, to: chosen.count - 1)
            try await target.beginGreedy(first: chosen[chosen.count - 1], limit: remaining)
            return
        }
        let position = await target.position
        // The chosen tokens the target doesn't hold: the newest, and on a hybrid the tokens a rejection left unfed.
        let unfed = Array(chosen[position...])
        let room = target.maxCapacity - position
        // The round returns accepted + 1 tokens; feeding the unfed tokens and k proposals needs that many slots.
        let k = max(0, min(draftTokens, remaining - 1, room - unfed.count))
        var proposals: [Int32]
        if draft.isTargetHead {
            proposals = k >= 1 ? headDraft.map { [$0] } ?? [] : []
        } else {
            proposals = try await draft.propose(after: chosen, count: k)
        }
        headDraft = nil
        // A draft token outside the target's head can't be accepted: stop the proposals there.
        if let bad = proposals.firstIndex(where: { $0 < 0 || Int($0) >= target.vocab }) { proposals.removeSubrange(bad...) }
        let fed = unfed + proposals
        roundStart = (position, try await SpeculationTarget.checkpoint(target))
        let logits: Logits
        do throws(AetherError) {
            guard let rows = try await target.prefill(fed, logits: .all) else {
                throw AetherError.unsupportedOperation("the target returned no logits for a verification feed")
            }
            logits = rows
        } catch .manifestMismatch(let field, _, let found) where field.hasSuffix("logits.rows") && fed.count > 1 {
            // Refused before anything was fed: decode the rest on the target's own greedy path.
            summary.fallback = "the target returns one logits row per feed (\(found))"
            fallback = true
            try await SpeculationTarget.catchUp(target, chosen, to: chosen.count - 1)
            try await target.beginGreedy(first: chosen[chosen.count - 1], limit: remaining)
            return
        }
        guard logits.rows == fed.count else {
            throw .manifestMismatch(field: "logits rows", expected: "\(fed.count)", found: "\(logits.rows)")
        }
        // The row after the newest chosen token checks the first proposal.
        let offset = unfed.count - 1
        var accepted = 0
        var next = try Logits.argmax(logits.row(offset))
        while accepted < proposals.count, next == proposals[accepted] {
            accepted += 1
            next = try Logits.argmax(logits.row(offset + accepted))
        }
        summary.rounds += 1
        summary.drafted += proposals.count
        summary.accepted += accepted
        // The head's guess at the last row follows that row's argmax, which is `next` once every proposal is kept.
        if draft.isTargetHead, accepted == proposals.count {
            headDraft = await SpeculationTarget.headDraft(target, rows: fed.count)
        }
        // Keep the unfed tokens and the accepted proposals; drop the rejected ones.
        try await SpeculationTarget.settle(target, fedCount: fed.count, kept: Array(fed.prefix(unfed.count + accepted)),
                                           after: position, checkpoint: roundStart.checkpoint, deferUpTo: draftTokens)
        pending = Array(proposals.prefix(accepted)) + [next]
    }

    /// Ends the decode: the target holds every chosen token but the last (as ``LanguageEngine/endGreedy()`` leaves it),
    /// so the caller's mirror is `context + [first] + returned.dropLast()`. Returns how many tokens were returned.
    @discardableResult
    public mutating func end() async throws(AetherError) -> Int {
        guard !ended else { return returned }
        ended = true
        if fallback {
            try await target.endGreedy()
            return returned
        }
        // context + [first] + returned.dropLast(): the first token is fed once anything followed it.
        let fed = start + returned
        let position = await target.position
        if position < fed {
            try await SpeculationTarget.catchUp(target, chosen, to: fed)
        } else if position > fed {
            let base = min(roundStart.position, fed)
            try await SpeculationTarget.keep(target, Array(chosen[base..<fed]), after: base, checkpoint: roundStart.checkpoint)
        }
        return returned
    }
}
