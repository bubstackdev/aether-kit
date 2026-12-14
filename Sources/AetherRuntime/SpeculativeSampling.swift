/// One token's sampling distribution, dense over a head: the probabilities ``Sampler`` would draw from (temperature,
/// top-k and top-p applied, a constraint's tokens removed), zero elsewhere.
public struct TokenDistribution: Sendable, Hashable {
    public var probabilities: [Double]

    public init(probabilities: [Double]) { self.probabilities = probabilities }

    /// The distribution of `row` under `parameters` (sampled: temperature > 0) and `constraint`, over `width` ids (at
    /// least the row's).
    public init(row: ArraySlice<Float>, parameters: SamplingParameters, constraint: TokenConstraint, width: Int)
        throws(AetherError)
    {
        var logits = Array(row)
        if case .allowed(let allowed) = constraint {
            guard allowed.vocabularySize == logits.count else {
                throw .generation(.constraintExhausted("a \(allowed.vocabularySize)-token constraint on a \(logits.count)-row head"))
            }
            guard !logits.contains(where: \.isNaN) else { throw .generation(.invalidLogits("NaN")) }
            allowed.mask(&logits)
        }
        let best = try Logits.argmax(logits[...])
        var probabilities = [Double](repeating: 0, count: max(width, logits.count))
        if logits[Int(best)] == .infinity {
            // +inf forces the token, as in ``Sampler``.
            probabilities[Int(best)] = 1
        } else {
            let candidates = try Sampler.distribution(logits, temperature: parameters.temperature, topK: parameters.topK, topP: parameters.topP)
            for (id, p) in zip(candidates.ids, candidates.probabilities) { probabilities[id] = p }
        }
        self.probabilities = probabilities
    }

    public func probability(_ token: Int32) -> Double {
        token >= 0 && Int(token) < probabilities.count ? probabilities[Int(token)] : 0
    }

    /// Inverse CDF in ascending id order (``Sampler``'s rule).
    public func draw(_ unit: Double) -> Int32 {
        var cumulative = 0.0
        var last = 0
        for (id, p) in probabilities.enumerated() where p > 0 {
            cumulative += p
            last = id
            if unit < cumulative { return Int32(id) }
        }
        return Int32(last)
    }

    /// Speculative sampling's acceptance test (Leviathan et al. 2023, Chen et al. 2023) for a token the draft drew from
    /// `draft`: kept with probability min(1, p/q). Otherwise the replacement comes from the residual max(0, p − q),
    /// normalized. Either way the token is distributed exactly as a draw from `self`.
    public static func verify(_ token: Int32, target p: TokenDistribution, draft q: TokenDistribution, rng: inout SeededRandom)
        -> (accepted: Bool, token: Int32)
    {
        let pt = p.probability(token), qt = q.probability(token)
        let u = rng.nextUnit()
        if qt > 0, u < pt / qt { return (true, token) }
        var residual = [Double](repeating: 0, count: p.probabilities.count)
        var total = 0.0
        for i in residual.indices {
            let r = p.probabilities[i] - (i < q.probabilities.count ? q.probabilities[i] : 0)
            if r > 0 {
                residual[i] = r
                total += r
            }
        }
        // p == q up to rounding: the residual is empty, and a draw from p is the same distribution.
        guard total > 0 else { return (false, p.draw(rng.nextUnit())) }
        for i in residual.indices where residual[i] > 0 { residual[i] /= total }
        return (false, TokenDistribution(probabilities: residual).draw(rng.nextUnit()))
    }
}

extension DraftModel {
    /// Brings the draft to `context` and draws up to `count` tokens after it from its own distributions under
    /// `parameters` and `constraint`, on the host path (one step per token). Returns each token with the distribution
    /// it was drawn from (over `width` ids), and the RNG after the draws.
    public func sample(
        after context: [Int32], count: Int, parameters: SamplingParameters, constraint: TokenConstraint, width: Int,
        rng: SeededRandom
    ) async throws(AetherError) -> (tokens: [Int32], distributions: [TokenDistribution], rng: SeededRandom) {
        var rng = rng
        guard !isTargetHead, count > 0, let first = context.last else { return ([], [], rng) }
        let fed = context.count - 1
        let count = min(count, engine.maxCapacity - fed - 1)
        guard count > 0 else { return ([], [], rng) }
        try await sync(to: context, fed: fed)
        // A hybrid draft checkpoints here, so the next round rolls back to it rather than prefilling from scratch.
        try await mark()
        var tokens: [Int32] = [], distributions: [TokenDistribution] = []
        var last = first
        do throws(AetherError) {
            while tokens.count < count {
                let row = try await engine.step(last)
                mirror.append(last)
                // The constraint is on the target's head; a draft head of another width sees it unconstrained.
                let draftConstraint: TokenConstraint
                if case .allowed(let allowed) = constraint, allowed.vocabularySize != row.vocab { draftConstraint = .unconstrained }
                else { draftConstraint = constraint }
                let q = try TokenDistribution(row: row.last, parameters: parameters, constraint: draftConstraint, width: width)
                last = q.draw(rng.nextUnit())
                tokens.append(last)
                distributions.append(q)
            }
        } catch {
            invalidate()
            throw error
        }
        return (tokens, distributions, rng)
    }
}

/// Speculative sampling on a target engine (issue #225): the draft draws tokens from its own distribution, the target
/// checks them in one feed, and each is kept with probability min(1, p/q), the first rejected one replaced by a draw
/// from the residual. The tokens are distributed exactly as the target's own sampling under the same parameters
/// (temperature, top-k, top-p and the constraint), but a seed gives other draws than ``Sampler`` does: a reply is
/// reproducible for a seed, draft and `draftTokens`, not across them.
///
/// The same shape as ``SpeculativeGreedyDecoder``: ``next()`` until nil, then always ``end()``. Without a repetition
/// penalty (it would make each distribution depend on the draws before it in the round). A target that can't return
/// every logits row checks one token per feed: plain host sampling (``SpeculationSummary/fallback`` says why).
public struct SpeculativeSampler {
    public let target: any LanguageEngine
    public let draft: DraftModel
    public let draftTokens: Int
    public let parameters: SamplingParameters
    public let constraint: TokenConstraint
    public private(set) var summary = SpeculationSummary()

    private var rng: SeededRandom
    private var chosen: [Int32]
    private var pending: [Int32] = []
    private var remaining: Int
    private var returned = 0
    private let start: Int
    private var oneRow = false
    /// With an MTP head as the draft: its guess for the token after the newest chosen one, when the last feed gave one.
    private var headDraft: Int32?
    private var ended = false
    private var roundStart: (position: Int, checkpoint: EngineSnapshot?) = (0, nil)

    /// `context`: the tokens the target holds; `first`: the caller's draw from the context's last logits, not yet fed;
    /// `limit`: the most tokens to return after it. `constraint` applies to every token (a padded head's
    /// tokenizer rows, say).
    public init(
        target: any LanguageEngine, draft: DraftModel, draftTokens: Int, parameters: SamplingParameters,
        constraint: TokenConstraint = .unconstrained, context: [Int32], first: Int32, limit: Int
    ) throws(AetherError) {
        guard SpeculationTarget.supports(target) else {
            throw .unsupportedOperation("speculative decoding on a target with recurrent state and no checkpoints")
        }
        guard draftTokens >= 1 else { throw .generation(.invalidParameters("draftTokens \(draftTokens); at least 1")) }
        guard !draft.isTargetHead || ObjectIdentifier(draft.engine as AnyObject) == ObjectIdentifier(target as AnyObject) else {
            throw .unsupportedOperation("an MTP head drafts only for its own model")
        }
        guard !parameters.isGreedy, parameters.repetitionPenalty == 1 else {
            throw .generation(.invalidParameters("speculative sampling needs temperature > 0 and no repetition penalty"))
        }
        try parameters.validate()
        self.target = target
        self.draft = draft
        self.draftTokens = draftTokens
        self.parameters = parameters
        self.constraint = constraint
        // Its own stream, apart from the caller's sampler (which drew `first`).
        rng = SeededRandom(seed: parameters.seed ^ 0x5bec_d1a7_5a3b_1e00)
        chosen = context + [first]
        start = context.count
        remaining = max(0, limit)
    }

    public mutating func next() async throws(AetherError) -> Int32? {
        guard !ended, remaining > 0, !Task.isCancelled else { return nil }
        if pending.isEmpty {
            guard chosen.count <= target.maxCapacity else { return nil }
            try await round()
        }
        let token = pending.removeFirst()
        chosen.append(token)
        returned += 1
        remaining -= 1
        return token
    }

    private mutating func round() async throws(AetherError) {
        let position = await target.position
        // The chosen tokens the target doesn't hold: the newest, and on a hybrid the tokens a rejection left unfed.
        let unfed = Array(chosen[position...])
        let room = target.maxCapacity - position
        let width = target.vocab
        if !oneRow, let reason = SpeculationTarget.oneTokenPerCall(target) {
            summary.fallback = reason
            oneRow = true
        }
        let k = oneRow ? 0 : max(0, min(draftTokens, remaining - 1, room - unfed.count))
        let proposals: [Int32]
        let distributions: [TokenDistribution]
        if draft.isTargetHead {
            // The head's draft is deterministic: a point mass, so it's kept with probability p(draft).
            proposals = k >= 1 ? headDraft.map { [$0] } ?? [] : []
            distributions = proposals.map { token in
                var q = [Double](repeating: 0, count: width)
                q[Int(token)] = 1
                return TokenDistribution(probabilities: q)
            }
        } else {
            let drafted = try await draft.sample(after: chosen, count: k, parameters: parameters, constraint: constraint,
                                                 width: width, rng: rng)
            rng = drafted.rng
            proposals = drafted.tokens
            distributions = drafted.distributions
        }
        headDraft = nil
        let fed = unfed + proposals
        roundStart = (position, try await SpeculationTarget.checkpoint(target))
        let logits: Logits
        do throws(AetherError) {
            guard let rows = try await target.prefill(fed, logits: .all) else {
                throw AetherError.unsupportedOperation("the target returned no logits for a verification feed")
            }
            logits = rows
        } catch .manifestMismatch(let field, _, let found) where field.hasSuffix("logits.rows") && fed.count > 1 {
            // Refused before anything was fed: check one token per feed from now on.
            summary.fallback = "the target returns one logits row per feed (\(found))"
            oneRow = true
            return try await round()
        }
        guard logits.rows == fed.count else {
            throw .manifestMismatch(field: "logits rows", expected: "\(fed.count)", found: "\(logits.rows)")
        }
        let offset = unfed.count - 1
        var accepted = 0
        var next: Int32?
        for (i, token) in proposals.enumerated() {
            let p = try TokenDistribution(row: logits.row(offset + i), parameters: parameters, constraint: constraint, width: width)
            let check = TokenDistribution.verify(token, target: p, draft: distributions[i], rng: &rng)
            if !check.accepted {
                next = check.token
                break
            }
            accepted += 1
        }
        if next == nil {
            let p = try TokenDistribution(row: logits.row(offset + accepted), parameters: parameters, constraint: constraint, width: width)
            next = p.draw(rng.nextUnit())
        }
        if !oneRow {
            summary.rounds += 1
            summary.drafted += proposals.count
            summary.accepted += accepted
        }
        // The head's guess at the last row follows that row's argmax: usable when the draw took it.
        if draft.isTargetHead, !oneRow, accepted == proposals.count,
           try Logits.argmax(logits.row(fed.count - 1)) == next! {
            headDraft = await SpeculationTarget.headDraft(target, rows: fed.count)
        }
        try await SpeculationTarget.settle(target, fedCount: fed.count, kept: Array(fed.prefix(unfed.count + accepted)),
                                           after: position, checkpoint: roundStart.checkpoint, deferUpTo: draftTokens)
        pending = Array(proposals.prefix(accepted)) + [next!]
    }

    /// Ends the decode: the target holds every chosen token but the last. Returns how many tokens were returned.
    @discardableResult
    public mutating func end() async throws(AetherError) -> Int {
        guard !ended else { return returned }
        ended = true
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
