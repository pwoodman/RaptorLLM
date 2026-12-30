# Tree verification research

Status: design only. No tree execution is enabled and no speed or output-equivalence claim follows from this design.

## Selection and verification

Start with a committed target state and a bounded proposal tree. Each node identifies a token, its parent, depth, proposal probability when relevant, and source. Use model-driven probabilities to prioritize nodes under a measured row and scratch budget. Preserve a single-chain fallback and let the existing arbiter select the source. Do not prune target experts or use historical expert routes to predict sibling demand.

Each target row sees the committed prefix and only its ancestors, never siblings. The target's logits and the grammar state at the corresponding parent determine eligibility. Greedy acceptance follows target choices along the proposed path; an absent child becomes the correction token. Sampled verification must preserve the exact target distribution, including the existing RNG draw order and rejection accounting. Until that is demonstrated, sampled requests use the existing path.

## State transaction

Reserve KV pages, attention masks, logits, per-row metadata and all recurrent snapshots before submitting. Account for their peak together with placement, expert reservation and existing live memory. Build in scratch space, isolating uncommitted branches. On acceptance commit only the selected chain in order. On rejection, cancellation, deadline or allocation failure, restore the committed KV length, recurrent/short-convolution state, position/indexer data, sampling RNG and grammar state. Do not reclaim buffers before submitted work completes. If any backend cannot snapshot or roll back a state component, fall back to linear verification.

## Evidence gates

1. Use synthetic trees with arbitrary branch orders, near ties, empty and maximum depths, EOG, grammar-constrained tokens, and every accepted prefix length. Compare each row with an independent serial target.
2. Perturb every discarded sibling and verify identical committed KV, recurrent state and continuation. Exercise rejection at every depth and cancellation at every boundary.
3. Compare seeded distributions and draw counts before enabling sampled trees; compare greedy token IDs, text, stop behavior and logprobs against ordinary generation.
4. Measure peak scratch and reservation failures, selection and transfer costs, complete step time, first-request prefill and decode separately. Benchmark approved models one at a time against a matched release control, both run orders, with unchanged precision and placement.
5. Ship no default until end-to-end committed tokens per second improves on fresh code and audit workloads without output drift or memory regressions. Keep individual backend support opt-in until these gates pass.

Prior synthetic tree attention and rollback evidence in [decode experiments](DECODE-EXPERIMENTS.md) used prescribed paths, not model-driven selection. It does not establish an end-to-end gain.
