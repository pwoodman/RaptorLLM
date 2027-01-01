use super::*;

const _: () = assert!(PREFILL_BATCH <= crate::swa_pool::SWA_CHUNK);

#[test]
fn measured_batch_obeys_ring_and_budget_boundaries() {
    let mut shape = graph::Shape {
        measured: true,
        normal: PREFILL_BATCH,
        tight: PREFILL_BATCH_TIGHT,
        maximum: PREFILL_BATCH_MOE,
        margin: PREFILL_BATCH_MARGIN,
        emb: 256,
        heads: 4,
        dim: 64,
        kv: 128,
        ff: 1024,
        vocab: 8192,
        experts: 16,
        used: 2,
        verify: 4,
        lookup: 32,
        ..Default::default()
    };
    // Count words for this fixture independently of the planner. Eight hidden
    // vectors, five queries, two KV vectors, three FFNs and expert workspaces.
    let row = 4 * (8 * 256 + 5 * 256 + 2 * 128 + 3 * 1024 + 2 * 256 + 2 * (16 + 2));
    for ring in [1, 13, 255, 256, 257, 511, 512, 513, 768, 1023, 1024, 2047, 2048, usize::MAX] {
        shape.ring = ring;
        let cap = ring.min(shape.maximum);
        let tiers: Vec<_> = std::iter::successors(Some(cap), |&n| (n > shape.tight).then_some(n / 2)).collect();
        let mut budgets = vec![0, shape.margin - 1, shape.margin, u64::MAX];
        for &rows in &tiers {
            let exact = shape.margin + row * rows as u64;
            budgets.extend([exact - 1, exact, exact + 1]);
        }
        for free in budgets {
            shape.free = free;
            let expected = tiers
                .iter()
                .copied()
                .find(|&n| shape.margin + row * n as u64 <= free)
                .unwrap_or(*tiers.last().unwrap());
            assert_eq!(load::moe_prefill_batch(free, row, Some(ring)), expected);
            for integrated in [false, true] {
                shape.integrated = integrated;
                let batch = if integrated { expected.min(shape.normal) } else { expected };
                let scratch = shape.plan().unwrap();
                assert_eq!(scratch.batch, batch, "{shape:?}");
                assert_eq!(scratch.routed, batch * shape.used * shape.emb);
                assert_eq!(scratch.groups, (batch + 1) * shape.experts);
                assert_eq!(scratch.lookup, batch.min(shape.lookup));
                assert_eq!(scratch.verify, scratch.lookup.max(shape.verify));
            }
        }
    }
}

#[test]
fn extreme_row_sizes_do_not_wrap_the_budget() {
    assert_eq!(load::moe_prefill_batch(0, 0, None), PREFILL_BATCH_MOE);
    assert_eq!(load::moe_prefill_batch(u64::MAX, u64::MAX, None), PREFILL_BATCH_TIGHT);
    assert_eq!(load::moe_prefill_batch(0, u64::MAX, Some(9)), 9);
    let last_fit = (u64::MAX - PREFILL_BATCH_MARGIN) / PREFILL_BATCH_MOE as u64;
    assert_eq!(load::moe_prefill_batch(u64::MAX, last_fit, None), PREFILL_BATCH_MOE);
    assert_eq!(load::moe_prefill_batch(u64::MAX, last_fit + 1, None), PREFILL_BATCH_MOE / 2);
}
