use super::{lookup_draft, original_lookup};
use std::hint::black_box;
use std::time::Instant;

#[test]
fn matches_legacy_priority_and_overlap() {
    for len in 0..=14 {
        for pattern in 0..1u32 << len {
            let ids: Vec<_> = (0..len).map(|i| (pattern >> i) & 1).collect();
            for cap in [0, 1, 8, usize::MAX] {
                assert_eq!(lookup_draft(&ids, cap), original_lookup(&ids, cap), "{ids:?} cap {cap}");
            }
        }
    }
}

#[test]
fn matches_across_scan_chunks_and_late_divergence() {
    let mut seed = 42u32;
    for len in [66, 67, 68, 127, 128, 129, 1025, 32768, 32833] {
        let mut ids: Vec<_> = (0..len)
            .map(|_| {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                seed >> 27
            })
            .collect();
        for back in [1, 2, 3, 63, 64, 65, 127, 128, 129, 2049] {
            for width in [3, 4, 5, 6, 7, 31, 32, 33] {
                if back + width <= len {
                    ids.copy_within(len - back - width..len - back, len - width);
                    assert_eq!(lookup_draft(&ids, 8), original_lookup(&ids, 8), "{len} {back} {width}");
                }
            }
        }
    }
}

#[test]
fn respects_window_start_in_all_three_tiers() {
    for offset in 0..=10 {
        let mut ids = vec![100; 32768 + offset];
        let n = ids.len();
        ids[..8].copy_from_slice(&[1, 2, 3, 4, 5, 6, 7, 8]);
        ids[200..205].copy_from_slice(&[5, 6, 7, 8, 99]);
        ids[300..304].copy_from_slice(&[6, 7, 8, 98]);
        ids[n - 8..].copy_from_slice(&[1, 2, 3, 4, 5, 6, 7, 8]);
        for cap in [1, 8] {
            assert_eq!(lookup_draft(&ids, cap), original_lookup(&ids, cap));
            ids[200] = 0;
            assert_eq!(lookup_draft(&ids, cap), original_lookup(&ids, cap));
            ids[200] = 5;
        }
    }
}

#[test]
#[ignore = "CPU microbenchmark, no model or device required"]
fn recency_bench() {
    type Lookup = fn(&[u32], usize) -> (Vec<u32>, usize);
    fn nanos(f: Lookup, ids: &[u32], count: usize) -> f64 {
        let start = Instant::now();
        for _ in 0..count {
            black_box(f(black_box(ids), 5));
        }
        start.elapsed().as_secs_f64() * 1e9 / count as f64
    }
    let mut cases = vec![
        ("short_miss", (0..128).collect::<Vec<u32>>()),
        ("long_miss", (0..16384).collect()),
        ("repeated_end", (0..16384).map(|i| if i % 3 == 0 { 0 } else { i }).collect()),
        ("edit", (0..8192).chain(0..8192).collect()),
        ("repeat", vec![0; 16384]),
    ];
    let mut suffix: Vec<u32> = (0..4096).flat_map(|i| [i, 7, 8, 9]).collect();
    suffix.extend([100000, 7, 8, 9]);
    cases.push(("common_triple", suffix));
    for (name, ids) in cases {
        assert_eq!(lookup_draft(&ids, 5), original_lookup(&ids, 5));
        let count = if name == "repeat" || ids.len() < 1024 { 20000 } else { 300 };
        let mut samples = [Vec::new(), Vec::new()];
        for _ in 0..5 {
            for i in [0, 1, 1, 0] {
                samples[i].push(nanos(if i == 0 { original_lookup } else { lookup_draft }, &ids, count));
            }
        }
        let [old, new] = samples.map(|mut times| {
            times.sort_by(f64::total_cmp);
            (times[4] + times[5]) / 2.
        });
        eprintln!("{name} old={old:.1} ns new={new:.1} ns ratio={:.2}", old / new);
    }
}
