use super::checked;

unsafe extern "C" {
    fn raptor_window(n: usize, end: usize, cap: usize, limit: usize) -> usize;
    fn raptor_place(remaining: &mut u64, bytes: u64) -> bool;
    fn raptor_selector(
        prev: *const u16,
        prev_len: usize,
        next: *const u16,
        next_len: usize,
        ids: *const u32,
        count: usize,
        scores: *mut f32,
        len: usize,
        gates: *const f32,
        gates_len: usize,
        tokens: *mut u32,
        rows: usize,
        anchor: u32,
        temp: f32,
        cutoff: f32,
        rng: &mut u64,
    ) -> usize;
}

pub(crate) fn place(remaining: &mut u64, bytes: u64) -> bool {
    checked(unsafe { raptor_place(remaining, bytes) })
}

pub(crate) fn window(n: usize, end: usize, cap: usize, limit: usize) -> usize {
    checked(unsafe { raptor_window(n, end, cap, limit) })
}

pub(crate) fn selector(
    prev: &[u16],
    next: &[u16],
    ids: &[u32],
    scores: &mut [f32],
    gates: &[f32],
    tokens: &mut [u32],
    anchor: u32,
    temp: f32,
    cutoff: f32,
    rng: &mut u64,
) -> usize {
    checked(unsafe {
        raptor_selector(
            prev.as_ptr(),
            prev.len(),
            next.as_ptr(),
            next.len(),
            ids.as_ptr(),
            ids.len(),
            scores.as_mut_ptr(),
            scores.len(),
            gates.as_ptr(),
            gates.len(),
            tokens.as_mut_ptr(),
            tokens.len(),
            anchor,
            temp,
            cutoff,
            rng,
        )
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn sampled_selector_cuts_before_drawing_a_second_token() {
        let mut rng = 9;
        let mut tokens = [99; 2];
        let mut scores = [0.0; 4];
        let n = selector(
            &[0; 2],
            &[0; 2],
            &[0, 1, 0, 1],
            &mut scores,
            &[1.0; 2],
            &mut tokens,
            0,
            0.6,
            0.3,
            &mut rng,
        );
        assert_eq!(n, 1);
        assert_eq!(tokens[1], 99);
        assert_eq!(&scores[..2], &[0.5, 0.5]);
        let mut expected = 9;
        crate::sampler::splitmix64(&mut expected);
        assert_eq!(rng, expected);
    }
}
