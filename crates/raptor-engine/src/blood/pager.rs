//! Stable, per-engine storage lent to the Blood radix pager. Page ids in
//! device tables remain zero-based. No device pointers are stored here.
use super::checked;
use raptor_kv::{PagerStats, PrefixMatch, PAGE_TOKENS};
const _: () = assert!(PAGE_TOKENS == 16);

#[repr(C)]
#[derive(Clone, Default, Debug)]
struct Page {
    parent: u64,
    children: u64,
    refs: u64,
    used: u64,
    reused: u64,
    bound: u64,
    link: u64,
    rank: u64,
    bucket: u64,
    probation: u64,
    protected: u64,
}

#[repr(C)]
#[derive(Default, Debug)]
struct State {
    clock: u64,
    available: usize,
    free_head: usize,
    cold: usize,
    hot: usize,
    hits: u64,
    misses: u64,
    evictions: u64,
    allocs: u64,
}

#[derive(Debug)]
pub(crate) struct RadixPager {
    state: State,
    pages: Vec<Page>,
    keys: Vec<u32>,
}

unsafe extern "C" {
    fn raptor_pager_init(p: &mut State, pages: *mut Page, n: usize);
    fn raptor_pager_alloc(p: &mut State, pages: *mut Page, n: usize, keys: *const u32, len: usize) -> usize;
    fn raptor_pager_match(
        p: &mut State,
        pages: *mut Page,
        n: usize,
        keys: *const u32,
        len: usize,
        tokens: *const u32,
        count: usize,
        output: *mut u32,
        cap: usize,
    ) -> usize;
    fn raptor_pager_insert(
        p: &mut State,
        pages: *mut Page,
        n: usize,
        keys: *mut u32,
        len: usize,
        tokens: *const u32,
        count: usize,
        ids: *const u32,
        size: usize,
    );
    fn raptor_pager_release(p: &mut State, pages: *mut Page, n: usize, ids: *const u32, size: usize);
    fn raptor_export_page(pages: *const Page, n: usize, keys: *const u32, len: usize, id: usize, tokens: *mut u32, count: usize) -> usize;
}

impl RadixPager {
    pub fn new(cap: usize) -> Self {
        assert!(u32::try_from(cap).is_ok());
        let mut pager = Self {
            state: State::default(),
            pages: vec![Page::default(); cap + 1],
            keys: vec![0; (cap + 1) * PAGE_TOKENS],
        };
        pager.clear();
        pager
    }
    pub fn clear(&mut self) {
        self.state = State::default();
        self.pages.fill(Page::default());
        unsafe { raptor_pager_init(&mut self.state, self.pages.as_mut_ptr(), self.pages.len()) };
        super::check_trap();
    }
    pub fn capacity(&self) -> usize {
        self.pages.len() - 1
    }
    pub fn free_pages(&self) -> usize {
        self.state.available
    }
    pub fn stats(&self) -> PagerStats {
        PagerStats {
            hits: self.state.hits,
            misses: self.state.misses,
            evictions: self.state.evictions,
            allocs: self.state.allocs,
        }
    }
    pub fn alloc_page(&mut self) -> Option<u32> {
        let n = checked(unsafe {
            raptor_pager_alloc(
                &mut self.state,
                self.pages.as_mut_ptr(),
                self.pages.len(),
                self.keys.as_ptr(),
                self.keys.len(),
            )
        });
        n.checked_sub(1).map(|id| id as u32)
    }
    pub fn match_prefix(&mut self, tokens: &[u32]) -> PrefixMatch {
        let mut pages = vec![0u32; (tokens.len() / PAGE_TOKENS).min(self.capacity())];
        let n = checked(unsafe {
            raptor_pager_match(
                &mut self.state,
                self.pages.as_mut_ptr(),
                self.pages.len(),
                self.keys.as_ptr(),
                self.keys.len(),
                tokens.as_ptr(),
                tokens.len(),
                pages.as_mut_ptr(),
                pages.len(),
            )
        });
        pages.truncate(n);
        PrefixMatch {
            pages,
            matched_tokens: n * PAGE_TOKENS,
        }
    }
    pub fn insert_prefix(&mut self, tokens: &[u32], ids: &[u32]) {
        unsafe {
            raptor_pager_insert(
                &mut self.state,
                self.pages.as_mut_ptr(),
                self.pages.len(),
                self.keys.as_mut_ptr(),
                self.keys.len(),
                tokens.as_ptr(),
                tokens.len(),
                ids.as_ptr(),
                ids.len(),
            )
        };
        super::check_trap();
    }
    pub fn release(&mut self, ids: &[u32]) {
        unsafe { raptor_pager_release(&mut self.state, self.pages.as_mut_ptr(), self.pages.len(), ids.as_ptr(), ids.len()) };
        super::check_trap();
    }
    pub fn export_cached(&self) -> Vec<(Vec<u32>, u32)> {
        let mut result = Vec::new();
        for id in 1..self.pages.len() {
            let read = |out: &mut [u32]| {
                checked(unsafe {
                    raptor_export_page(
                        self.pages.as_ptr(),
                        self.pages.len(),
                        self.keys.as_ptr(),
                        self.keys.len(),
                        id,
                        out.as_mut_ptr(),
                        out.len(),
                    )
                })
            };
            let n = read(&mut []);
            if n > 0 {
                let mut prefix = vec![0; n];
                assert_eq!(read(&mut prefix), n);
                result.push((prefix, (id - 1) as u32));
            }
        }
        // File cache insertion requires ancestors before their children.
        result.sort_by_key(|(prefix, _)| prefix.len());
        result
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn paged_branches_pins_reuse_and_eviction_match_reference() {
        for cap in [0, 1, 2, 5, 16, 64] {
            let mut a = RadixPager::new(cap);
            let mut b = raptor_kv::RadixPager::new(cap);
            let mut pinned = Vec::new();
            let mut seed = 421;
            for turn in 0..640 {
                let mut rand = || crate::sampler::splitmix64(&mut seed);
                let mut tokens = vec![];
                for _ in 0..1 + rand() % 7 {
                    tokens.extend([(rand() % 4) as u32; PAGE_TOKENS]);
                }
                let result = a.match_prefix(&tokens);
                assert_eq!(result, b.match_prefix(&tokens));
                let mut ids = result.pages;
                while ids.len() < tokens.len() / PAGE_TOKENS {
                    let id = a.alloc_page();
                    assert_eq!(id, b.alloc_page(), "turn {turn} cap {cap}");
                    let Some(id) = id else { break };
                    ids.push(id);
                }
                if rand() % 5 != 0 {
                    a.insert_prefix(&tokens, &ids);
                    b.insert_prefix(&tokens, &ids);
                }
                if turn % 4 == 0 {
                    a.release(&pinned);
                    b.release(&pinned);
                    pinned = ids;
                } else {
                    a.release(&ids);
                    b.release(&ids);
                }
                assert_eq!(a.free_pages(), b.free_pages());
                let (x, y) = (a.stats(), b.stats());
                assert_eq!((x.hits, x.misses, x.evictions, x.allocs), (y.hits, y.misses, y.evictions, y.allocs));
                if turn % 23 == 0 {
                    let (mut x, mut y) = (a.export_cached(), b.export_cached());
                    x.sort();
                    y.sort();
                    assert_eq!(x, y);
                }
            }
            a.clear();
            assert_eq!(a.free_pages(), cap);
            assert!(a.export_cached().is_empty());
        }
    }
}
