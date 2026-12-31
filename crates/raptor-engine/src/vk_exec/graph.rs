//! Dense and MoE batch activation plan for the generic Vulkan recorder.
use super::*;

#[derive(Default, Debug, PartialEq, Eq)]
#[repr(C)]
pub(super) struct Shape {
    pub emb: usize,
    pub heads: usize,
    pub dim: usize,
    pub kv: usize,
    pub ff: usize,
    pub vocab: usize,
    pub experts: usize,
    pub used: usize,
    pub conv: usize,
    pub delta: usize,
    pub delta_heads: usize,
    pub layers: usize,
    pub ple: usize,
    pub deep: usize,
    pub verify: usize,
    pub lookup: usize,
    pub ring: usize,
    pub free: u64,
    pub margin: u64,
    pub normal: usize,
    pub tight: usize,
    pub maximum: usize,
    pub measured: bool,
    pub ample: bool,
    pub integrated: bool,
}

#[derive(Default, Debug, PartialEq, Eq)]
#[repr(C)]
pub(super) struct Scratch {
    pub batch: usize,
    pub lookup: usize,
    pub verify: usize,
    pub hidden: usize,
    pub logits: usize,
    pub x: usize,
    pub gate: usize,
    pub query: usize,
    pub kv: usize,
    pub conv: usize,
    pub delta: usize,
    pub delta_heads: usize,
    pub ff: usize,
    pub ple: usize,
    pub router: usize,
    pub ids: usize,
    pub routed: usize,
    pub groups: usize,
    pub deep: usize,
    pub images: usize,
}

#[derive(Default, Debug, PartialEq, Eq)]
#[repr(C)]
pub(super) struct Tail {
    pub collect: bool,
    pub batched: bool,
    pub output: bool,
}

#[cfg(feature = "blood")]
unsafe extern "C" {
    fn raptor_vk_scratch(shape: &Shape, out: &mut Scratch) -> bool;
    fn raptor_vk_tail(rows: usize, mode: &Tail, first: usize, layers: usize, split: &mut usize) -> usize;
}

impl Shape {
    pub fn plan(&self) -> Result<Scratch, EngineError> {
        #[cfg(feature = "blood")]
        {
            let mut out = Scratch::default();
            // The C-layout records mirror vulkan.blood. Only the output is writable.
            if crate::blood::checked(unsafe { raptor_vk_scratch(self, &mut out) }) {
                return Ok(out);
            }
            Err(EngineError::Backend("invalid Vulkan scratch dimensions".into()))
        }
        #[cfg(not(feature = "blood"))]
        Ok(self.reference())
    }

    #[cfg(any(test, not(feature = "blood")))]
    fn reference(&self) -> Scratch {
        let s = self;
        let q = s.heads * s.dim;
        let deep = s.deep.max(1) * s.emb;
        let ple = s.ple * s.layers;
        let pb = if s.measured {
            let row = (7 + s.deep.max(1)) * s.emb
                + 5 * q
                + 2 * s.kv
                + 3 * s.ff
                + s.used * s.emb
                + 2 * (s.experts + s.used)
                + 3 * ple
                + 2 * s.conv
                + 3 * s.delta
                + 2 * s.delta_heads;
            let fit = load::moe_prefill_batch(s.free, row as u64 * 4, Some(s.ring));
            if s.integrated {
                fit.min(PREFILL_BATCH)
            } else {
                fit
            }
        } else if s.ample {
            PREFILL_BATCH
        } else {
            PREFILL_BATCH_TIGHT
        };
        let lookup = s.lookup.min(pb);
        let verify = s.verify.max(lookup);
        Scratch {
            batch: pb,
            lookup,
            verify,
            hidden: verify * s.emb,
            logits: verify * s.vocab,
            x: pb * s.emb,
            gate: pb * s.heads,
            query: pb * q,
            kv: pb * s.kv,
            conv: pb * s.conv,
            delta: pb * s.delta,
            delta_heads: pb * s.delta_heads,
            ff: pb * s.ff,
            ple: pb * ple,
            router: pb * s.experts,
            ids: pb * s.used,
            routed: pb * s.used * s.emb,
            groups: s.experts * (pb + 1),
            deep,
            images: pb * deep,
        }
    }
}

impl Tail {
    pub fn plan(&self, rows: usize, first: usize, layers: usize) -> (LastFfn, Option<usize>) {
        let mut split = vk_split_layer(layers).unwrap_or(0);
        #[cfg(feature = "blood")]
        let live = crate::blood::checked(unsafe { raptor_vk_tail(rows, self, first, layers, &mut split) });
        #[cfg(not(feature = "blood"))]
        let live = {
            if !(rows == 1 && self.batched && split > first && split < layers) {
                split = 0;
            }
            if self.collect || rows < 2 || self.batched {
                rows
            } else {
                usize::from(self.output)
            }
        };
        let ffn = if live == rows {
            LastFfn::All
        } else if live == 1 {
            LastFfn::LastRow
        } else {
            LastFfn::Skip
        };
        (ffn, (split > 0).then_some(split))
    }
}

#[cfg(all(test, feature = "blood"))]
#[test]
fn activation_sizes_match_original_dense_and_moe_plans() {
    for flags in 0..16 {
        for free in [0, 384 << 20, 800 << 20, 2u64 << 30, 16u64 << 30] {
            let moe = flags & 1 != 0;
            let mut s = Shape {
                emb: 4096,
                heads: 32,
                dim: 128,
                kv: 1024,
                ff: 8192,
                vocab: 202048,
                experts: if moe { 128 } else { 0 },
                used: if moe { 8 } else { 0 },
                conv: 3072,
                delta: 128,
                delta_heads: 32,
                layers: 52,
                ple: 256,
                deep: 3,
                verify: 4,
                lookup: if moe { 0 } else { 16 },
                ring: if flags & 2 != 0 { 512 } else { 2048 },
                free,
                margin: PREFILL_BATCH_MARGIN,
                normal: PREFILL_BATCH,
                tight: PREFILL_BATCH_TIGHT,
                maximum: PREFILL_BATCH_MOE,
                measured: moe,
                ample: flags & 4 != 0,
                integrated: flags & 8 != 0,
            };
            assert_eq!(s.plan().unwrap(), s.reference());
            s.vocab = usize::MAX;
            assert!(s.plan().is_err());
        }
    }
}
