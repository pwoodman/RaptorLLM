//! Value-only interface to the Blood configuration planner. No GGUF pointers
//! are retained across calls. Each graph walk has independent writer cursors.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(C)]
pub(super) struct ModelGrid {
    pub(super) tensors: usize,
    pub(super) blocks: usize,
    pub(super) draft: usize,
    pub(super) repeats: usize,
    pub(super) physical: usize,
    pub(super) layers: usize,
    pub(super) width: usize,
    pub(super) heads: usize,
    pub(super) dim: usize,
    pub(super) keys: usize,
    pub(super) rotary: usize,
    pub(super) local_dim: usize,
    pub(super) local_rot: usize,
    pub(super) window: usize,
    pub(super) period: usize,
    pub(super) pattern_len: usize,
    pub(super) shared: usize,
    pub(super) interval: usize,
    pub(super) slots: usize,
    pub(super) widest: usize,
    pub(super) last_local: usize,
    pub(super) last_global: usize,
    pub(super) keys_local: usize,
    pub(super) keys_global: usize,
    pub(super) layout: u8,
    pub(super) gate: u8,
    pub(super) looped: bool,
    pub(super) custom: bool,
    pub(super) explicit_dim: bool,
    pub(super) explicit_keys: bool,
    pub(super) explicit_rot: bool,
    pub(super) explicit_local_rot: bool,
    pub(super) explicit_period: bool,
    pub(super) global_nope: bool,
    pub(super) factors: bool,
    pub(super) has_freqs: bool,
    pub(super) yarn: bool,
    pub(super) linear: bool,
    pub(super) hybrid: bool,
    pub(super) gemma_base: bool,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(C)]
pub(super) struct ModelStep {
    pub(super) index: usize,
    pub(super) local_keys: usize,
    pub(super) q_rows: usize,
    pub(super) k_rows: usize,
    pub(super) heads: usize,
    pub(super) keys: usize,
    pub(super) dim: usize,
    pub(super) rotary: usize,
    pub(super) slot: usize,
    pub(super) window: usize,
    pub(super) pattern: u8,
    pub(super) recurrent: u8,
    pub(super) kind: u8,
    pub(super) key_tensor: bool,
    pub(super) gate_tensor: bool,
    pub(super) norm_tensor: bool,
    pub(super) local: bool,
    pub(super) writer: bool,
    pub(super) norm: bool,
    pub(super) factors: bool,
    pub(super) interleaved: bool,
    pub(super) scalar_gate: bool,
    pub(super) vector_gate: bool,
}

pub(super) fn expert_width(count: usize, active: usize, columns: usize, shared: bool, joint: bool) -> usize {
    #[cfg(feature = "blood")]
    {
        unsafe extern "C" {
            fn raptor_expert_width(count: usize, active: usize, columns: usize, router: u8) -> usize;
        }
        // Network.router tags for sigmoid/shared, joint gate/up and softmax.
        let router = if shared {
            3
        } else if joint {
            4
        } else {
            1
        };
        raptor_blood::checked(unsafe { raptor_expert_width(count, active, columns, router) })
    }
    #[cfg(not(feature = "blood"))]
    {
        let capacity = if shared { 512 } else { 256 };
        if active > count || count > capacity {
            return 0;
        }
        active
            .checked_mul(columns)
            .filter(|&v| !joint || v <= usize::MAX / 2)
            .unwrap_or_default()
    }
}

#[cfg(feature = "blood")]
const _: () = {
    assert!(std::mem::size_of::<ModelGrid>() == 208);
    assert!(std::mem::size_of::<ModelStep>() == 96);
};

#[cfg(feature = "blood")]
impl ModelGrid {
    pub(super) fn prepare(&mut self, name: &str) -> u32 {
        unsafe extern "C" {
            fn raptor_prepare_grid(name: *const u8, len: usize, grid: *mut ModelGrid) -> u32;
        }
        raptor_blood::checked(unsafe { raptor_prepare_grid(name.as_ptr(), name.len(), self) })
    }
    pub(super) fn next_layer(&mut self, step: &mut ModelStep) -> u32 {
        unsafe extern "C" {
            fn raptor_grid_step(grid: *mut ModelGrid, step: *mut ModelStep) -> u32;
        }
        raptor_blood::checked(unsafe { raptor_grid_step(self, step) })
    }
}

// Portable builds have no dynamic runtime. Use the same state representation
// and keep this path available in tests for differential checks.
#[cfg(any(test, not(feature = "blood")))]
impl ModelGrid {
    #[cfg(not(feature = "blood"))]
    pub(super) fn prepare(&mut self, name: &str) -> u32 {
        self.portable_prepare(name)
    }
    #[cfg(not(feature = "blood"))]
    pub(super) fn next_layer(&mut self, step: &mut ModelStep) -> u32 {
        self.portable_step(step)
    }

    fn portable_prepare(&mut self, name: &str) -> u32 {
        if self.blocks > self.tensors {
            return 1;
        }
        if self.heads == 0 || self.width == 0 {
            return 2;
        }
        self.physical = self.blocks.saturating_sub(self.draft);
        self.repeats = if self.looped { self.repeats.max(1) } else { 1 };
        self.layers = self.physical.saturating_mul(self.repeats);
        if self.layers > 65536 {
            return 3;
        }
        if !self.explicit_dim {
            self.dim = self.width / self.heads;
        }
        if !self.explicit_keys {
            self.keys = self.heads;
        }
        if !self.explicit_rot {
            self.rotary = self.dim;
        }
        if !self.explicit_local_rot {
            self.local_rot = if self.layout == 2 { self.local_dim } else { self.rotary };
        }
        self.gemma_base = self.layout == 2 || (self.layout == 1 && name.starts_with("gemma"));
        self.hybrid = self.layout == 0 && self.custom;
        self.slots = 0;
        self.widest = if self.layout <= 1 { self.keys } else { 0 };
        self.last_local = 0;
        self.last_global = 0;
        self.interval = self.interval.max(1);
        match self.layout {
            1 => {
                self.period = match name {
                    "gemma2" if self.layers == 46 => return 4,
                    "gemma2" => 2,
                    _ if self.explicit_period => self.period,
                    "gpt-oss" => 2,
                    _ => 6,
                };
                if self.period == 0 || self.window == 0 {
                    return 5;
                }
            }
            2 if self.window == 0 || self.layers.saturating_sub(self.shared) < 2 || self.pattern_len < self.layers => return 6,
            _ => {}
        }
        0
    }

    fn portable_step(&mut self, s: &mut ModelStep) -> u32 {
        if s.index >= self.layers || self.layout > 4 {
            return 7;
        }
        s.kind = match self.layout {
            3 if s.local_keys == 0 => 1,
            4 if s.recurrent == 1 || (s.recurrent == 2 && !(s.index + 1).is_multiple_of(self.interval)) => 2,
            _ => 0,
        };
        if s.kind != 0 {
            self.hybrid = true;
            return 0;
        }
        s.local = match self.layout {
            1 if self.pattern_len < self.layers => !(s.index + 1).is_multiple_of(self.period),
            1..=3 => s.pattern == 1,
            _ => false,
        };
        s.window = if self.layout == 0 || s.local { self.window } else { 0 };
        s.norm = matches!(self.layout, 2 | 4) || s.norm_tensor;
        s.interleaved = self.layout == 4 && self.gate == 1;
        s.scalar_gate = matches!(self.layout, 1 | 3) && self.gate == 2 && s.gate_tensor;
        s.vector_gate = self.layout <= 1 && self.gate == 3 && s.gate_tensor;
        s.factors = match self.layout {
            1 => self.yarn || (!s.local && self.linear),
            4 => self.yarn,
            _ => !s.local && self.has_freqs && (self.factors || (self.layout == 0 && self.yarn)),
        };
        s.dim = if self.layout == 2 && s.local { self.local_dim } else { self.dim };
        s.rotary = match (self.layout, s.local) {
            (1 | 2, true) => self.local_rot,
            (1, false) if self.global_nope => 0,
            _ => self.rotary,
        }
        .min(s.dim);
        s.heads = self.heads;
        s.keys = if self.layout == 3 { s.local_keys } else { self.keys };
        s.writer = self.layout != 2 || s.index < self.layers.saturating_sub(self.shared);
        s.slot = self.slots;
        if self.layout == 2 {
            if s.dim == 0 {
                return 8;
            }
            s.heads = s.q_rows / s.dim;
            let (last, keys) = if s.local {
                (&mut self.last_local, &mut self.keys_local)
            } else {
                (&mut self.last_global, &mut self.keys_global)
            };
            if s.writer {
                if s.key_tensor {
                    s.keys = s.k_rows / s.dim;
                }
                *last = self.slots + 1;
                *keys = s.keys;
            } else {
                let Some(index) = last.checked_sub(1) else { return 9 };
                s.slot = index;
                s.keys = *keys;
            }
        }
        self.slots += usize::from(s.writer);
        self.widest = self.widest.max(s.keys);
        0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn grid(layout: u8) -> ModelGrid {
        ModelGrid {
            tensors: 80,
            blocks: 10,
            heads: 4,
            width: 128,
            layout,
            local_dim: 16,
            window: 8,
            interval: 4,
            ..Default::default()
        }
    }

    #[test]
    fn router_limits_and_scratch_products() {
        assert_eq!(expert_width(512, 8, 512, true, false), 4096);
        assert_eq!(expert_width(512, 8, 512, false, false), 0);
        assert_eq!(expert_width(256, 256, 32, false, true), 8192);
        assert_eq!(expert_width(1, 1, usize::MAX, false, true), 0);
        assert_eq!(expert_width(2, 2, usize::MAX, true, false), 0);
        assert_eq!(expert_width(2, 0, 32, true, false), 0);
    }

    #[test]
    fn bounded_trunks_and_unsupported_layouts() {
        let mut p = grid(0);
        p.draft = 2;
        p.looped = true;
        p.repeats = 8192;
        assert_eq!(p.prepare("nanbeige"), 0);
        assert_eq!((p.physical, p.layers, p.dim), (8, 65536, 32));
        p.repeats = usize::MAX;
        assert_eq!(p.prepare("nanbeige"), 3);
        p.heads = 0;
        assert_eq!(p.prepare("llama"), 2);
        let mut p = grid(1);
        p.blocks = 46;
        assert_eq!(p.prepare("gemma2"), 4);
        p.blocks = 4;
        p.explicit_period = true;
        assert_eq!(p.prepare("muse-glimmer"), 5);
        assert_eq!(p.prepare("gemma2"), 0);
        assert_eq!(p.period, 2);
    }

    #[test]
    fn missing_writer_and_zero_width_fail_before_binding() {
        let mut p = grid(2);
        p.pattern_len = 10;
        p.shared = 2;
        assert_eq!(p.prepare("gemma4"), 0);
        let mut s = ModelStep {
            index: 8,
            pattern: 1,
            ..Default::default()
        };
        assert_eq!(p.next_layer(&mut s), 9);
        p.local_dim = 0;
        assert_eq!(p.next_layer(&mut s), 8);
    }

    #[test]
    fn compare_graph_transitions() {
        for (layout, name) in [
            (0, "llama"),
            (1, "gemma2"),
            (1, "gpt-oss"),
            (1, "muse-glimmer"),
            (2, "gemma4"),
            (3, "lfm2"),
            (4, "qwen35"),
        ] {
            for seed in 0..128usize {
                let mut p = grid(layout);
                p.pattern_len = if layout == 2 || seed & 1 != 0 { 10 } else { 0 };
                p.shared = seed % 7;
                p.global_nope = seed & 2 != 0;
                p.yarn = seed & 4 != 0;
                p.has_freqs = p.yarn || seed & 8 != 0;
                p.factors = seed & 16 != 0;
                p.linear = seed & 32 != 0;
                p.gate = (seed % 4) as u8;
                p.rotary = 64;
                p.explicit_rot = true;
                let mut reference = p;
                assert_eq!(p.prepare(name), reference.portable_prepare(name));
                assert_eq!(p, reference);
                for index in 0..10 {
                    let mut s = ModelStep {
                        index,
                        pattern: ((seed + index) % 2) as u8,
                        recurrent: ((seed + index) % 3) as u8,
                        norm_tensor: seed & 64 != 0,
                        gate_tensor: true,
                        local_keys: index % 3,
                        q_rows: 128,
                        k_rows: 64,
                        key_tensor: true,
                        ..Default::default()
                    };
                    let mut expected = s;
                    assert_eq!(p.next_layer(&mut s), reference.portable_step(&mut expected));
                    assert_eq!((p, s), (reference, expected));
                    if s.kind == 0 {
                        assert!(s.rotary <= s.dim && s.slot < p.slots);
                    }
                }
            }
        }
    }
}
