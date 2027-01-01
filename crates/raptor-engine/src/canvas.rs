//! Block diffusion (DiffusionGemma): instead of one token after another the model writes a canvas of tokens at once.
//!
//! A canvas starts as random tokens. Every step runs it through the model, where its tokens see the text before it and
//! each other, and gives each position a distribution. The surest positions keep a token drawn from theirs, the others
//! get a new random one, and the next step also sees what this one expected (self-conditioning). Once the best tokens
//! stop changing and the model is sure of them they are the text, which is then evaluated like a prompt for the next
//! canvas.

use raptor_gguf::{GgufFile, TensorInfo};

use crate::exec::EngineError;
#[cfg(not(feature = "blood"))]
use crate::sampler::splitmix64;

/// Tokens below this probability are left out of the expected embedding that self-conditioning reads, so at most
/// `1 / SOFT_MIN` count per position.
pub(crate) const SOFT_MIN: f32 = 1.0 / 2048.0;

#[derive(Debug, Clone)]
pub struct CanvasConfig {
    /// Tokens of a canvas.
    pub len: usize,
    pub max_steps: usize,
    /// The temperature falls from the second to the first over `max_steps`.
    pub t_min: f32,
    pub t_max: f32,
    /// Positions are kept, surest first, until their entropies add up to this.
    pub entropy_bound: f32,
    /// A canvas is done when its best tokens did not change for this many steps ...
    pub stability: usize,
    /// ... and the mean entropy is below this.
    pub confidence: f32,
    /// Output multiplier of each layer for the tokens of a canvas (`ModelConfig::layer_out_scale` is for the text).
    pub out_scale: Vec<f32>,
}

impl CanvasConfig {
    pub(crate) fn from_gguf(g: &GgufFile, n_layer: usize) -> Result<Self, EngineError> {
        let int = |k: &str, d: usize| g.get_u64(&format!("diffusion.{k}")).map_or(d, |v| v as usize);
        let real = |k: &str, d: f32| g.get_f64(&format!("diffusion.{k}")).map_or(d, |v| v as f32);
        let c = Self {
            len: int("canvas_length", 0),
            max_steps: int("eb_max_steps", 48),
            t_min: real("eb_t_min", 0.4),
            t_max: real("eb_t_max", 0.8),
            entropy_bound: real("eb_entropy_bound", 0.1),
            stability: int("eb_stability_threshold", 1),
            confidence: real("eb_confidence_threshold", 0.005),
            out_scale: (0..n_layer)
                .map(|i| scalar(g, &format!("blk.{i}.layer_output_scale.weight")))
                .collect(),
        };
        // Batches of 16 rows and more share the attention kernel that lets the tokens of a block see each other.
        let ok = (16..=256).contains(&c.len)
            && (1..=1024).contains(&c.max_steps)
            && c.t_min.is_finite()
            && c.t_max.is_finite()
            && c.t_min >= 0.05
            && c.t_max >= c.t_min
            && c.entropy_bound.is_finite()
            && c.confidence.is_finite();
        if ok {
            Ok(c)
        } else {
            Err(EngineError::Unsupported(format!(
                "canvas of {} tokens in {} steps at temperature {}..{}",
                c.len, c.max_steps, c.t_min, c.t_max
            )))
        }
    }
}

/// The FFN that self-conditioning reads the expected embeddings through: norm, gate, up, down.
pub(crate) fn self_conditioning(g: &GgufFile, n_embd: usize) -> Result<[&TensorInfo; 4], EngineError> {
    let names = ["pre_norm", "gate", "up", "down"];
    let [norm, gate, up, down] = names.map(|n| g.tensor(&format!("self_cond_{n}.weight")));
    let (Some(norm), Some(gate), Some(up), Some(down)) = (norm, gate, up, down) else {
        return Err(EngineError::Unsupported("canvas model without self_cond tensors".into()));
    };
    let ff = gate.n_rows();
    let shape = |t: &TensorInfo, k: usize, m: usize| t.n_cols() == k && t.n_rows() == m && raptor_cpu::gemv::supported(t.ty);
    let ok = norm.n_elems() == n_embd as u64
        && (1..=1 << 20).contains(&ff)
        && shape(gate, n_embd, ff)
        && shape(up, n_embd, ff)
        && shape(down, ff, n_embd);
    if ok {
        Ok([norm, gate, up, down])
    } else {
        Err(EngineError::Unsupported("self_cond tensors of unexpected shape or type".into()))
    }
}

/// A tensor of one value, 1 when the model has none.
pub(crate) fn scalar(g: &GgufFile, name: &str) -> f32 {
    g.tensor(name)
        .and_then(|t| g.try_tensor_to_f32(t).ok()?.first().copied())
        .unwrap_or(1.0)
}

/// One pass over a canvas (`Executor::denoise`).
pub struct CanvasStep<'a> {
    pub tokens: &'a [u32],
    /// Position of the first one, everything before it being evaluated.
    pub pos: usize,
    pub temp: f32,
    /// The first step of a canvas has no earlier one to condition on.
    pub first: bool,
    pub seed: u32,
}

/// What a step says about each position.
#[derive(Debug, Clone, Default)]
pub struct CanvasGuess {
    pub best: Vec<u32>,
    /// Drawn at the temperature of the step.
    pub drawn: Vec<u32>,
    pub entropy: Vec<f32>,
}

/// Per-request diffusion state. Native and portable builds consume exactly
/// one random word per position and one key per call, including initialization.
#[repr(C)]
struct Schedule {
    rng: u64,
    vocabulary: u32,
    key: u32,
    done: usize,
    stable: usize,
    steps: usize,
    required: usize,
    budget: f32,
    confidence: f32,
}

impl Schedule {
    fn advance(&mut self, tokens: &mut [u32], sampled: &[u32], entropy: &[f32], identical: bool) -> bool {
        assert_eq!(entropy.len(), sampled.len());
        assert!(entropy.is_empty() || tokens.len() == entropy.len());
        #[cfg(feature = "blood")]
        {
            unsafe extern "C" {
                fn raptor_diffuse(
                    state: &mut Schedule,
                    tokens: *mut u32,
                    n: usize,
                    sampled: *const u32,
                    k: usize,
                    entropy: *const f32,
                    h: usize,
                    same: bool,
                ) -> u32;
            }
            // SAFETY: All borrows end at return. Schedule matches the 64-bit Diffusion ABI.
            match raptor_blood::checked(unsafe {
                raptor_diffuse(
                    self,
                    tokens.as_mut_ptr(),
                    tokens.len(),
                    sampled.as_ptr(),
                    sampled.len(),
                    entropy.as_ptr(),
                    entropy.len(),
                    identical,
                )
            }) {
                1 => false,
                2 => true,
                _ => panic!("invalid diffusion dimensions"),
            }
        }
        #[cfg(not(feature = "blood"))]
        {
            let mut word = || splitmix64(&mut self.rng) >> 32;
            for t in tokens.iter_mut() {
                *t = ((word() * u64::from(self.vocabulary)) >> 32) as u32;
            }
            self.key = word() as u32;
            if entropy.is_empty() {
                return false;
            }
            let mut ranks: Vec<_> = entropy.iter().copied().enumerate().collect();
            ranks.sort_by(|a, b| a.1.total_cmp(&b.1));
            let mut spent = 0.;
            for (i, uncertainty) in ranks {
                if spent > f64::from(self.budget) {
                    break;
                }
                tokens[i] = sampled[i];
                spent += f64::from(uncertainty);
            }
            self.done += 1;
            self.stable = if identical { self.stable + 1 } else { 0 };
            self.done >= self.steps
                || (self.stable >= self.required && entropy.iter().sum::<f32>() / (entropy.len() as f32) < self.confidence)
        }
    }
}

pub(crate) struct Denoiser<'a> {
    config: &'a CanvasConfig,
    stream: &'a mut u64,
    schedule: Schedule,
    next: Vec<u32>,
    previous: Vec<u32>,
    pub steps: usize,
}

impl<'a> Denoiser<'a> {
    pub fn new(config: &'a CanvasConfig, n_vocab: usize, stream: &'a mut u64) -> Self {
        let mut schedule = Schedule {
            rng: *stream,
            vocabulary: n_vocab as u32,
            key: 0,
            done: 0,
            stable: 0,
            steps: config.max_steps,
            required: config.stability,
            budget: config.entropy_bound,
            confidence: config.confidence,
        };
        let mut next = vec![0; config.len];
        schedule.advance(&mut next, &[], &[], false);
        *stream = schedule.rng;
        Self {
            config,
            stream,
            schedule,
            next,
            previous: Vec::new(),
            steps: 0,
        }
    }

    pub fn step(&self, pos: usize) -> CanvasStep<'_> {
        let cfg = self.config;
        let cooling = (cfg.max_steps - self.steps) as f32 / cfg.max_steps as f32;
        CanvasStep {
            tokens: &self.next,
            pos,
            first: self.steps == 0,
            seed: self.schedule.key,
            temp: cfg.t_min + (cfg.t_max - cfg.t_min) * cooling,
        }
    }

    pub fn update(&mut self, guess: CanvasGuess) -> Option<Vec<u32>> {
        assert_eq!(guess.drawn.len(), self.next.len());
        let finished = self
            .schedule
            .advance(&mut self.next, &guess.drawn, &guess.entropy, guess.best == self.previous);
        *self.stream = self.schedule.rng;
        self.steps = self.schedule.done;
        if finished {
            Some(guess.best)
        } else {
            self.previous = guess.best;
            None
        }
    }
}

/// Produces one self-conditioning row and its sampled and modal IDs.
pub(crate) fn sample_row(logits: &mut [f32], step: &CanvasStep, row: usize) -> (u32, u32, f32) {
    let counter = step.seed.wrapping_add(row as u32);
    let inverse = step.temp.recip();
    #[cfg(feature = "blood")]
    {
        unsafe extern "C" {
            fn raptor_diffusion_row(scores: *mut f32, n: usize, inverse: f32, counter: u32, ids: *mut u32, count: usize) -> f32;
        }
        let mut ids = [0u32; 2];
        // SAFETY: Both exclusive slices live for this call and do not overlap.
        let entropy = raptor_blood::checked(unsafe {
            raptor_diffusion_row(logits.as_mut_ptr(), logits.len(), inverse, counter, ids.as_mut_ptr(), ids.len())
        });
        (ids[0], ids[1], entropy)
    }
    #[cfg(not(feature = "blood"))]
    portable_row(logits, inverse, counter)
}

#[cfg(not(feature = "blood"))]
fn portable_row(values: &mut [f32], inverse: f32, counter: u32) -> (u32, u32, f32) {
    // PCG RXS-M-XS as specified by the canvas shader random stream.
    fn word(v: u32) -> u32 {
        let lcg = v.wrapping_mul(747796405).wrapping_add(2891336453);
        let product = (lcg ^ (lcg >> (4 + (lcg >> 28)))).wrapping_mul(277803737);
        product ^ (product >> 22)
    }
    let salt = word(counter);
    let mut modal = (0, f32::NEG_INFINITY);
    for (i, value) in values.iter_mut().enumerate() {
        *value *= inverse;
        if *value > modal.1 {
            modal = (i as u32, *value);
        }
    }
    let mut race = (modal.0, f32::NEG_INFINITY);
    let mut sum = 0.0f64;
    let mut moment = 0.0f64;
    for (i, value) in values.iter_mut().enumerate() {
        let delta = *value - modal.1;
        *value = delta.exp();
        if *value > 0.0 {
            sum += f64::from(*value);
            moment += f64::from(delta * *value);
        }
        if delta + 16.7 >= race.1 {
            let u = ((word(salt ^ i as u32) >> 9) as f32 + 0.5) / 8388608.0;
            let score = delta - (-u.ln()).ln();
            if score > race.1 {
                race = (i as u32, score);
            }
        }
    }
    if sum == 0.0 {
        return (modal.0, race.0, 0.0);
    }
    let factor = sum.recip() as f32;
    for x in values {
        *x *= factor;
    }
    (modal.0, race.0, (sum.ln() - moment / sum).max(0.0) as f32)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn config() -> CanvasConfig {
        CanvasConfig {
            len: 16,
            max_steps: 8,
            t_min: 0.4,
            t_max: 0.8,
            entropy_bound: 0.1,
            stability: 1,
            confidence: 0.005,
            out_scale: Vec::new(),
        }
    }

    #[test]
    fn sure_canvas_stops_and_unsure_positions_get_new_tokens() {
        let c = config();
        let mut rng = 1;
        let mut d = Denoiser::new(&c, 1000, &mut rng);
        assert_eq!(d.step(5).temp, 0.8);
        let guess = |entropy: f32| CanvasGuess {
            best: vec![7; 16],
            drawn: vec![8; 16],
            entropy: (0..16).map(|i| if i < 4 { 0.0 } else { entropy }).collect(),
        };
        assert!(d.update(guess(3.0)).is_none());
        // Four free ones and the one that crosses the bound.
        assert_eq!(d.step(5).tokens.iter().filter(|&&t| t == 8).count(), 5);
        assert!(!d.step(5).first);
        assert!(d.update(guess(3.0)).is_none(), "stable but unsure");
        assert_eq!(d.update(guess(0.0)), Some(vec![7; 16]));
        assert_eq!(d.steps, 3);
    }

    #[test]
    fn unsure_canvas_ends_after_the_last_step() {
        let c = config();
        let mut rng = 1;
        let mut d = Denoiser::new(&c, 1000, &mut rng);
        let guess = CanvasGuess {
            best: vec![7; 16],
            drawn: vec![8; 16],
            entropy: vec![2.0; 16],
        };
        let n = (1..20).find(|_| d.update(guess.clone()).is_some());
        assert_eq!(n, Some(8));
    }

    #[test]
    fn drawn_tokens_follow_the_distribution() {
        let step = CanvasStep {
            tokens: &[],
            pos: 0,
            temp: 0.5,
            first: true,
            seed: 9,
        };
        let (mut hits, n) = ([0usize; 3], 20_000);
        for row in 0..n {
            // At temperature 0.5: 0.6, 0.3, 0.1.
            let mut l = [0.6f32, 0.3, 0.1].map(|p| p.ln() * 0.5);
            let (best, drawn, h) = sample_row(&mut l, &step, row);
            assert_eq!(best, 0);
            assert!((h - 0.8979).abs() < 1e-3 && (l[1] - 0.3).abs() < 1e-5);
            hits[drawn as usize] += 1;
        }
        for (h, p) in hits.iter().zip([0.6, 0.3, 0.1]) {
            assert!((*h as f64 / n as f64 - p).abs() < 0.015, "{hits:?}");
        }
    }
}
