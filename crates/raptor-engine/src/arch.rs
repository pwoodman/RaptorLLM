//! Descriptor cache for native GGUF graph builders. Blood resolves each
//! supported key once. The cache owns no model data or user-provided strings.
use std::sync::LazyLock;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MoeStyle {
    None,
    Softmax,
    SoftmaxOptional,
    SigmoidShared,
    Gemma4Optional,
    Custom,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AttnGateStyle {
    None,
    InterleavedQ,
    HeadScalar,
    ElemProj,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LayerLayout {
    UniformAttn,
    PeriodicSwa,
    Gemma4,
    ShortConvHybrid,
    DeltaNetHybrid,
}

/// A resolved graph contract. These fields are consumed by the existing
/// tensor binders, device placement, media adapters and generic executors.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ArchSpec {
    pub name: &'static str,
    pub layout: LayerLayout,
    pub attn_gate: AttnGateStyle,
    pub moe: MoeStyle,
    pub custom_exec: bool,
    pub looped: bool,
    pub batched_decode: bool,
    pub supports_mtp_drafter: bool,
    pub max_head_dim: usize,
    pub default_cpu_moe: usize,
    pub moe_vram_reserve_mb: u64,
    pub hip_supported: bool,
    pub hip_spills_experts: bool,

    pub rope_mode: u32,
    pub use_rope_factors: bool,
    pub use_rope_mscale: bool,
    pub use_rope_sections: bool,
    pub allows_custom_rope_scaling: bool,
    pub nope_global: bool,
    pub image_linear_positions: bool,
    pub image_pad_token: &'static str,
    pub audio_pad_token: Option<&'static str>,

    pub act_gelu: bool,
    pub gelu_erf: bool,
    pub swiglu_oai: bool,
    pub scale_embd_sqrt: bool,
    pub embd_rms_norm: bool,
    pub logit_scale: bool,
    pub router_bias_on_logit: bool,
    pub pre_norms: bool,
    pub may_have_post_norms: bool,
    pub post_norm_eps: f32,
    pub qk_norm_full_proj: bool,
    pub v_norm_unweighted: bool,
    pub ffn_norm_suffix: &'static str,
}

// Keep names static for the public Rust API and diagnostic ordering. Do not
// infer compatibility from a prefix or the model filename.
const NAMES: [&str; 40] = [
    "llama",
    "phi3",
    "olmo2",
    "gemma2",
    "qwen2",
    "qwen3",
    "qwen3moe",
    "gemma3",
    "gemma4",
    "diffusion-gemma",
    "qwen3vl",
    "lfm2",
    "lfm2moe",
    "lfm3",
    "spark2_5",
    "qwen35",
    "sensenova_loop",
    "qwen35moe",
    "qwen4exp",
    "xing4_0",
    "deepseek2",
    "inkling2_loop",
    "nanbeige",
    "minicpm5_moe",
    "glm4",
    "glm4moe",
    "mistral3",
    "dream",
    "nemochonk",
    "bienenelfe1",
    "flint",
    "aion",
    "muse-glimmer",
    "dory2",
    "zaya1",
    "gigachat4",
    "raon1",
    "nemotron_h",
    "nemotron_h_moe",
    "gpt-oss",
];

pub static ARCH_SPECS: LazyLock<[ArchSpec; NAMES.len()]> = LazyLock::new(|| NAMES.map(|name| network(name).bind(name)));

pub fn supported_arch_list() -> String {
    NAMES.join(", ")
}

pub fn arch_spec(arch: &str) -> Option<&'static ArchSpec> {
    let index = NAMES.iter().position(|&key| key == arch)?;
    Some(&ARCH_SPECS[index])
}

// Scalar output only. No pointer, enum representation or ownership crosses
// the boundary. See blood/architecture.blood for layout and router tags.
#[repr(C)]
#[derive(Debug, Default, Eq, PartialEq)]
struct Network {
    reserve_mib: u32,
    host_layers: u8,
    graph: u8,
    router: u8,
    gate: u8,
    media: u8,
    activation: u8,
    hip: bool,
    spill: bool,
    dedicated: bool,
    adjacent: bool,
    frequencies: bool,
    sections: bool,
    custom_scale: bool,
    no_global_position: bool,
    magnitude: bool,
    sandwich: bool,
    post_only: bool,
    post_attention: bool,
    repeat_blocks: bool,
    bias_first: bool,
    mtp: bool,
}

#[cfg(feature = "blood")]
fn network(name: &str) -> Network {
    unsafe extern "C" {
        fn raptor_network(key: *const u8, len: usize, out: *mut Network) -> bool;
    }
    let mut result = Network::default();
    let ok = raptor_blood::checked(unsafe { raptor_network(name.as_ptr(), name.len(), &mut result) });
    assert!(ok, "Unregistered architecture {name} in native Blood library");
    result
}

impl Network {
    fn bind(self, name: &'static str) -> ArchSpec {
        use LayerLayout::*;
        let layout = [UniformAttn, PeriodicSwa, Gemma4, ShortConvHybrid, DeltaNetHybrid][self.graph as usize];
        let moe = [
            MoeStyle::None,
            MoeStyle::Softmax,
            MoeStyle::SoftmaxOptional,
            MoeStyle::SigmoidShared,
            MoeStyle::Gemma4Optional,
            MoeStyle::Custom,
        ][self.router as usize];
        let attn_gate = [
            AttnGateStyle::None,
            AttnGateStyle::InterleavedQ,
            AttnGateStyle::HeadScalar,
            AttnGateStyle::ElemProj,
        ][self.gate as usize];
        let image_pad_token = ["<|image_pad|>", "<image_soft_token>", "<|image|>", "<|patch|>"][self.media as usize];
        let shared_kv = layout == Gemma4;
        let patch = self.media == 3;
        ArchSpec {
            name,
            layout,
            moe,
            attn_gate,
            custom_exec: self.dedicated,
            looped: self.repeat_blocks,
            batched_decode: shared_kv,
            supports_mtp_drafter: self.mtp,
            max_head_dim: if shared_kv { 512 } else { 256 },
            default_cpu_moe: usize::from(self.host_layers),
            moe_vram_reserve_mb: u64::from(self.reserve_mib),
            hip_supported: self.hip,
            hip_spills_experts: self.spill,
            rope_mode: u32::from(!self.adjacent),
            use_rope_factors: self.frequencies,
            use_rope_mscale: self.magnitude,
            use_rope_sections: self.sections,
            allows_custom_rope_scaling: self.custom_scale,
            nope_global: self.no_global_position,
            image_linear_positions: self.media != 0,
            image_pad_token,
            audio_pad_token: (self.media == 2).then_some("<|audio|>"),
            act_gelu: matches!(self.activation, 1 | 2),
            gelu_erf: self.activation == 2,
            swiglu_oai: self.activation == 3,
            scale_embd_sqrt: self.activation == 1,
            embd_rms_norm: patch,
            logit_scale: patch,
            router_bias_on_logit: self.bias_first,
            pre_norms: !self.post_only,
            may_have_post_norms: self.post_only || self.sandwich,
            post_norm_eps: if patch { 1e-8 } else { 0.0 },
            qk_norm_full_proj: self.post_only,
            v_norm_unweighted: shared_kv,
            ffn_norm_suffix: if self.post_attention {
                "post_attention_norm.weight"
            } else {
                "ffn_norm.weight"
            },
        }
    }
}

// Portable cross-builds cannot execute the native Blood build script. Keep
// their contract testable against every resolved Blood profile.
#[cfg(not(feature = "blood"))]
use portable as network;

#[cfg(any(not(feature = "blood"), test))]
fn portable(key: &str) -> Network {
    Network {
        graph: match key {
            "gemma2" | "gemma3" | "spark2_5" | "bienenelfe1" | "flint" | "aion" | "muse-glimmer" | "gpt-oss" => 1,
            "gemma4" | "diffusion-gemma" => 2,
            "lfm2" | "lfm2moe" | "lfm3" => 3,
            "qwen35" | "sensenova_loop" | "qwen35moe" | "qwen4exp" => 4,
            _ => 0,
        },
        router: match key {
            "qwen3moe" | "qwen35moe" | "qwen4exp" | "gpt-oss" => 1,
            "mistral3" => 2,
            "lfm2moe" | "minicpm5_moe" | "glm4moe" | "bienenelfe1" | "flint" => 3,
            "gemma4" | "diffusion-gemma" => 4,
            "xing4_0" | "deepseek2" | "inkling2_loop" | "nemochonk" | "zaya1" | "gigachat4" | "raon1" | "nemotron_h" | "nemotron_h_moe" => {
                5
            }
            _ => 0,
        },
        gate: match key {
            "qwen35" | "sensenova_loop" | "qwen35moe" | "qwen4exp" => 1,
            "lfm3" | "spark2_5" => 2,
            "minicpm5_moe" | "muse-glimmer" => 3,
            _ => 0,
        },
        media: match key {
            "gemma3" => 1,
            "gemma4" => 2,
            "muse-glimmer" => 3,
            _ => 0,
        },
        activation: match key {
            "gemma2" | "gemma3" | "gemma4" | "diffusion-gemma" => 1,
            "spark2_5" => 2,
            "gpt-oss" => 3,
            _ => 0,
        },
        reserve_mib: match key {
            "lfm2moe" | "minicpm5_moe" | "bienenelfe1" | "flint" => 1024,
            "xing4_0" | "deepseek2" | "glm4moe" | "gpt-oss" => 1536,
            "qwen3moe" | "gemma4" | "diffusion-gemma" | "qwen35moe" | "mistral3" => 2048,
            "inkling2_loop" => 2560,
            _ => 0,
        },
        host_layers: if matches!(key, "xing4_0" | "deepseek2" | "inkling2_loop") {
            12
        } else {
            0
        },
        hip: !matches!(
            key,
            "diffusion-gemma"
                | "spark2_5"
                | "sensenova_loop"
                | "deepseek2"
                | "nemochonk"
                | "bienenelfe1"
                | "flint"
                | "aion"
                | "muse-glimmer"
                | "dory2"
                | "zaya1"
                | "gigachat4"
                | "raon1"
                | "nemotron_h"
                | "nemotron_h_moe"
        ),
        spill: matches!(
            key,
            "qwen3moe"
                | "lfm2moe"
                | "qwen35moe"
                | "qwen4exp"
                | "xing4_0"
                | "inkling2_loop"
                | "minicpm5_moe"
                | "glm4moe"
                | "mistral3"
                | "gpt-oss"
        ),
        dedicated: matches!(
            key,
            "qwen4exp"
                | "xing4_0"
                | "deepseek2"
                | "inkling2_loop"
                | "nemochonk"
                | "dory2"
                | "zaya1"
                | "gigachat4"
                | "raon1"
                | "nemotron_h"
                | "nemotron_h_moe"
        ),
        adjacent: matches!(key, "llama" | "nanbeige" | "glm4" | "mistral3" | "muse-glimmer"),
        frequencies: matches!(
            key,
            "phi3" | "gemma4" | "diffusion-gemma" | "lfm2" | "lfm2moe" | "lfm3" | "nanbeige" | "mistral3" | "dream"
        ),
        sections: matches!(key, "qwen3vl" | "qwen35moe" | "qwen4exp" | "glm4" | "glm4moe"),
        custom_scale: matches!(key, "xing4_0" | "deepseek2" | "inkling2_loop" | "nemochonk" | "gigachat4"),
        no_global_position: matches!(key, "bienenelfe1" | "flint" | "muse-glimmer"),
        magnitude: key == "phi3",
        sandwich: matches!(
            key,
            "gemma2" | "gemma3" | "gemma4" | "diffusion-gemma" | "lfm3" | "glm4" | "bienenelfe1" | "muse-glimmer"
        ),
        post_only: key == "olmo2",
        post_attention: matches!(key, "qwen35" | "sensenova_loop" | "qwen35moe" | "glm4moe" | "gpt-oss"),
        repeat_blocks: key == "nanbeige",
        bias_first: key == "bienenelfe1",
        mtp: matches!(key, "qwen35" | "sensenova_loop" | "qwen35moe"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn registered_profiles_are_exact_and_stable() {
        let mut seen = std::collections::HashSet::new();
        for &key in &NAMES {
            assert!(seen.insert(key));
            let plan = arch_spec(key).unwrap();
            assert_eq!(plan.name, key);
            assert_eq!(plan, &portable(key).bind(key), "{key}");
            assert!(std::ptr::eq(plan, arch_spec(key).unwrap()));
            assert!(!plan.hip_spills_experts || plan.hip_supported);
        }
        for name in ["", "llama\0", "QWEN4EXP", "llama3", "μ", " llama", "gemma4/"] {
            assert!(arch_spec(name).is_none());
        }
    }
}
