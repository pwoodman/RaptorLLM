//! In-process official llama.cpp runtime. No subprocess, discovery on PATH or
//! silent backend fallback.
use super::*;
#[cfg(unix)]
use libloading::os::unix::{Library, RTLD_LOCAL, RTLD_NOW};
#[cfg(windows)]
use libloading::os::windows::Library;
use std::ffi::{c_char, c_void, CStr, CString};
use std::ptr::NonNull;
use std::sync::{Mutex, OnceLock};

const BATCH: usize = 256;
#[cfg(windows)]
const CPU_MODULE: &str = "ggml-cpu-haswell.dll";
#[cfg(windows)]
const VK_MODULE: &str = "ggml-vulkan.dll";
#[cfg(unix)]
const CPU_MODULE: &str = "libggml-cpu-haswell.so";
#[cfg(unix)]
const VK_MODULE: &str = "libggml-vulkan.so";
type Open = unsafe extern "C" fn(*const c_char, u32, u32, u32, i32, u32, *mut i32, *mut i32) -> *mut c_void;
type Close = unsafe extern "C" fn(*mut c_void);
type Decode = unsafe extern "C" fn(*mut c_void, *const u32, u32, u32, *mut f32, u32, *mut f32) -> i32;
type Hidden = unsafe extern "C" fn(*mut c_void, *mut f32, i32, u32) -> i32;
type Predict = unsafe extern "C" fn(*mut c_void, *const u32, u32, u32, *const f32, i32, *mut u32) -> i32;
type Rollback = unsafe extern "C" fn(*mut c_void, u32) -> i32;
type Device = unsafe extern "C" fn(u32) -> *const c_char;
type Register = unsafe extern "C" fn(*const c_char) -> i32;
type Stop = unsafe extern "C" fn(*const c_void) -> bool;
type Control = unsafe extern "C" fn(*mut c_void, Option<Stop>, *const c_void);
type Verify = unsafe extern "C" fn(*mut c_void, *const u32, u32, u32, *const *mut f32, u32) -> i32;

#[derive(Clone, Copy)]
struct Verifier {
    available: unsafe extern "C" fn(*mut c_void) -> i32,
    evaluate: Verify,
    trim: Rollback,
}

// The request allocation stays alive until both contexts have drained.
unsafe extern "C" fn stopped(data: *const c_void) -> bool {
    unsafe { &*data.cast::<RequestControl>() }.check().is_err()
}

struct Api {
    folder: PathBuf,
    device: Device,
    open: Open,
    close: Close,
    reset: Close,
    decode: Decode,
    hidden: Hidden,
    predict: Predict,
    rollback: Rollback,
    enable_vulkan: Option<Register>,
    control: Option<Control>,
    verifier: Option<Verifier>,
    _library: Library,
    #[cfg(windows)]
    _omp: Library,
}

fn failure(msg: impl std::fmt::Display) -> EngineError {
    EngineError::Backend(format!("official llama.cpp b13865: {msg}"))
}

fn path_c(path: &Path) -> Result<CString, EngineError> {
    CString::new(path.to_str().ok_or_else(|| failure("non-Unicode path"))?).map_err(failure)
}

impl Api {
    fn get(dir: &Path, backend: BackendKind) -> Result<&'static Self, EngineError> {
        // ggml registries outlive contexts. Pin the libraries for the lifetime
        // of this process and serialize initialization across API instances.
        static API: OnceLock<Result<Api, String>> = OnceLock::new();
        let api = API
            .get_or_init(|| Self::load(dir).map_err(|e| e.to_string()))
            .as_ref()
            .map_err(|e| EngineError::Backend(e.clone()))?;
        if api.folder != dir {
            return Err(failure("restart before switching runtime directories"));
        }
        match (backend, api.enable_vulkan) {
            (BackendKind::CpuAvx2, None) => return Err(failure("rebuild the runtime for CPU execution")),
            (BackendKind::Vulkan, Some(enable)) => {
                let path = path_c(&dir.join(VK_MODULE))?;
                if unsafe { enable(path.as_ptr()) } != 1386502 {
                    return Err(failure("Vulkan registration failed"));
                }
            }
            (BackendKind::Hip, _) => return Err(failure("unsupported backend")),
            _ => (),
        }
        Ok(api)
    }

    fn load(dir: &Path) -> Result<Self, EngineError> {
        if !is_x86_feature_detected!("avx2") || !is_x86_feature_detected!("fma") || !is_x86_feature_detected!("f16c") {
            return Err(failure("the supplied CPU module requires AVX2, FMA and F16C"));
        }
        let cpu = path_c(&dir.join(CPU_MODULE))?;
        unsafe {
            // LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_SYSTEM32.
            #[cfg(windows)]
            let omp = Library::load_with_flags(dir.join("libomp.dll"), 0x900).map_err(failure)?;
            #[cfg(windows)]
            let lib = Library::load_with_flags(dir.join("raptor-stock.dll"), 0x900).map_err(failure)?;
            // The adapter and its ELF dependencies carry an $ORIGIN runpath.
            #[cfg(unix)]
            let lib = Library::open(Some(dir.join("libraptor-stock.so")), RTLD_LOCAL | RTLD_NOW).map_err(failure)?;
            let device = *lib.get(b"stock_device\0").map_err(failure)?;
            let open = *lib.get(b"stock_open\0").map_err(failure)?;
            let close = *lib.get(b"stock_close\0").map_err(failure)?;
            let reset = *lib.get(b"stock_reset\0").map_err(failure)?;
            let decode = *lib.get(b"stock_decode\0").map_err(failure)?;
            let hidden = *lib.get(b"stock_hidden\0").map_err(failure)?;
            let predict = *lib.get(b"stock_predict\0").map_err(failure)?;
            let rollback = *lib.get(b"stock_rollback\0").map_err(failure)?;
            let verifier = match lib.get(b"stock_can_verify\0") {
                Ok(available) => Some(Verifier {
                    available: *available,
                    evaluate: *lib.get(b"stock_verify\0").map_err(failure)?,
                    trim: *lib.get(b"stock_trim\0").map_err(failure)?,
                }),
                Err(_) => None,
            };
            let (version, enable_vulkan, control) = match lib.get::<Register>(b"stock_init_cpu\0") {
                Ok(init) => {
                    let enable = *lib.get::<Register>(b"stock_enable_vulkan\0").map_err(failure)?;
                    let control = *lib.get::<Control>(b"stock_control\0").map_err(failure)?;
                    (init(cpu.as_ptr()), Some(enable), Some(control))
                }
                Err(_) => {
                    // The first b13865 adapter exposes only Vulkan initialization.
                    let vk = path_c(&dir.join(VK_MODULE))?;
                    let init = lib
                        .get::<unsafe extern "C" fn(*const c_char, *const c_char) -> i32>(b"stock_init\0")
                        .map_err(failure)?;
                    (init(cpu.as_ptr(), vk.as_ptr()), None, None)
                }
            };
            if version != 1386502 {
                return Err(failure(format!("initialization returned {version}")));
            }
            Ok(Self {
                folder: dir.to_owned(),
                device,
                open,
                close,
                reset,
                decode,
                hidden,
                predict,
                rollback,
                enable_vulkan,
                control,
                verifier,
                _library: lib,
                #[cfg(windows)]
                _omp: omp,
            })
        }
    }

    fn gpu(&self) -> Result<(u32, String), EngineError> {
        let target = crate::selected_gpu_device()
            .map_err(failure)?
            .ok_or_else(|| failure("no Vulkan GPU selected"))?;
        let mut matches = Vec::new();
        for i in 0..128 {
            let raw = unsafe { (self.device)(i) };
            if raw.is_null() {
                break;
            }
            let name = unsafe { CStr::from_ptr(raw) }.to_string_lossy();
            if name.eq_ignore_ascii_case(&target.name) {
                matches.push((i, name.into_owned()));
            }
        }
        if matches.len() != 1 {
            return Err(failure(format!("expected one Vulkan device matching {:?}", target.name)));
        }
        Ok(matches.pop().unwrap())
    }
}

pub(super) struct Stock {
    api: &'static Api,
    session: NonNull<c_void>,
    name: String,
    limit: usize,
    live: Vec<u32>,
    logits: Vec<f32>,
    hidden: Vec<f32>,
    rollback_to: Option<usize>,
    verifier: Option<Verifier>,
    allocation: Allocation,
    control: Option<Arc<RequestControl>>,
}

// The session has exactly one owner. All operations on it require &mut self.
unsafe impl Send for Stock {}
impl Drop for Stock {
    fn drop(&mut self) {
        unsafe { (self.api.close)(self.session.as_ptr()) }
    }
}

const SCRATCH: u64 = 1536 << 20;

#[derive(Clone, Copy)]
#[repr(C)]
struct Attention {
    heads: u64,
    key: u64,
    value: u64,
}

fn cache_bytes(ctx: usize, layers: &[Attention], index_key: u64, prediction: bool) -> Option<u64> {
    #[cfg(feature = "blood")]
    {
        unsafe extern "C" {
            fn raptor_stock_cache(context: u64, writers: *const Attention, len: usize, index_key: u64, prediction: bool) -> u64;
        }
        let bytes = crate::blood::checked(unsafe { raptor_stock_cache(ctx as u64, layers.as_ptr(), layers.len(), index_key, prediction) });
        (bytes != u64::MAX).then_some(bytes)
    }
    #[cfg(not(feature = "blood"))]
    {
        if layers.is_empty() || !(1..=i32::MAX as usize).contains(&ctx) {
            return None;
        }
        let mut row = 0u64;
        let extra = layers.last().filter(|_| prediction);
        for layer in layers.iter().chain(extra) {
            if layer.heads == 0 || layer.key == 0 || layer.value == 0 {
                return None;
            }
            let kv = layer.key.checked_add(layer.value)?.checked_mul(layer.heads)?;
            row = row.checked_add(kv)?.checked_add(index_key.checked_mul(2)?)?;
        }
        row.checked_mul(2)?.checked_mul(ctx.next_multiple_of(256) as u64)
    }
}

fn attention_cache(g: &GgufFile, cfg: &ModelConfig, ctx: usize, mtp: bool, planned: u64) -> Result<u64, EngineError> {
    use crate::config::LayerKind;
    // Custom latent or recurrent architectures can use a different cache
    // layout. Keep their model-specific estimate until verified separately.
    let qsa = cfg.arch == "qwen4exp";
    if cfg.spec().custom_exec && !qsa {
        return Ok(planned);
    }
    let mut writers = Vec::with_capacity(cfg.n_kv_layers);
    for layer in &cfg.layer_kinds {
        if let LayerKind::FullAttn {
            head_dim,
            n_head_kv,
            sliding_window,
            writes_kv: true,
            ..
        } = *layer
        {
            let key = head_dim as u64;
            let value = if sliding_window > 0 {
                g.arch_u64("attention.value_length_swa")
                    .or_else(|| g.arch_u64("attention.value_length").filter(|_| key == cfg.head_dim as u64))
            } else {
                g.arch_u64("attention.value_length")
            };
            writers.push(Attention {
                heads: n_head_kv as u64,
                key,
                value: value.unwrap_or(key),
            });
        }
    }
    if writers.is_empty() {
        return Ok(planned);
    }
    let index = if qsa {
        g.arch_u64("attention.indexer.key_length").unwrap_or(0)
    } else {
        0
    };
    let prediction = mtp && g.arch_u64("nextn_predict_layers") == Some(1);
    cache_bytes(ctx, &writers, index, prediction).ok_or_else(|| failure("invalid F16 attention cache geometry"))
}

fn placement(sizes: &[u64], total: u64, lazy: u64, free: u64, kv: u64) -> Option<(usize, u64)> {
    #[cfg(feature = "blood")]
    {
        unsafe extern "C" {
            fn raptor_stock_placement(
                sizes: *const u64,
                n: usize,
                total: u64,
                lazy: u64,
                free: u64,
                kv: u64,
                scratch: u64,
                resident: *mut u64,
            ) -> usize;
        }
        let mut resident = 0;
        let n = crate::blood::checked(unsafe {
            raptor_stock_placement(sizes.as_ptr(), sizes.len(), total, lazy, free, kv, SCRATCH, &mut resident)
        });
        (n <= sizes.len()).then_some((n, resident))
    }
    #[cfg(not(feature = "blood"))]
    {
        let budget = free.checked_sub(kv)?.checked_sub(SCRATCH)?;
        let working = total.checked_sub(lazy)?;
        let margin = if working > budget { (budget / 4).min(3 << 30) } else { 0 };
        let n = memory::expert_overflow(sizes, working, budget - margin, sizes.len());
        let resident = working.saturating_sub(sizes[..n].iter().sum());
        (resident <= budget).then_some((n, resident))
    }
}

fn host_prefix(g: &GgufFile, cfg: &ModelConfig, kv: u64, free: u64) -> Result<(usize, u64), EngineError> {
    // Leave room for context buffers and Vulkan workspaces. Only routed
    // expert matrices are eligible for host placement, never dense weights.
    let lazy = if cfg.arch == "qwen4exp" {
        g.tensor("per_layer_token_embd.weight").map_or(0, |t| t.n_bytes)
    } else {
        0
    };
    let mut sizes = vec![0u64; cfg.n_layer];
    for (i, size) in sizes.iter_mut().enumerate() {
        for part in ["gate", "up", "gate_up", "down"] {
            if let Some(t) = g.tensor(&format!("blk.{i}.ffn_{part}_exps.weight")) {
                *size = size.saturating_add(t.n_bytes);
            }
        }
    }
    placement(&sizes, g.file_len(), lazy, free, kv).ok_or_else(|| {
        failure(format!(
            "insufficient VRAM after expert placement (free {free}, KV {kv}, mapped {lazy}), reduce the context or use the native runtime"
        ))
    })
}

impl Stock {
    pub(super) fn open(
        dir: &Path,
        path: &Path,
        g: &GgufFile,
        cfg: &ModelConfig,
        ctx: usize,
        kv: u64,
        backend: BackendKind,
    ) -> Result<Box<dyn Executor>, EngineError> {
        static LOCK: Mutex<()> = Mutex::new(());
        let _guard = LOCK.lock().map_err(|_| failure("initialization interrupted"))?;
        let api = Api::get(dir, backend)?;
        let mtp = cfg.arch == "qwen4exp" && std::env::var_os("RAPTOR_DISABLE_MTP").is_none();
        let kv = attention_cache(g, cfg, ctx, mtp, kv)?;
        let (device, name, host, weights, gpu_layers) = match backend {
            BackendKind::Vulkan => {
                let (device, name) = api.gpu()?;
                let free = placement_free_vram(backend).ok_or_else(|| failure("missing GPU budget"))?;
                let (host, weights) = host_prefix(g, cfg, kv, free)?;
                let name = format!("vulkan (llama.cpp b13865, {name}, {host} host expert layers)");
                (device, name, host, weights, cfg.n_layer.saturating_sub(host))
            }
            BackendKind::CpuAvx2 => (u32::MAX, "cpu (llama.cpp b13865, AVX2)".to_owned(), 0, g.file_len(), 0),
            BackendKind::Hip => return Err(failure("unsupported backend")),
        };
        let file = path_c(path)?;
        let mut width = i32::from(mtp);
        let mut code = 0;
        let raw = unsafe {
            (api.open)(
                file.as_ptr(),
                device,
                ctx.try_into().map_err(failure)?,
                BATCH as u32,
                cfg.n_vocab.try_into().map_err(failure)?,
                host.try_into().map_err(failure)?,
                &mut width,
                &mut code,
            )
        };
        let session = NonNull::new(raw).ok_or_else(|| {
            failure(match code {
                2 => "model load failed",
                3 => "unsupported decoder or vocabulary mismatch",
                4 => "context creation failed",
                5 => "MTP head or recurrent rollback unavailable",
                _ => "invalid configuration",
            })
        })?;
        if width > 0 {
            eprintln!("raptor: official llama.cpp MTP head attached ({width} state values)");
        }
        // Only an explicit opt-in can change verification behavior. Check
        // the independent graph capabilities reported by llama.cpp as well.
        let verifier = api.verifier.filter(|v| {
            width == 0
                && !cfg.is_hybrid
                && std::env::var("RAPTOR_PROMPT_LOOKUP").as_deref() == Ok("1")
                && unsafe { (v.available)(session.as_ptr()) != 0 }
        });
        Ok(Box::new(Self {
            api,
            session,
            name,
            limit: ctx,
            live: Vec::new(),
            logits: vec![0.0; cfg.n_vocab],
            hidden: vec![0.; width as usize],
            rollback_to: None,
            verifier,
            allocation: Allocation {
                weights,
                kv,
                scratch: None,
                gpu_layers,
                total_layers: cfg.n_layer,
                estimated: true,
            },
            control: None,
        }))
    }

    fn hidden_rows(&mut self, n: usize) -> Result<Vec<Vec<f32>>, EngineError> {
        let width = self.hidden.len();
        if n == 0 || n > BATCH || width == 0 {
            return Err(failure("invalid MTP state dimensions"));
        }
        let mut rows = vec![0.; width * n];
        let rc = unsafe { (self.api.hidden)(self.session.as_ptr(), rows.as_mut_ptr(), width as i32, n as u32) };
        if rc != 0 {
            self.clear();
            return Err(failure("missing MTP state"));
        }
        self.hidden.copy_from_slice(&rows[(n - 1) * width..]);
        Ok(rows.chunks_exact(width).map(<[f32]>::to_vec).collect())
    }

    fn predict(&mut self, ids: &[u32], pos: usize, states: &[f32], pick: Option<&mut u32>) -> Result<(), EngineError> {
        self.check_control()?;
        let width = self.hidden.len();
        if width == 0
            || ids.is_empty()
            || ids.len() > BATCH
            || pos.saturating_add(ids.len()) > self.limit
            || states.len() != ids.len() * width
            || ids.iter().any(|&id| id as usize >= self.logits.len())
        {
            return Err(failure("invalid MTP input"));
        }
        let rc = unsafe {
            (self.api.predict)(
                self.session.as_ptr(),
                ids.as_ptr(),
                ids.len() as u32,
                pos as u32,
                states.as_ptr(),
                width as i32,
                pick.map_or(std::ptr::null_mut(), std::ptr::from_mut),
            )
        };
        if rc != 0 {
            self.check_control()?;
            return Err(failure(format!("MTP prediction failed ({rc})")));
        }
        self.check_control()
    }

    fn check_control(&self) -> Result<(), EngineError> {
        self.control.as_ref().map_or(Ok(()), |control| control.check())
    }

    fn collect(&mut self, ids: &[u32], pos: usize, pages: &[u32], tail: usize, logits: bool) -> Result<Vec<Vec<f32>>, EngineError> {
        // Preserve submission boundaries. Only the overlap with the warm-up
        // window needs host copies. Empty rows keep caller indices aligned.
        let mut rows = Vec::with_capacity(ids.len());
        for chunk in ids.chunks(BATCH) {
            let end = rows.len() + chunk.len();
            let out = Out {
                logits: logits && end == ids.len(),
                hidden: false,
            };
            self.forward_batch(chunk, pos + rows.len(), pages, out)?;
            let keep = tail_rows(ids.len(), tail, end, chunk.len());
            rows.resize_with(end - keep, Vec::new);
            if keep > 0 {
                self.check_control()?;
                rows.extend(self.hidden_rows(keep)?);
            }
        }
        Ok(rows)
    }

    fn clear(&mut self) {
        self.live.clear();
        self.rollback_to = None;
        unsafe { (self.api.reset)(self.session.as_ptr()) };
    }
}

impl Executor for Stock {
    fn allocation(&self) -> Option<Allocation> {
        Some(self.allocation)
    }
    fn name(&self) -> String {
        self.name.clone()
    }
    fn contiguous_kv(&self) -> bool {
        true
    }
    fn native_mtp(&self) -> bool {
        !self.hidden.is_empty()
    }
    fn max_verify_drafts(&self) -> usize {
        if self.verifier.is_some() {
            LOOKUP_MAX_DRAFTS_ADAPTIVE
        } else {
            usize::from(self.native_mtp())
        }
    }
    fn mtp_draft(&mut self, h: Option<&[f32]>, token: u32, pos: usize) -> Result<u32, EngineError> {
        let mut id = 0;
        self.predict(&[token], pos, h.ok_or_else(|| failure("one draft at a time"))?, Some(&mut id))?;
        Ok(id)
    }
    fn mtp_warm(&mut self, hs: &[Vec<f32>], ids: &[u32], pos: usize) -> Result<usize, EngineError> {
        if ids.len() != hs.len() || hs.iter().any(|h| h.len() != self.hidden.len()) {
            return Err(failure("MTP warmup mismatch"));
        }
        for (i, chunk) in ids.chunks(BATCH).enumerate() {
            let start = i * BATCH;
            self.predict(chunk, pos + start, &hs[start..start + chunk.len()].concat(), None)?;
        }
        Ok(ids.len())
    }
    fn forward_batch_collect_hiddens(&mut self, ids: &[u32], pos: usize, pages: &[u32], out: Out) -> Result<Vec<Vec<f32>>, EngineError> {
        self.collect(ids, pos, pages, ids.len(), out.logits)
    }
    fn forward_batch_collect_hiddens_tail(
        &mut self,
        ids: &[u32],
        pos: usize,
        pages: &[u32],
        tail: usize,
    ) -> Result<Vec<Vec<f32>>, EngineError> {
        self.collect(ids, pos, pages, tail, true)
    }
    fn forward_verify2(&mut self, ids: [u32; 2], pos: usize, _: &[u32]) -> Result<Option<([Vec<f32>; 2], [Vec<f32>; 2])>, EngineError> {
        self.check_control()?;
        if !self.native_mtp() {
            return Ok(None);
        }
        if pos != self.live.len() || pos.saturating_add(2) > self.limit {
            return Err(failure("invalid verification position"));
        }
        let mut first = vec![0.; self.logits.len()];
        let rc = unsafe {
            (self.api.decode)(
                self.session.as_ptr(),
                ids.as_ptr(),
                2,
                pos as u32,
                self.logits.as_mut_ptr(),
                self.logits.len() as u32,
                first.as_mut_ptr(),
            )
        };
        if rc != 0 {
            self.clear();
            self.check_control()?;
            return Err(failure(format!("verification failed ({rc})")));
        }
        let rows = self.hidden_rows(2)?.try_into().map_err(|_| failure("missing verification rows"))?;
        self.live.extend_from_slice(&ids);
        self.rollback_to = Some(pos + 1);
        Ok(Some(([first, self.logits.clone()], rows)))
    }
    fn forward_verify_logits(&mut self, ids: &[u32], pos: usize, _: &[u32]) -> Result<Option<(Vec<Vec<f32>>, Vec<Vec<f32>>)>, EngineError> {
        let Some(verify) = self.verifier else {
            return Ok(None);
        };
        self.check_control()?;
        if pos != self.live.len() || !(2..=1 + self.max_verify_drafts()).contains(&ids.len()) || pos.saturating_add(ids.len()) > self.limit
        {
            return Err(failure("invalid target verification range"));
        }
        let mut logits = vec![vec![0.; self.logits.len()]; ids.len()];
        let outputs: Vec<_> = logits.iter_mut().map(Vec::as_mut_ptr).collect();
        let rc = unsafe {
            (verify.evaluate)(
                self.session.as_ptr(),
                ids.as_ptr(),
                ids.len() as u32,
                pos as u32,
                outputs.as_ptr(),
                self.logits.len() as u32,
            )
        };
        if rc != 0 {
            self.clear();
            self.check_control()?;
            return Err(failure(format!("target verification failed ({rc})")));
        }
        self.live.extend_from_slice(ids);
        self.rollback_to = Some(pos + 1);
        // The generator indexes a hidden row for each target position, but
        // full-context text graphs without a prediction head need no state.
        Ok(Some((logits, vec![Vec::new(); ids.len()])))
    }
    fn forward_verify_argmax(&mut self, ids: &[u32], pos: usize, pages: &[u32]) -> Result<Option<(Vec<u32>, Vec<Vec<f32>>)>, EngineError> {
        use crate::sampler::{Sampler, SamplerParams};
        Ok(self.forward_verify_logits(ids, pos, pages)?.map(|(mut logits, states)| {
            let mut greedy = Sampler::new(SamplerParams::greedy());
            (logits.iter_mut().map(|row| greedy.sample(row)).collect(), states)
        }))
    }
    fn restore_recurrent(&mut self) -> Result<(), EngineError> {
        self.restore_recurrent_to(0)
    }
    fn restore_recurrent_to(&mut self, kept: usize) -> Result<(), EngineError> {
        let end = self.rollback_to.take().and_then(|start| start.checked_add(kept));
        let rollback = self.verifier.map_or(self.api.rollback, |v| v.trim);
        let Some(end) = end.filter(|&end| end < self.live.len()) else {
            self.clear();
            return Err(failure("invalid verification checkpoint"));
        };
        if unsafe { rollback(self.session.as_ptr(), end as u32) } != 0 {
            self.clear();
            return Err(failure("verification rollback failed"));
        }
        self.live.truncate(end);
        Ok(())
    }
    fn prefill_chunk_tokens(&self) -> usize {
        BATCH
    }
    fn has_interruptible_prefill(&self) -> bool {
        // Upstream's abort callback only polls during CPU work. Pure Vulkan
        // uses the shared bounded prefill planner instead.
        self.api.control.is_some() && self.allocation.gpu_layers < self.allocation.total_layers
    }
    fn set_request_control(&mut self, control: Option<RequestControl>) {
        let next = control.map(Arc::new);
        if let Some(bind) = self.api.control {
            let data = next.as_ref().map_or(std::ptr::null(), |r| Arc::as_ptr(r).cast());
            // stock_control drains the previous work before replacing the
            // pointer, so this allocation can be released after it returns.
            unsafe { bind(self.session.as_ptr(), next.as_ref().map(|_| stopped as Stop), data) };
        }
        self.control = next;
    }
    fn reset_recurrent(&mut self) -> Result<(), EngineError> {
        self.clear();
        Ok(())
    }
    fn invalidate_contiguous_turn(&mut self) {
        self.clear();
    }
    fn begin_contiguous_turn(&mut self, tokens: &[u32], _: &str) -> usize {
        let keep = prefix::resume_len(&self.live, None, tokens, tokens.len().saturating_sub(1));
        if keep == 0 {
            self.clear();
        }
        keep
    }
    fn forward(&mut self, token: u32, pos: usize, pages: &[u32], out: Out) -> Result<(), EngineError> {
        self.forward_batch(&[token], pos, pages, out)
    }
    fn forward_batch(&mut self, ids: &[u32], pos: usize, _: &[u32], out: Out) -> Result<(), EngineError> {
        if ids.is_empty() || pos != self.live.len() || pos.saturating_add(ids.len()) > self.limit {
            return Err(EngineError::Context(format!(
                "stock cursor {}, requested {pos}+{} of {}",
                self.live.len(),
                ids.len(),
                self.limit
            )));
        }
        self.rollback_to = None;
        for row in ids.chunks(BATCH) {
            self.check_control()?;
            let dst = if out.logits && self.live.len() + row.len() == pos + ids.len() {
                self.logits.as_mut_ptr()
            } else {
                std::ptr::null_mut()
            };
            let rc = unsafe {
                (self.api.decode)(
                    self.session.as_ptr(),
                    row.as_ptr(),
                    row.len() as u32,
                    self.live.len() as u32,
                    dst,
                    self.logits.len() as u32,
                    std::ptr::null_mut(),
                )
            };
            if rc != 0 {
                self.clear();
                self.check_control()?;
                return Err(failure(format!("decode returned {rc}")));
            }
            self.live.extend_from_slice(row);
        }
        if out.hidden {
            self.hidden_rows(1)?;
        }
        Ok(())
    }
    fn logits(&self) -> &[f32] {
        &self.logits
    }
    fn hidden(&self) -> &[f32] {
        &self.hidden
    }
}

fn tail_rows(total: usize, wanted: usize, end: usize, count: usize) -> usize {
    end.saturating_sub(total.saturating_sub(wanted)).min(count)
}

#[test]
fn warmup_copies_only_the_requested_suffix_across_split_submissions() {
    for total in [1, BATCH - 1, BATCH, BATCH + 1, 3 * BATCH + 11, 16_384] {
        for tail in [0, 1, BATCH - 1, BATCH, BATCH + 1, usize::MAX] {
            let mut copied = Vec::new();
            for start in (0..total).step_by(BATCH) {
                let end = total.min(start + BATCH);
                let count = tail_rows(total, tail, end, end - start);
                copied.extend(end - count..end);
            }
            assert!(copied.into_iter().eq(total.saturating_sub(tail)..total));
        }
    }
}

#[test]
fn f16_budget_matches_allocations_for_dense_and_indexed_attention() {
    let dense = Attention {
        heads: 2,
        key: 128,
        value: 128,
    };
    let indexed = Attention {
        heads: 2,
        key: 256,
        value: 256,
    };
    assert_eq!(cache_bytes(16384, &[dense; 52], 0, false), Some(832 << 20));
    assert_eq!(cache_bytes(16384, &[indexed; 10], 128, false), Some(400 << 20));
    assert_eq!(cache_bytes(16384, &[indexed; 10], 128, true), Some(440 << 20));
    assert_eq!(cache_bytes(257, &[dense], 0, false), Some(512 << 10));
    assert_eq!(cache_bytes(0, &[dense], 0, true), None);
    assert_eq!(cache_bytes(16384, &[indexed], u64::MAX, true), None);
}

#[test]
fn upstream_poll_observes_deadlines_and_shared_cancellation() {
    let req = RequestControl::default();
    let poll = |r: &RequestControl| unsafe { stopped(std::ptr::from_ref(r).cast()) };
    assert!(!poll(&req));
    req.clone().cancel();
    assert!(poll(&req));
    assert!(poll(&RequestControl::new(Some(Instant::now()))));
    assert!(!poll(&RequestControl::default()));
}

#[test]
#[ignore = "needs a trusted native RAPTOR_STOCK_DIR and RAPTOR_PROMPT_LOOKUP=1"]
fn synthetic_cpu_verification() {
    // Use only a freshly generated 1-layer decoder. The test runner sets
    // process-local opt-ins before starting this single test.
    assert!(std::env::var_os("RAPTOR_STOCK_DIR").is_some());
    assert_eq!(std::env::var("RAPTOR_PROMPT_LOOKUP").as_deref(), Ok("1"));
    let folder = std::env::temp_dir().join(format!("raptor-stock-test-{}", std::process::id()));
    std::fs::create_dir(&folder).unwrap();
    let path = folder.join("fixture.gguf");
    let probe = Path::new(env!("CARGO_MANIFEST_DIR")).join("stock/probe.py");
    assert!(std::process::Command::new(if cfg!(windows) { "python" } else { "python3" })
        .arg(probe)
        .arg("--fixture")
        .arg(&path)
        .status()
        .unwrap()
        .success());
    let opts = EngineOptions {
        backend: BackendKind::CpuAvx2,
        max_ctx: 256,
        kv_pages: 16,
    };
    let mut engine = NativeEngine::load_with_draft(&path, opts, DraftChoice::Off).unwrap();
    assert!(engine.backend_name().starts_with("cpu (llama.cpp"));
    assert_eq!(engine.verify_cap, LOOKUP_MAX_DRAFTS);
    let mut request = GenRequest {
        control: RequestControl::default(),
        prompt: "aaaaaaaaaaaaaaaa".into(),
        parse_special: false,
        max_tokens: 16,
        sampler: SamplerParams::greedy(),
        stop: vec![],
        json_mode: false,
        json_schema: None,
        logprobs: None,
        thinking: None,
        images: vec![],
        numbered_lookup_sources: vec![],
    };
    for temperature in [0., 0.1] {
        request.sampler.temperature = temperature;
        request.sampler.seed = 42;
        engine.prompt_lookup = false;
        let reference = engine.benchmark_generation(&request, None, false).unwrap();
        engine.prompt_lookup = true;
        let verified = engine.benchmark_generation(&request, None, false).unwrap();
        assert_eq!(reference.tokens.len(), request.max_tokens);
        assert_eq!(reference.tokens, verified.tokens);
        assert_eq!(reference.timings.drafts.lookup.proposed, 0);
        assert!(verified.timings.drafts.lookup.accepted > 0);
    }
    // After three plain steps the high-ID sequence has no earlier matching
    // trigram. Drive can propose one correct token and one forced mismatch.
    let pack = serde_json::from_value(serde_json::json!({
        "version": 1,
        "target": {"arch":"llama", "moe":false, "vocab":32, "fingerprint":"0".repeat(64)},
        "rules": [[[12, 13, 14], [15, 17]]]
    }))
    .unwrap();
    engine.raptor = Some(crate::raptor::Drafter::new(pack, "fixture"));
    request.sampler = SamplerParams::greedy();
    let prompt = Some([1, 4, 5, 6, 7, 8, 9, 10].as_slice());
    let plain = engine.benchmark_generation(&request, prompt, false).unwrap();
    assert_eq!(&plain.tokens[..6], &[11, 12, 13, 14, 15, 16]);
    let driven = engine.benchmark_generation(&request, prompt, true).unwrap();
    assert_eq!(driven.tokens, plain.tokens);
    let drive = driven.timings.drafts.drive;
    assert!(drive.proposed > drive.accepted && drive.accepted > 0, "{drive:?}");
    request.control.cancel();
    assert!(matches!(engine.generate(&request, |_, _| true), Err(EngineError::Cancelled)));
    request.control = RequestControl::default();
    assert_eq!(engine.generate(&request, |_, _| true).unwrap().tokens.len(), request.max_tokens);
    drop(engine);
    std::fs::remove_file(path).unwrap();
    std::fs::remove_dir(folder).unwrap();
}

#[test]
fn placement_counts_only_resident_rows_and_never_overcommits() {
    let sizes = [4, 3, 2];
    for free in 0..30 {
        let got = placement(&sizes, 30, 11, SCRATCH + free, 1);
        let want = match free {
            0..=10 => None,
            11..=15 => Some((3, 10)),
            16..=19 => Some((2, 12)),
            _ => Some((0, 19)),
        };
        assert_eq!(got, want);
    }
    assert_eq!(placement(&sizes, 1, 2, u64::MAX, 0), None);
    assert_eq!(placement(&sizes, 1, 0, u64::MAX, u64::MAX), None);
}
