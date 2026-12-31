//! Single-sequence, text-only llama.cpp executor. Load exactly one matching
//! GPU runtime from the application directory. No listener or child process.
use crate::config::ModelConfig;
use crate::engine::{profile::DraftMemory, Allocation, RequestControl};
use crate::exec::{EngineError, Executor, Out};
use libloading::Library;
use raptor_gguf::GgufFile;
use std::ffi::{c_char, c_void, CStr, CString};
use std::path::Path;
use std::sync::Mutex;

unsafe extern "C" {
    fn raptor_llama_vendor(pci: u32, requested: u32) -> u32;
    fn raptor_vendor_forward(v: &Vendor, pos: usize, ids: *const u32, n: usize, values: *mut f32, len: usize) -> i32;
    fn raptor_vendor_verify(
        v: &Vendor,
        pos: usize,
        ids: *const u32,
        n: usize,
        picks: *mut u32,
        capacity: usize,
        values: *mut f32,
        len: usize,
        trim: bool,
        temp: f32,
        repeat: f32,
        presence: f32,
        frequency: f32,
    ) -> i32;
    fn raptor_vendor_propose(v: &Vendor, pos: usize, token: u32, shortlist: &mut u32, ids: *mut u32, n: usize) -> i32;
    fn raptor_llama_shortlist(text: *const u8, len: usize, vocab: usize) -> u32;
}

type Handle = *mut c_void;
type History = unsafe extern "C" fn(Handle, *mut *const u32) -> i32;
type Shortlist = unsafe extern "C" fn(Handle, u32);
type Greedy = unsafe extern "C" fn(Handle, i32, *const u32, i32, *mut u32) -> i32;

type Decode = unsafe extern "C" fn(Handle, i32, *const u32, i32, i32, *mut f32) -> i32;
type Propose = unsafe extern "C" fn(Handle, i32, u32, *mut u32, i32) -> i32;

// The Blood feature requires native x86-64. Function and data addresses are
// single 64-bit words in vendor.blood. This table never outlives the call.
#[repr(C)]
struct Vendor {
    handle: Handle,
    decode: Decode,
    greedy: Option<Greedy>,
    propose: Propose,
    shortlist: Option<Shortlist>,
    poll: unsafe extern "C" fn(*const RequestControl) -> i32,
    request: *const RequestControl,
    context: usize,
    vocab: usize,
    depth: usize,
}

unsafe extern "C" fn poll(request: *const RequestControl) -> i32 {
    // SAFETY: Blood polls only a non-null, live control in the originating
    // call. check reads the shared atomic and the monotonic clock.
    match unsafe { &*request }.check() {
        Ok(()) => 0,
        Err(EngineError::Timeout) => -4,
        Err(_) => -3,
    }
}

impl Vendor {
    // SAFETY for all three operations: Rust owns the mapped library, exclusive
    // context and output slices. Blood retains no addresses, validates spans
    // before dispatch and calls only synchronous rll ABI 2 entry points.
    fn forward(&self, pos: usize, ids: &[u32], values: &mut [f32]) -> i32 {
        crate::blood::checked(unsafe { raptor_vendor_forward(self, pos, ids.as_ptr(), ids.len(), values.as_mut_ptr(), values.len()) })
    }

    fn verify(&self, pos: usize, ids: &[u32], picks: &mut [u32], values: &mut [f32], trim: bool, p: &crate::sampler::SamplerParams) -> i32 {
        crate::blood::checked(unsafe {
            raptor_vendor_verify(
                self,
                pos,
                ids.as_ptr(),
                ids.len(),
                picks.as_mut_ptr(),
                picks.len(),
                values.as_mut_ptr(),
                values.len(),
                trim,
                p.temperature,
                p.repeat_penalty,
                p.presence_penalty,
                p.frequency_penalty,
            )
        })
    }

    fn propose(&self, pos: usize, token: u32, shortlist: &mut u32, ids: &mut [u32]) -> i32 {
        crate::blood::checked(unsafe { raptor_vendor_propose(self, pos, token, shortlist, ids.as_mut_ptr(), ids.len()) })
    }
}

struct Api {
    vendor: &'static str,
    _lib: Library,
    open: unsafe extern "C" fn(*mut Handle, *const c_char, *const c_char, *const c_char, *const c_char, i32, i32, i32, *mut u64) -> i32,
    close: unsafe extern "C" fn(Handle),
    history: Option<History>,
    shortlist: Option<Shortlist>,
    device: unsafe extern "C" fn(Handle) -> *const c_char,
    error: unsafe extern "C" fn() -> *const c_char,
    decode: Decode,
    greedy: Option<Greedy>,
    rows: unsafe extern "C" fn(Handle, i32, *mut *mut f32) -> i32,
    propose: Propose,
}

fn backend(err: impl std::fmt::Display) -> EngineError {
    EngineError::Backend(format!("llama.cpp: {err}"))
}

#[cfg(windows)]
fn load_windows(file: &Path, vendor: &str) -> Result<Library, libloading::Error> {
    use libloading::os::windows::Library as WinLibrary;
    use std::os::windows::ffi::OsStrExt;
    use windows_sys::Win32::System::LibraryLoader::{
        AddDllDirectory, RemoveDllDirectory, LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR, LOAD_LIBRARY_SEARCH_SYSTEM32, LOAD_LIBRARY_SEARCH_USER_DIRS,
        LOAD_WITH_ALTERED_SEARCH_PATH,
    };

    // The desktop inherits a different PATH from a development shell. Resolve
    // vendor dependencies from the selected SDK without changing that PATH or
    // the process-wide DLL search policy. Scope the cookie to this load.
    let sdk = if vendor == "hip" { "HIP_PATH" } else { "CUDA_PATH" };
    if let Some(root) = std::env::var_os(sdk).map(std::path::PathBuf::from).filter(|p| p.is_absolute()) {
        let bin = root.join("bin");
        for dir in [bin.join("x64"), bin] {
            if !dir.is_dir() {
                continue;
            }
            let wide: Vec<u16> = dir.as_os_str().encode_wide().chain([0]).collect();
            let cookie = unsafe { AddDllDirectory(wide.as_ptr()) };
            if cookie.is_null() {
                continue;
            }
            let flags = LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_SYSTEM32 | LOAD_LIBRARY_SEARCH_USER_DIRS;
            let result = unsafe { WinLibrary::load_with_flags(file, flags) };
            unsafe { RemoveDllDirectory(cookie) };
            if let Ok(lib) = result {
                return Ok(lib.into());
            }
        }
    }
    // A runtime installed on PATH works without a developer SDK.
    unsafe { WinLibrary::load_with_flags(file, LOAD_WITH_ALTERED_SEARCH_PATH) }.map(Library::from)
}

impl Api {
    fn get(vendor: &'static str) -> Result<&'static Api, EngineError> {
        // ggml registers process-global devices. Different vendors also have
        // identically named dependencies, so never mix them within a process.
        static API: Mutex<Option<&Api>> = Mutex::new(None);
        let mut slot = API.lock().map_err(backend)?;
        if let Some(api) = *slot {
            return if api.vendor == vendor {
                Ok(api)
            } else {
                Err(backend("restart to change GPU vendors"))
            };
        }
        let file = std::env::current_exe()
            .map_err(backend)?
            .with_file_name("backends")
            .join(format!("llama-{vendor}"))
            .join(libloading::library_filename("raptor_llama"));
        // SAFETY: fixed path relative to the executable, versioned interface
        // declared in llama/bridge.cpp. The library outlives all executors.
        let api = unsafe {
            #[cfg(windows)]
            let result = load_windows(&file, vendor);
            #[cfg(not(windows))]
            let result = Library::new(&file);
            let lib = result.map_err(|e| backend(format!("{} or a runtime dependency unavailable ({e})", file.display())))?;
            let abi = lib.get::<unsafe extern "C" fn() -> u32>(b"rll_abi").map_err(backend)?;
            if abi() != 2 {
                return Err(backend("bridge ABI mismatch"));
            }
            Api {
                vendor,
                open: *lib.get(b"rll_open").map_err(backend)?,
                close: *lib.get(b"rll_close").map_err(backend)?,
                history: lib.get::<History>(b"rll_history").ok().map(|sym| *sym),
                shortlist: lib.get::<Shortlist>(b"rll_shortlist").ok().map(|sym| *sym),
                device: *lib.get(b"rll_device").map_err(backend)?,
                error: *lib.get(b"rll_error").map_err(backend)?,
                decode: *lib.get(b"rll_decode").map_err(backend)?,
                greedy: lib.get::<Greedy>(b"rll_greedy").ok().map(|sym| *sym),
                rows: *lib.get(b"rll_rows").map_err(backend)?,
                propose: *lib.get(b"rll_propose").map_err(backend)?,
                _lib: lib,
            }
        };
        let api = Box::leak(Box::new(api));
        *slot = Some(api);
        Ok(api)
    }

    fn dispatch(&self, status: i32) -> Result<usize, EngineError> {
        match status {
            -2 => Err(backend("invalid batch dimensions")),
            -3 => Err(EngineError::Cancelled),
            -4 => Err(EngineError::Timeout),
            -5 => Err(backend("invalid greedy token ID")),
            -6 => Err(backend("proposal overflow")),
            _ => self.check(status),
        }
    }

    fn check(&self, status: i32) -> Result<usize, EngineError> {
        if status < 0 {
            // Thread-local diagnostic remains valid until the next failure.
            return Err(backend(unsafe { CStr::from_ptr((self.error)()) }.to_string_lossy()));
        }
        Ok(status as usize)
    }
}

struct Llama {
    api: &'static Api,
    handle: Handle,
    ctx: usize,
    vocab: usize,
    depth: usize,
    values: Vec<f32>,
    greedy: Option<Greedy>,
    reported_greedy: bool,
    control: Option<RequestControl>,
    allocation: Allocation,
    draft_bytes: u64,
    reusable: bool,
    shortlist: u32,
}

// Exclusive ownership. Only &mut self may advance either native context.
unsafe impl Send for Llama {}

impl Drop for Llama {
    fn drop(&mut self) {
        unsafe { (self.api.close)(self.handle) }
    }
}

fn filename(path: &Path) -> Result<CString, EngineError> {
    CString::new(path.to_str().ok_or_else(|| backend("path must be UTF-8"))?).map_err(backend)
}

fn draft_file(path: &Path, cfg: &ModelConfig) -> Result<CString, EngineError> {
    if std::env::var("RAPTOR_DFLASH_SAMPLING").is_ok_and(|s| s == "probabilistic") {
        return Err(backend("DFlash2 requires greedy proposals, target sampling remains available"));
    }
    let g = GgufFile::open(path).map_err(backend)?;
    if g.architecture() != Some("dflash")
        || g.arch_u64("embedding_length") != Some(cfg.n_embd as u64)
        || g.arch_u64("block_size").unwrap_or(16) != 16
        || g.get_u64("tokenizer.ggml.mask_token_id").is_none_or(|v| v >= cfg.n_vocab as u64)
        || g.ints("dflash.target_layers")
            .is_none_or(|ls| ls.is_empty() || ls.iter().any(|&i| i as usize >= cfg.n_layer))
        || ["selector_hidden.weight", "selector_predecessor.weight", "selector_successor.weight"]
            .iter()
            .any(|key| g.tensor(key).is_none())
    {
        return Err(backend("incompatible DFlash2 metadata or selector"));
    }
    filename(path)
}

pub(crate) fn select(
    mode: &str,
    path: &Path,
    cfg: &ModelConfig,
    ctx: usize,
    external: bool,
    dflash: Option<&Path>,
) -> Result<Option<Box<dyn Executor>>, EngineError> {
    // Auto leaves ordinary models, native MTP and alternative drafters alone.
    if mode == "auto" && (dflash.is_none() || external || cfg.is_hybrid || cfg.moe.is_some() || cfg.canvas.is_some()) {
        return Ok(None);
    }
    match Llama::load(mode, path, cfg, ctx, external, dflash) {
        Ok(exec) => Ok(Some(Box::new(exec))),
        Err(e) if mode == "auto" => {
            eprintln!("raptor: {e}, continuing on Vulkan");
            Ok(None)
        }
        Err(e) => Err(e),
    }
}

impl Llama {
    fn load(mode: &str, path: &Path, cfg: &ModelConfig, ctx: usize, external: bool, dflash: Option<&Path>) -> Result<Self, EngineError> {
        if external || cfg.is_hybrid || cfg.moe.is_some() || cfg.canvas.is_some() {
            return Err(backend("requires a dense transformer with no separate autoregressive draft"));
        }
        let requested = match mode {
            "auto" => 0,
            "hip" => 1,
            "cuda" => 2,
            _ => return Err(backend("select auto, hip or cuda")),
        };
        let devices = raptor_vk::VkContext::list_devices().map_err(backend)?;
        let gpu = &devices[raptor_vk::VkContext::selected_device_index(&devices).map_err(backend)?];
        let (vendor, runtime) = match crate::blood::checked(unsafe { raptor_llama_vendor(gpu.vendor_id, requested) }) {
            1 => ("hip", c"ROCm"),
            2 => ("cuda", c"CUDA"),
            _ => return Err(backend(format!("selected GPU {} does not support {mode}", gpu.name))),
        };
        let pci = gpu
            .pci_bdf
            .map(|[d, b, s, f]| CString::new(format!("{d:04x}:{b:02x}:{s:02x}.{f}")).unwrap());
        let model = filename(path)?;
        let draft = dflash.map(|p| draft_file(p, cfg)).transpose()?;
        let depth = if draft.is_some() { 15 } else { 0 };
        let mut handle = std::ptr::null_mut();
        let mut bytes = [0u64; 6];
        let api = Api::get(vendor)?;
        // All borrowed paths survive initialization. The C++ bridge copies
        // them and transfers a single owned handle on success only.
        api.check(unsafe {
            (api.open)(
                &mut handle,
                model.as_ptr(),
                draft.as_ref().map_or(std::ptr::null(), |x| x.as_ptr()),
                runtime.as_ptr(),
                pci.as_ref().map_or(std::ptr::null(), |x| x.as_ptr()),
                ctx.try_into().map_err(backend)?,
                cfg.n_vocab.try_into().map_err(backend)?,
                depth,
                bytes.as_mut_ptr(),
            )
        })?;
        if handle.is_null() {
            return Err(backend("empty executor"));
        }
        let allocation = Allocation {
            weights: bytes[0],
            kv: bytes[1],
            scratch: Some(bytes[2]),
            gpu_layers: cfg.n_layer,
            total_layers: cfg.n_layer,
            estimated: false,
        };
        let draft_bytes = bytes[3..].iter().sum();
        if draft.is_some() {
            eprintln!("raptor: DFlash-2 drafter attached (llama-{vendor}, {draft_bytes} device bytes, greedy proposals)");
        }
        Ok(Self {
            api,
            handle,
            ctx,
            vocab: cfg.n_vocab,
            depth: depth as usize,
            values: Vec::new(),
            greedy: api
                .greedy
                .filter(|_| !std::env::var("RAPTOR_LLAMA_DEVICE_GREEDY").is_ok_and(|v| v == "0")),
            reported_greedy: false,
            control: None,
            allocation,
            draft_bytes,
            reusable: false,
            shortlist: 0,
        })
    }

    fn vendor(&self) -> Vendor {
        Vendor {
            handle: self.handle,
            decode: self.api.decode,
            greedy: self.greedy,
            propose: self.api.propose,
            shortlist: self.api.shortlist,
            poll,
            request: self.control.as_ref().map_or(std::ptr::null(), std::ptr::from_ref),
            context: self.ctx,
            vocab: self.vocab,
            depth: self.depth,
        }
    }

    fn reduced(&mut self, picks: &[u32]) -> Vec<u32> {
        if !self.reported_greedy {
            self.reported_greedy = true;
            if std::env::var_os("RAPTOR_MEASURE").is_some() {
                eprintln!("raptor: llama-{} greedy reduction returned token IDs", self.api.vendor);
            }
        }
        picks.to_vec()
    }

    fn verify_all(&mut self, ids: &[u32], pos: usize, picks: &mut [u32]) -> Result<usize, EngineError> {
        if ids.len() > self.depth + 1 {
            return Err(backend("invalid batch dimensions"));
        }
        let v = self.vendor();
        let values = if picks.is_empty() || self.greedy.is_none() {
            self.values.resize(ids.len() * self.vocab, 0.);
            self.values.as_mut_slice()
        } else {
            &mut []
        };
        self.api
            .dispatch(v.verify(pos, ids, picks, values, false, &crate::sampler::SamplerParams::greedy()))
    }
}

impl Executor for Llama {
    fn name(&self) -> String {
        let device = unsafe { CStr::from_ptr((self.api.device)(self.handle)) }.to_string_lossy();
        format!("llama-{} ({device})", self.api.vendor)
    }
    fn contiguous_kv(&self) -> bool {
        true
    }
    fn invalidate_contiguous_turn(&mut self) {
        self.reusable = false;
    }
    fn begin_contiguous_turn(&mut self, tokens: &[u32], text: &str) -> usize {
        if self.depth > 0 && std::env::var("RAPTOR_DFLASH_SHORTLIST").is_ok_and(|v| v == "1") {
            if let Some(set) = self.api.shortlist {
                self.shortlist = crate::blood::checked(unsafe { raptor_llama_shortlist(text.as_ptr(), text.len(), self.vocab) });
                unsafe { set(self.handle, self.shortlist) };
            }
        }
        let enabled = std::env::var("RAPTOR_LLAMA_PREFIX").is_ok_and(|v| v == "1");
        if !std::mem::replace(&mut self.reusable, enabled) || !enabled || tokens.len() < 2 {
            return 0;
        }
        let Some(history) = self.api.history else { return 0 };
        let mut ids = std::ptr::null();
        let len = unsafe { history(self.handle, &mut ids) };
        if len <= 0 || len as usize > self.ctx || ids.is_null() {
            return 0;
        }
        // The bridge owns this slice until the next native operation.
        let evaluated = unsafe { std::slice::from_raw_parts(ids, len as usize) };
        crate::blood::prefix(evaluated, &tokens[..tokens.len() - 1])
    }
    fn allocation(&self) -> Option<Allocation> {
        Some(self.allocation)
    }
    fn draft_memory(&self) -> DraftMemory {
        DraftMemory {
            dflash_device_bytes: (self.depth > 0).then_some(self.draft_bytes),
            ..Default::default()
        }
    }
    fn has_interruptible_prefill(&self) -> bool {
        true
    }
    fn prefill_chunk_tokens(&self) -> usize {
        512
    }
    fn set_request_control(&mut self, control: Option<RequestControl>) {
        self.control = control;
    }
    fn forward(&mut self, token: u32, pos: usize, pages: &[u32], out: Out) -> Result<(), EngineError> {
        self.forward_batch(&[token], pos, pages, out)
    }
    fn forward_batch(&mut self, ids: &[u32], pos: usize, _: &[u32], out: Out) -> Result<(), EngineError> {
        if out.hidden {
            return Err(EngineError::Unsupported("hidden states unavailable on llama.cpp".into()));
        }
        let v = self.vendor();
        let values = if out.logits && !ids.is_empty() {
            self.values.resize(self.vocab, 0.);
            self.values.as_mut_slice()
        } else {
            &mut []
        };
        self.api.dispatch(v.forward(pos, ids, values))?;
        Ok(())
    }
    fn logits(&self) -> &[f32] {
        &self.values
    }
    fn hidden(&self) -> &[f32] {
        &[]
    }
    fn self_drafts(&self) -> usize {
        self.depth
    }
    fn max_verify_drafts(&self) -> usize {
        self.depth
    }
    fn self_draft(&mut self, token: u32, pos: usize, n: usize, _: &[u32]) -> Result<Vec<u32>, EngineError> {
        let mut ids = vec![0; n.min(self.depth)];
        let len = self
            .api
            .dispatch(self.vendor().propose(pos, token, &mut self.shortlist, &mut ids))?;
        ids.truncate(len);
        Ok(ids)
    }
    fn forward_verify_picks(
        &mut self,
        ids: &[u32],
        pos: usize,
        sampler: &mut crate::sampler::Sampler,
    ) -> Result<Option<Vec<u32>>, EngineError> {
        // The caller excludes constraints, logprobs and draft distributions.
        // Penalties (even very small ones) require the original target scores.
        let mut picks = [0; 16];
        let n = self
            .api
            .dispatch(self.vendor().verify(pos, ids, &mut picks, &mut [], true, sampler.params()))?;
        if n != 0 {
            return Ok(Some(self.reduced(&picks[..n])));
        }
        let mut ptr = std::ptr::null_mut();
        self.api
            .check(unsafe { (self.api.rows)(self.handle, ids.len() as i32, &mut ptr) })?;
        // SAFETY: the bridge checks vocabulary on open and row count on borrow.
        // The exclusive handle is idle until all views of its last decode end.
        // The sampler cannot retain a slice. Do not call the bridge in this loop.
        let logits = unsafe { std::slice::from_raw_parts_mut(ptr, ids.len() * self.vocab) };
        Ok(Some(sampler.verify_rows(logits, self.vocab, &ids[1..])))
    }
    fn forward_verify_argmax(&mut self, ids: &[u32], pos: usize, _: &[u32]) -> Result<Option<(Vec<u32>, Vec<Vec<f32>>)>, EngineError> {
        let mut picks = [0; 16];
        let n = self.verify_all(ids, pos, &mut picks)?;
        if n != 0 {
            return Ok(Some((self.reduced(&picks[..n]), vec![Vec::new(); ids.len()])));
        }
        Ok(Some((
            self.values.chunks_exact(self.vocab).map(crate::blood::argmax).collect(),
            vec![Vec::new(); ids.len()],
        )))
    }
    fn forward_verify_logits(&mut self, ids: &[u32], pos: usize, _: &[u32]) -> Result<Option<(Vec<Vec<f32>>, Vec<Vec<f32>>)>, EngineError> {
        self.verify_all(ids, pos, &mut [])?;
        Ok(Some((
            self.values.chunks_exact(self.vocab).map(<[f32]>::to_vec).collect(),
            vec![Vec::new(); ids.len()],
        )))
    }
    // The next decode/proposal supplies the accepted prefix length, including
    // the anchor. The bridge trims both KV sequences before advancing.
    fn restore_recurrent_to(&mut self, _: usize) -> Result<(), EngineError> {
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sampler::SamplerParams;

    // CPU-only call recorder. These callbacks deliberately use the same C
    // signatures as the dynamically loaded rll entry points.
    #[derive(Default)]
    struct Trace {
        chunks: Vec<(i32, i32, i32, bool, u32)>,
        stop: Option<RequestControl>,
        status: i32,
        reductions: usize,
        limit: u32,
        depth: i32,
    }

    unsafe extern "C" fn decode(h: Handle, pos: i32, ids: *const u32, n: i32, rows: i32, out: *mut f32) -> i32 {
        let t = unsafe { &mut *h.cast::<Trace>() };
        t.chunks.push((pos, n, rows, !out.is_null(), unsafe { *ids }));
        if let Some(stop) = &t.stop {
            stop.cancel();
        }
        if !out.is_null() {
            unsafe {
                *out = 9.0;
            }
        }
        t.status
    }

    unsafe extern "C" fn greedy(h: Handle, _: i32, ids: *const u32, n: i32, out: *mut u32) -> i32 {
        let t = unsafe { &mut *h.cast::<Trace>() };
        t.reductions += 1;
        for i in 0..n as usize {
            unsafe {
                *out.add(i) = *ids.add(i) + 1;
            }
        }
        t.status
    }

    unsafe extern "C" fn propose(h: Handle, _: i32, _: u32, out: *mut u32, n: i32) -> i32 {
        let t = unsafe { &mut *h.cast::<Trace>() };
        t.depth = n;
        unsafe {
            *out = 7;
        }
        t.status
    }

    unsafe extern "C" fn shortlist(h: Handle, limit: u32) {
        unsafe {
            (*h.cast::<Trace>()).limit = limit;
        }
    }

    fn vendor(trace: &mut Trace) -> Vendor {
        Vendor {
            handle: std::ptr::from_mut(trace).cast(),
            decode,
            greedy: Some(greedy),
            propose,
            shortlist: Some(shortlist),
            poll,
            request: std::ptr::null(),
            context: 2048,
            vocab: 16,
            depth: 15,
        }
    }

    #[test]
    fn vendor_chunk_order_logits_and_interruption() {
        let ids: Vec<u32> = (0..1025).map(|i| i % 13).collect();
        let mut t = Trace::default();
        let mut v = vendor(&mut t);
        let mut values = [0.; 16];
        assert_eq!(v.forward(9, &ids, &mut values), 0);
        let reference: Vec<_> = ids
            .chunks(512)
            .enumerate()
            .map(|(i, chunk)| {
                (
                    9 + 512 * i as i32,
                    chunk.len() as i32,
                    1,
                    i * 512 + chunk.len() == ids.len(),
                    chunk[0],
                )
            })
            .collect();
        assert_eq!(t.chunks, reference);
        assert_eq!(values[0], 9.);
        t.chunks.clear();
        assert_eq!(v.forward(1024, &ids, &mut values), -2);
        assert_eq!(v.forward(0, &ids, &mut values[..15]), -2);
        assert!(t.chunks.is_empty());
        let control = RequestControl::default();
        t.stop = Some(control.clone());
        v.request = &control;
        assert_eq!(v.forward(0, &ids, &mut []), -3);
        assert_eq!(t.chunks.len(), 1);
        v.request = std::ptr::null();
        t.stop = None;
        t.status = -1;
        assert_eq!(v.forward(0, &ids, &mut []), -1);
        assert_eq!(t.chunks.len(), 2);
        t.status = 0;
        assert_eq!(v.forward(0, &ids, &mut []), 0);
        assert_eq!(t.chunks.len(), 5);
    }

    #[test]
    fn vendor_verification_obeys_penalties_and_stops_on_failure() {
        let mut t = Trace::default();
        let mut v = vendor(&mut t);
        let mut picks = [0; 4];
        let mut p = SamplerParams::greedy();
        let ids = [1, 2, 9, 10];
        assert_eq!(v.verify(0, &ids, &mut picks, &mut [], true, &p), 2);
        assert_eq!(picks, [2, 3, 10, 11]);
        assert_eq!(v.verify(0, &ids, &mut picks, &mut [], false, &p), 4);
        assert_eq!(v.verify(0, &[1, 15], &mut picks, &mut [], true, &p), -5);
        assert_eq!(v.verify(0, &ids, &mut picks[..2], &mut [], true, &p), -2);
        t.status = -1;
        assert_eq!(v.verify(0, &ids, &mut picks, &mut [], true, &p), -1);
        assert!(t.chunks.is_empty());
        t.status = 0;
        p.frequency_penalty = f32::EPSILON;
        assert_eq!(v.verify(0, &ids, &mut picks, &mut [], true, &p), 0);
        assert_eq!(t.chunks, [(0, 4, 4, false, 1)]);
        p.frequency_penalty = 0.;
        v.greedy = None;
        let mut out = [0.; 64];
        assert_eq!(v.verify(0, &ids, &mut picks, &mut out, false, &p), 0);
        assert_eq!(out[0], 9.);
        assert_eq!(t.reductions, 4);
        assert_eq!(t.chunks.len(), 2);
    }

    #[test]
    fn vendor_proposals_respect_block_context_and_shortlist() {
        let mut t = Trace {
            status: 1,
            limit: 8,
            ..Default::default()
        };
        let v = vendor(&mut t);
        let mut out = [0; 32];
        let mut limit = 8;
        assert_eq!(v.propose(2033, 2, &mut limit, &mut out), 0);
        assert_eq!((t.depth, limit, t.limit), (0, 8, 8));
        assert_eq!(v.propose(2032, 9, &mut limit, &mut out), 1);
        assert_eq!((t.depth, limit, t.limit, out[0]), (15, 0, 0, 7));
        t.status = 4;
        assert_eq!(v.propose(0, 1, &mut limit, &mut out[..3]), -6);
    }
}
