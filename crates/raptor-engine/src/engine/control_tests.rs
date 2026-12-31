use super::*;
use std::sync::mpsc;
use std::time::Duration;

// A synthetic F32 model with deterministic one-hot embeddings and a next-token head.
pub(super) fn fixture() -> std::path::PathBuf {
    fixture_with_context(256)
}

fn fixture_with_context(context: usize) -> std::path::PathBuf {
    fn string(out: &mut Vec<u8>, s: &str) {
        out.extend_from_slice(&(s.len() as u64).to_le_bytes());
        out.extend_from_slice(s.as_bytes());
    }
    fn key(out: &mut Vec<u8>, name: &str, ty: u32) {
        string(out, name);
        out.extend_from_slice(&ty.to_le_bytes());
    }
    const E: usize = 64;
    const V: usize = 40;
    let mut kv = Vec::new();
    let mut count = 0u64;
    macro_rules! u32_kv {
        ($name:expr, $value:expr) => {{
            key(&mut kv, $name, 4);
            kv.extend_from_slice(&($value as u32).to_le_bytes());
            count += 1;
        }};
    }
    macro_rules! str_kv {
        ($name:expr, $value:expr) => {{
            key(&mut kv, $name, 8);
            string(&mut kv, $value);
            count += 1;
        }};
    }
    macro_rules! f32_kv {
        ($name:expr, $value:expr) => {{
            key(&mut kv, $name, 6);
            kv.extend_from_slice(&($value as f32).to_le_bytes());
            count += 1;
        }};
    }
    str_kv!("general.architecture", "llama");
    u32_kv!("llama.block_count", 1);
    u32_kv!("llama.context_length", context);
    u32_kv!("llama.embedding_length", E);
    u32_kv!("llama.feed_forward_length", E);
    u32_kv!("llama.attention.head_count", 2);
    u32_kv!("llama.attention.head_count_kv", 2);
    u32_kv!("llama.rope.dimension_count", 32);
    f32_kv!("llama.rope.freq_base", 10000.0);
    f32_kv!("llama.attention.layer_norm_rms_epsilon", 1e-5);
    str_kv!("tokenizer.ggml.model", "llama");
    let mut vocab = vec!["<unk>".to_owned(), "<s>".into(), "</s>".into(), "▁".into()];
    vocab.extend((b'a'..=b'z').map(|b| char::from(b).to_string()));
    vocab.extend((vocab.len()..V).map(|i| format!("tok{i}")));
    key(&mut kv, "tokenizer.ggml.tokens", 9);
    kv.extend_from_slice(&8u32.to_le_bytes());
    kv.extend_from_slice(&(V as u64).to_le_bytes());
    for token in &vocab {
        string(&mut kv, token);
    }
    count += 1;
    key(&mut kv, "tokenizer.ggml.scores", 9);
    kv.extend_from_slice(&6u32.to_le_bytes());
    kv.extend_from_slice(&(V as u64).to_le_bytes());
    for i in 0..V {
        kv.extend_from_slice(&(-(i as f32)).to_le_bytes());
    }
    count += 1;
    key(&mut kv, "tokenizer.ggml.token_type", 9);
    kv.extend_from_slice(&5u32.to_le_bytes());
    kv.extend_from_slice(&(V as u64).to_le_bytes());
    for i in 0..V {
        kv.extend_from_slice(&(if i < 3 { 3i32 } else { 1i32 }).to_le_bytes());
    }
    count += 1;
    u32_kv!("tokenizer.ggml.bos_token_id", 1);
    u32_kv!("tokenizer.ggml.eos_token_id", 2);
    key(&mut kv, "tokenizer.ggml.add_bos_token", 7);
    kv.push(1);
    count += 1;

    let mut tensors: Vec<(String, Vec<u64>, Vec<f32>)> = Vec::new();
    for name in ["output_norm", "blk.0.attn_norm", "blk.0.ffn_norm"] {
        tensors.push((format!("{name}.weight"), vec![E as u64], vec![1.0; E]));
    }
    for name in [
        "token_embd",
        "output",
        "blk.0.attn_q",
        "blk.0.attn_k",
        "blk.0.attn_v",
        "blk.0.attn_output",
        "blk.0.ffn_gate",
        "blk.0.ffn_up",
        "blk.0.ffn_down",
    ] {
        let rows = if matches!(name, "token_embd" | "output") { V } else { E };
        let mut data = vec![0.0; rows * E];
        for t in 0..rows {
            match name {
                "output" => data[((t + 1) % V) * E + t] = 1.0,
                "token_embd" | "blk.0.attn_q" | "blk.0.attn_k" | "blk.0.attn_v" => data[t * E + t] = 1.0,
                _ => {}
            }
        }
        tensors.push((format!("{name}.weight"), vec![E as u64, rows as u64], data));
    }
    let mut bytes = b"GGUF".to_vec();
    bytes.extend_from_slice(&3u32.to_le_bytes());
    bytes.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
    bytes.extend_from_slice(&count.to_le_bytes());
    bytes.extend_from_slice(&kv);
    let mut offset = 0u64;
    for (name, dims, data) in &tensors {
        string(&mut bytes, name);
        bytes.extend_from_slice(&(dims.len() as u32).to_le_bytes());
        for d in dims {
            bytes.extend_from_slice(&d.to_le_bytes());
        }
        bytes.extend_from_slice(&0u32.to_le_bytes());
        bytes.extend_from_slice(&offset.to_le_bytes());
        offset += (data.len() as u64 * 4).div_ceil(32) * 32;
    }
    while !bytes.len().is_multiple_of(32) {
        bytes.push(0);
    }
    for (_, _, data) in &tensors {
        let start = bytes.len();
        for value in data {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
        while !(bytes.len() - start).is_multiple_of(32) {
            bytes.push(0);
        }
    }
    static NEXT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let path = std::env::temp_dir().join(format!(
        "raptor-control-test-{}-{}.gguf",
        std::process::id(),
        NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
    ));
    std::fs::write(&path, bytes).unwrap();
    path
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum PauseAt {
    Prefill,
    Verify,
}

struct PausedExecutor {
    inner: Box<dyn Executor>,
    control: Option<RequestControl>,
    gate: Option<(PauseAt, mpsc::Sender<()>, mpsc::Receiver<()>)>,
    verify_calls: std::sync::Arc<std::sync::atomic::AtomicUsize>,
}

impl PausedExecutor {
    fn check(&self) -> Result<(), EngineError> {
        self.control.as_ref().map_or(Ok(()), RequestControl::check)
    }

    fn pause(&mut self, kind: PauseAt) -> Result<(), EngineError> {
        if self.gate.as_ref().is_some_and(|(at, _, _)| *at == kind) {
            let (_, reached, resume) = self.gate.take().unwrap();
            reached.send(()).unwrap();
            resume.recv_timeout(Duration::from_secs(5)).unwrap();
        }
        self.check()
    }
}

impl Executor for PausedExecutor {
    fn name(&self) -> String {
        "controlled synthetic CPU executor".into()
    }

    fn set_request_control(&mut self, control: Option<RequestControl>) {
        self.control = control;
    }

    fn forward(&mut self, token: u32, pos: usize, pages: &[u32], out: Out) -> Result<(), EngineError> {
        self.check()?;
        self.inner.forward(token, pos, pages, out)
    }

    fn forward_batch(&mut self, tokens: &[u32], pos: usize, pages: &[u32], out: Out) -> Result<(), EngineError> {
        self.check()?;
        if self.gate.as_ref().is_some_and(|(at, _, _)| *at == PauseAt::Prefill) && !tokens.is_empty() {
            self.inner.forward(
                tokens[0],
                pos,
                pages,
                if tokens.len() == 1 {
                    out
                } else {
                    Out {
                        logits: false,
                        hidden: false,
                    }
                },
            )?;
            self.pause(PauseAt::Prefill)?;
            if tokens.len() > 1 {
                self.inner.forward_batch(&tokens[1..], pos + 1, pages, out)?;
            }
            return Ok(());
        }
        self.inner.forward_batch(tokens, pos, pages, out)
    }

    fn forward_verify_argmax(
        &mut self,
        tokens: &[u32],
        pos: usize,
        pages: &[u32],
    ) -> Result<Option<(Vec<u32>, Vec<Vec<f32>>)>, EngineError> {
        self.check()?;
        self.verify_calls.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        self.inner.forward(
            tokens[0],
            pos,
            pages,
            Out {
                logits: true,
                hidden: false,
            },
        )?;
        self.pause(PauseAt::Verify)?;
        Ok(None)
    }

    fn logits(&self) -> &[f32] {
        self.inner.logits()
    }

    fn hidden(&self) -> &[f32] {
        self.inner.hidden()
    }

    fn prefill_chunk_tokens(&self) -> usize {
        8
    }
}

pub(super) fn load(path: &std::path::Path) -> NativeEngine {
    let mut engine = NativeEngine::load_with_draft(
        path,
        EngineOptions {
            backend: BackendKind::CpuAvx2,
            max_ctx: 128,
            kv_pages: 16,
        },
        DraftChoice::Off,
    )
    .unwrap();
    engine.set_prompt_lookup(false);
    engine
}

pub(super) fn request() -> GenRequest {
    GenRequest {
        control: RequestControl::default(),
        prompt: "".into(),
        parse_special: false,
        max_tokens: 8,
        sampler: crate::sampler::SamplerParams::greedy(),
        stop: Vec::new(),
        json_mode: false,
        json_schema: None,
        logprobs: None,
        thinking: None,
        images: Vec::new(),
        numbered_lookup_sources: Vec::new(),
    }
}

pub(super) fn run(engine: &mut NativeEngine, req: &GenRequest, prompt: &[u32]) -> Result<GenResult, EngineError> {
    engine
        .generate_impl(req, Some(prompt), |_, _| true, None)
        .map(|generated| engine.finished(generated))
}

fn check_next_request(engine: &mut NativeEngine, path: &std::path::Path, prompt: &[u32]) {
    engine.set_prompt_lookup(false);
    let actual = run(engine, &request(), prompt).unwrap();
    let mut reference = load(path);
    let expected = run(&mut reference, &request(), prompt).unwrap();
    assert_eq!(
        actual.timings.cache_n, 0,
        "interrupted state must not become a reusable prompt prefix"
    );
    assert_eq!(actual.tokens, expected.tokens);
    assert_eq!(actual.text, expected.text);
    assert_eq!(actual.finish_reason, expected.finish_reason);
}

struct LongPrefillExecutor {
    inner: Box<dyn Executor>,
    calls: std::sync::Arc<std::sync::atomic::AtomicUsize>,
    interruptible: bool,
    control: Option<RequestControl>,
    gate: Option<(mpsc::Sender<(usize, usize)>, mpsc::Receiver<()>)>,
}

impl Executor for LongPrefillExecutor {
    fn name(&self) -> String {
        "observed synthetic CPU executor".into()
    }

    fn set_request_control(&mut self, control: Option<RequestControl>) {
        self.control = control;
    }

    fn has_interruptible_prefill(&self) -> bool {
        self.interruptible
    }

    fn forward(&mut self, token: u32, pos: usize, pages: &[u32], out: Out) -> Result<(), EngineError> {
        self.calls.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        self.inner.forward(token, pos, pages, out)
    }

    fn forward_batch(&mut self, tokens: &[u32], pos: usize, pages: &[u32], out: Out) -> Result<(), EngineError> {
        self.calls.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        if let Some((reached, resume)) = self.gate.take() {
            let evaluated = tokens.len().min(64);
            self.inner.forward_batch(
                &tokens[..evaluated],
                pos,
                pages,
                Out {
                    logits: false,
                    hidden: false,
                },
            )?;
            reached.send((pos, tokens.len())).unwrap();
            resume.recv_timeout(Duration::from_secs(5)).unwrap();
            if self.interruptible {
                self.control.as_ref().unwrap().check()?;
            }
            return Ok(());
        }
        self.inner.forward_batch(tokens, pos, pages, out)
    }

    fn logits(&self) -> &[f32] {
        self.inner.logits()
    }
    fn hidden(&self) -> &[f32] {
        self.inner.hidden()
    }
    fn prefill_chunk_tokens(&self) -> usize {
        self.inner.prefill_chunk_tokens()
    }
}

#[test]
fn cancelled_16k_cpu_prefill_stops_and_leaves_no_further_work() {
    cancel_long_prefill(false);
}

#[test]
fn interruptible_executor_keeps_whole_prefill_and_discards_partial_state() {
    cancel_long_prefill(true);
}

fn cancel_long_prefill(interruptible: bool) {
    const PROMPT_LEN: usize = 16_384;
    const CONTEXT: usize = PROMPT_LEN + 128;
    let path = fixture_with_context(CONTEXT);
    let mut engine = NativeEngine::load_with_draft(
        &path,
        EngineOptions {
            backend: BackendKind::CpuAvx2,
            max_ctx: CONTEXT,
            kv_pages: CONTEXT.div_ceil(PAGE_TOKENS) + 16,
        },
        DraftChoice::Off,
    )
    .unwrap();
    engine.set_prompt_lookup(false);
    assert!(engine.max_ctx() >= CONTEXT);
    let req = request();
    let prompt = vec![4; PROMPT_LEN];
    let prepared = engine.prepare_prompt(&req, Some(&prompt)).unwrap();
    assert_eq!(prepared.dropped, 0);
    assert_eq!(prepared.tokens.len(), PROMPT_LEN);
    let calls = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let (reached_tx, reached_rx) = mpsc::channel();
    let (resume_tx, resume_rx) = mpsc::channel();
    let inner = std::mem::replace(&mut engine.exec, Box::new(Placeholder));
    engine.exec = Box::new(LongPrefillExecutor {
        inner,
        calls: calls.clone(),
        interruptible,
        control: None,
        gate: Some((reached_tx, resume_rx)),
    });
    let control = req.control.clone();
    let (done_tx, done_rx) = mpsc::channel();
    let worker = std::thread::spawn(move || {
        let result = run(&mut engine, &req, &prompt);
        let _ = done_tx.send((engine, result));
    });
    let (pos, scheduled) = reached_rx.recv_timeout(Duration::from_secs(30)).expect("prefill did not start");
    assert_eq!(pos, 0);
    if interruptible {
        assert_eq!(scheduled, PROMPT_LEN);
    } else {
        assert!((1..=64).contains(&scheduled));
    }
    let at_cancel = calls.load(std::sync::atomic::Ordering::SeqCst);
    let started = std::time::Instant::now();
    control.cancel();
    resume_tx.send(()).unwrap();
    let (mut engine, result) = done_rx
        .recv_timeout(Duration::from_secs(1))
        .expect("prefill did not stop within one second");
    worker.join().unwrap();
    assert!(started.elapsed() <= Duration::from_secs(1));
    assert!(matches!(result, Err(EngineError::Cancelled)));
    assert_eq!(
        calls.load(std::sync::atomic::Ordering::SeqCst),
        at_cancel,
        "executor ran again after cancellation"
    );
    check_next_request(&mut engine, &path, &vec![4; 96]);
    drop(engine);
    std::fs::remove_file(path).unwrap();
}

#[test]
fn cancelled_partial_prefill_does_not_poison_next_request() {
    let path = fixture();
    let mut engine = load(&path);
    let (reached_tx, reached_rx) = mpsc::channel();
    let (resume_tx, resume_rx) = mpsc::channel();
    let calls = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let inner = std::mem::replace(&mut engine.exec, Box::new(Placeholder));
    engine.exec = Box::new(PausedExecutor {
        inner,
        control: None,
        gate: Some((PauseAt::Prefill, reached_tx, resume_rx)),
        verify_calls: calls,
    });
    let req = request();
    let control = req.control.clone();
    let prompt = vec![1, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14];
    let worker_prompt = prompt.clone();
    let (done_tx, done_rx) = mpsc::channel();
    std::thread::spawn(move || {
        let result = run(&mut engine, &req, &worker_prompt);
        let _ = done_tx.send((engine, result));
    });
    reached_rx.recv_timeout(Duration::from_secs(5)).unwrap();
    control.cancel();
    resume_tx.send(()).unwrap();
    let (mut engine, result) = done_rx.recv_timeout(Duration::from_secs(10)).expect("prefill did not stop");
    assert!(matches!(result, Err(EngineError::Cancelled)));
    check_next_request(&mut engine, &path, &prompt);
    drop(engine);
    std::fs::remove_file(path).unwrap();
}

#[test]
fn cancelled_before_verify_does_not_start_it_and_next_request_is_clean() {
    let path = fixture();
    let mut engine = load(&path);
    engine.prompt_lookup = true;
    engine.verify_cap = 3;
    engine.draft_cap = 3;
    let calls = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let inner = std::mem::replace(&mut engine.exec, Box::new(Placeholder));
    engine.exec = Box::new(PausedExecutor {
        inner,
        control: None,
        gate: None,
        verify_calls: calls.clone(),
    });
    let req = request();
    let control = req.control.clone();
    let prompt = [1, 4, 5, 6, 7, 8, 9, 10, 11, 12, 4];
    let result = engine.generate_impl(
        &req,
        Some(&prompt),
        |_, _| {
            control.cancel();
            true
        },
        None,
    );
    assert!(matches!(result, Err(EngineError::Cancelled)));
    assert_eq!(calls.load(std::sync::atomic::Ordering::SeqCst), 0);
    check_next_request(&mut engine, &path, &prompt);
    drop(engine);
    std::fs::remove_file(path).unwrap();
}

#[test]
fn cancelled_partial_verify_does_not_poison_next_request() {
    let path = fixture();
    let mut engine = load(&path);
    engine.prompt_lookup = true;
    engine.verify_cap = 3;
    engine.draft_cap = 3;
    let (reached_tx, reached_rx) = mpsc::channel();
    let (resume_tx, resume_rx) = mpsc::channel();
    let calls = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let inner = std::mem::replace(&mut engine.exec, Box::new(Placeholder));
    engine.exec = Box::new(PausedExecutor {
        inner,
        control: None,
        gate: Some((PauseAt::Verify, reached_tx, resume_rx)),
        verify_calls: calls.clone(),
    });
    let req = request();
    let control = req.control.clone();
    let prompt = vec![1, 4, 5, 6, 7, 8, 9, 10, 11, 12, 4];
    let worker_prompt = prompt.clone();
    let (done_tx, done_rx) = mpsc::channel();
    std::thread::spawn(move || {
        let result = run(&mut engine, &req, &worker_prompt);
        let _ = done_tx.send((engine, result));
    });
    reached_rx
        .recv_timeout(Duration::from_secs(5))
        .expect("synthetic verifier was not reached");
    control.cancel();
    resume_tx.send(()).unwrap();
    let (mut engine, result) = done_rx.recv_timeout(Duration::from_secs(10)).expect("verification did not stop");
    assert!(matches!(result, Err(EngineError::Cancelled)));
    assert_eq!(calls.load(std::sync::atomic::Ordering::SeqCst), 1);
    check_next_request(&mut engine, &path, &prompt);
    drop(engine);
    std::fs::remove_file(path).unwrap();
}

struct Placeholder;
impl Executor for Placeholder {
    fn name(&self) -> String {
        "placeholder".into()
    }
    fn forward(&mut self, _: u32, _: usize, _: &[u32], _: Out) -> Result<(), EngineError> {
        unreachable!()
    }
    fn logits(&self) -> &[f32] {
        &[]
    }
    fn hidden(&self) -> &[f32] {
        &[]
    }
}

#[derive(Clone, Debug)]
struct VerifyRecord {
    pos: usize,
    tokens: Vec<u32>,
    predictions: Vec<u32>,
}

struct SlotVerifier {
    inner: Box<dyn Executor>,
    control: Option<RequestControl>,
    records: std::sync::Arc<std::sync::Mutex<Vec<VerifyRecord>>>,
    gate: Option<(mpsc::Sender<()>, mpsc::Receiver<()>)>,
}

impl Executor for SlotVerifier {
    fn name(&self) -> String {
        "synthetic slot verifier".into()
    }
    fn set_request_control(&mut self, control: Option<RequestControl>) {
        self.control = control;
    }
    fn forward(&mut self, token: u32, pos: usize, pages: &[u32], out: Out) -> Result<(), EngineError> {
        self.inner.forward(token, pos, pages, out)
    }
    fn forward_batch(&mut self, tokens: &[u32], pos: usize, pages: &[u32], out: Out) -> Result<(), EngineError> {
        self.inner.forward_batch(tokens, pos, pages, out)
    }
    fn logits(&self) -> &[f32] {
        self.inner.logits()
    }
    fn hidden(&self) -> &[f32] {
        self.inner.hidden()
    }
    fn prefill_chunk_tokens(&self) -> usize {
        self.inner.prefill_chunk_tokens()
    }
    fn forward_verify_argmax(
        &mut self,
        tokens: &[u32],
        pos: usize,
        pages: &[u32],
    ) -> Result<Option<(Vec<u32>, Vec<Vec<f32>>)>, EngineError> {
        let mut predictions = Vec::new();
        let mut hidden = Vec::new();
        for (i, &token) in tokens.iter().enumerate() {
            self.inner.forward(
                token,
                pos + i,
                pages,
                Out {
                    logits: true,
                    hidden: true,
                },
            )?;
            if i == 0 {
                if let Some((reached, resume)) = self.gate.take() {
                    reached.send(()).unwrap();
                    resume.recv_timeout(Duration::from_secs(5)).unwrap();
                }
            }
            if let Some(control) = &self.control {
                control.check()?;
            }
            let argmax = self.inner.logits().iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0 as u32;
            predictions.push(argmax);
            hidden.push(self.inner.hidden().to_vec());
        }
        self.records.lock().unwrap().push(VerifyRecord {
            pos,
            tokens: tokens.to_vec(),
            predictions: predictions.clone(),
        });
        Ok(Some((predictions, hidden)))
    }
}

fn slot_engine(
    path: &std::path::Path,
    gate: Option<(mpsc::Sender<()>, mpsc::Receiver<()>)>,
) -> (NativeEngine, std::sync::Arc<std::sync::Mutex<Vec<VerifyRecord>>>) {
    let mut engine = load(path);
    engine.prompt_lookup = true;
    engine.verify_cap = 3;
    engine.draft_cap = 3;
    let records = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
    let inner = std::mem::replace(&mut engine.exec, Box::new(Placeholder));
    engine.exec = Box::new(SlotVerifier {
        inner,
        control: None,
        records: records.clone(),
        gate,
    });
    (engine, records)
}

fn text_request(prompt: &str) -> GenRequest {
    let mut req = request();
    req.prompt = prompt.to_owned().into();
    req.max_tokens = 10;
    req
}

fn finish_slots(engine: &mut NativeEngine, slots: &mut [ActiveSlot]) {
    for _ in 0..32 {
        if engine.step_slots(slots, |_, _, _| true).unwrap().iter().all(|&done| done) {
            return;
        }
    }
    panic!("synthetic slots did not finish within 32 steps");
}

#[test]
fn bounded_pending_prefill_interleaves_decode_and_retries_cleanly() {
    let path = fixture();
    let mut engine = load(&path);
    let mut first = text_request("abcdef");
    first.max_tokens = 24;
    let second = text_request(&"ghijklm".repeat(12));
    let mut reference = load(&path);
    let expected = [first.clone(), second.clone()].map(|req| {
        reference.clear_kv();
        reference.generate(&req, |_, _| true).unwrap()
    });
    let mut live = vec![engine.open_slot(first).unwrap()];
    assert_eq!(engine.step_slots(&mut live, |_, _, _| true).unwrap(), [false]);
    assert_eq!(live[0].gen_tokens.len(), 1);

    // Cancel a partially evaluated prompt. Its retry must not adopt dirty rows.
    let mut cancelled = second.clone();
    cancelled.control = RequestControl::default();
    let signal = cancelled.control.clone();
    let mut pending = engine.begin_slot_chunked(cancelled).unwrap();
    let budget = crate::batch_prefill_chunk(engine.prefill_chunk_hint(), Some(9));
    assert!(!engine.advance_prefill(&mut pending, budget).unwrap());
    signal.cancel();
    assert!(matches!(engine.advance_prefill(&mut pending, budget), Err(EngineError::Cancelled)));
    engine.abort_pending(pending);

    let mut pending = engine.begin_slot_chunked(second).unwrap();
    pending.defer_drafter();
    let mut steps = 0;
    loop {
        let before = pending.remaining();
        let complete = engine.advance_prefill(&mut pending, budget).unwrap();
        assert!((1..=budget).contains(&(before - pending.remaining())));
        if complete {
            live.push(engine.finish_slot(pending).unwrap());
            break;
        }
        let generated = live[0].gen_tokens.len();
        assert_eq!(engine.step_slots(&mut live, |_, _, _| true).unwrap(), [false]);
        assert_eq!(live[0].gen_tokens.len(), generated + 1);
        steps += 1;
    }
    assert!(steps >= 2);
    finish_slots(&mut engine, &mut live);
    for (slot, expected) in live.into_iter().zip(expected) {
        let actual = engine.close_slot(slot);
        assert_eq!(actual.tokens, expected.tokens);
        assert_eq!(actual.text, expected.text);
        assert_eq!(actual.finish_reason, expected.finish_reason);
    }
    drop(reference);
    drop(engine);
    std::fs::remove_file(path).unwrap();
}

fn boundary_request(engine: &NativeEngine, suffix: &str) -> GenRequest {
    for pad in 0..PAGE_TOKENS {
        let req = text_request(&format!("{}{suffix}", "z".repeat(pad)));
        let len = engine.tokenizer.encode(&req.prompt, true, req.parse_special).len();
        if len % PAGE_TOKENS == PAGE_TOKENS - 2 {
            return req;
        }
    }
    panic!("synthetic tokenizer could not place the prompt near a page boundary");
}

#[test]
#[ignore = "synthetic CPU-only test: set RAPTOR_SLOTS_DRAFT=1 before starting the test process"]
fn two_slot_lookup_verification_matches_plain_after_dirty_rows() {
    assert_eq!(std::env::var("RAPTOR_SLOTS_DRAFT").as_deref(), Ok("1"));
    let path = fixture();
    let mut reference = load(&path);
    let requests = [
        boundary_request(&reference, "abcdefghijklmabcde"),
        boundary_request(&reference, "abcdezzzzzzabcd"),
    ];
    let expected: Vec<_> = requests
        .iter()
        .map(|req| {
            reference.clear_kv();
            reference.generate(req, |_, _| true).unwrap()
        })
        .collect();
    drop(reference);
    let (mut engine, records) = slot_engine(&path, None);
    let mut slots: Vec<_> = requests.iter().cloned().map(|req| engine.open_slot(req).unwrap()).collect();
    finish_slots(&mut engine, &mut slots);
    for (slot, expected) in slots.into_iter().zip(expected) {
        let actual = engine.close_slot(slot);
        assert_eq!(actual.tokens, expected.tokens);
        assert_eq!(actual.text, expected.text);
        assert_eq!(actual.finish_reason, expected.finish_reason);
    }
    let calls = records.lock().unwrap();
    let matches = |r: &VerifyRecord| {
        r.tokens[1..]
            .iter()
            .zip(&r.predictions)
            .take_while(|(draft, target)| draft == target)
            .count()
    };
    assert!(
        calls.iter().any(|r| matches(r) == r.tokens.len() - 1),
        "no fully accepted chain / bonus row"
    );
    assert!(
        calls.iter().any(|r| matches(r) < r.tokens.len() - 1),
        "no rejected chain / correction row"
    );
    assert!(
        calls
            .iter()
            .any(|r| r.pos / PAGE_TOKENS != (r.pos + r.tokens.len() - 1) / PAGE_TOKENS),
        "no verification crossed a KV page boundary"
    );
    drop(calls);
    drop(engine);
    std::fs::remove_file(path).unwrap();
}

#[test]
#[ignore = "synthetic CPU-only test: set RAPTOR_SLOTS_DRAFT=1 before starting the test process"]
fn cancelling_one_slot_during_verify_preserves_the_other_slot() {
    assert_eq!(std::env::var("RAPTOR_SLOTS_DRAFT").as_deref(), Ok("1"));
    let path = fixture();
    let mut reference = load(&path);
    let req0 = boundary_request(&reference, "abcdefghijklmabcde");
    let req1 = boundary_request(&reference, "abcdefghijklmabcde");
    let expected = reference.generate(&req1, |_, _| true).unwrap();
    drop(reference);
    let (reached_tx, reached_rx) = mpsc::channel();
    let (resume_tx, resume_rx) = mpsc::channel();
    let (mut engine, _) = slot_engine(&path, Some((reached_tx, resume_rx)));
    let control = req0.control.clone();
    let slots = vec![engine.open_slot(req0).unwrap(), engine.open_slot(req1).unwrap()];
    let (done_tx, done_rx) = mpsc::channel();
    std::thread::spawn(move || {
        let mut slots = slots;
        finish_slots(&mut engine, &mut slots);
        let _ = done_tx.send((engine, slots));
    });
    reached_rx
        .recv_timeout(Duration::from_secs(5))
        .expect("slot verification was not reached");
    control.cancel();
    resume_tx.send(()).unwrap();
    let (mut engine, mut slots) = done_rx.recv_timeout(Duration::from_secs(10)).expect("slots did not stop");
    engine.abort_slot(slots.remove(0));
    let actual = engine.close_slot(slots.remove(0));
    assert_eq!(actual.tokens, expected.tokens);
    assert_eq!(actual.text, expected.text);
    assert_eq!(actual.finish_reason, expected.finish_reason);
    drop(engine);
    std::fs::remove_file(path).unwrap();
}

fn install_drive(
    engine: &mut NativeEngine,
    req: &GenRequest,
    expected: &[u32],
    directory: &std::path::Path,
    include_first: bool,
) -> (crate::raptor::policy::PriorStore, String, String) {
    let mut context = engine.tokenizer.encode(&req.prompt, true, req.parse_special);
    let mut rules = Vec::new();
    for n in 0..2 {
        context.push(expected[n]);
        if n > 0 || include_first {
            rules.push((context[context.len() - 3..].to_vec(), expected[n + 1..n + 3].to_vec()));
        }
    }
    let target = crate::raptor::Target {
        arch: "llama".into(),
        moe: false,
        vocab: engine.tokenizer.n_vocab(),
        fingerprint: "a".repeat(64),
    };
    let pack: crate::raptor::Pack = serde_json::from_value(serde_json::json!({
        "version": 1,
        "target": target,
        "rules": rules,
    }))
    .unwrap();
    let mut drafter = crate::raptor::Drafter::new(pack, "synthetic");
    let target = drafter.target.fingerprint.clone();
    let key = drafter.pack_key.clone();
    let store = crate::raptor::policy::PriorStore::new(directory);
    drafter.prior_store = Some(store.clone());
    engine.raptor = Some(drafter);
    (store, target, key)
}

fn remove_prior_fixture(directory: &std::path::Path) {
    for name in ["drive-priors.jsonl", "drive-priors.lock"] {
        let path = directory.join(name);
        if path.exists() {
            std::fs::remove_file(path).unwrap();
        }
    }
    std::fs::remove_dir(directory).unwrap();
}

#[test]
#[ignore = "synthetic CPU-only test: set RAPTOR_SLOTS_DRAFT=1 before starting the test process"]
fn two_slot_drive_matches_plain_and_records_independent_priors() {
    assert_eq!(std::env::var("RAPTOR_SLOTS_DRAFT").as_deref(), Ok("1"));
    let path = fixture();
    let directory = path.with_extension("priors");
    let req = text_request("abcdefgh");
    let mut reference = load(&path);
    let expected = reference.generate(&req, |_, _| true).unwrap();
    drop(reference);
    let (mut engine, _) = slot_engine(&path, None);
    let (store, target, key) = install_drive(&mut engine, &req, &expected.tokens, &directory, true);
    let mut slots = vec![engine.open_slot(req.clone()).unwrap(), engine.open_slot(req).unwrap()];
    finish_slots(&mut engine, &mut slots);
    for slot in slots {
        let actual = engine.close_slot(slot);
        assert_eq!(actual.tokens, expected.tokens);
        assert_eq!(actual.text, expected.text);
        assert!(actual.timings.drafts.drive.proposed >= 2);
        assert!(actual.timings.drafts.drive.accepted >= 2);
    }
    let (_, prior) = store.start(&target, &key).unwrap();
    assert_eq!(prior.unwrap().observations, 2);
    drop(engine);
    std::fs::remove_file(path).unwrap();
    remove_prior_fixture(&directory);
}

#[test]
#[ignore = "synthetic CPU-only test: set RAPTOR_SLOTS_DRAFT=1 before starting the test process"]
fn drive_prior_survives_solo_slot_solo_handover_once() {
    assert_eq!(std::env::var("RAPTOR_SLOTS_DRAFT").as_deref(), Ok("1"));
    let path = fixture();
    let directory = path.with_extension("priors");
    let req = text_request("abcdefgh");
    let mut reference = load(&path);
    let expected = reference.generate(&req, |_, _| true).unwrap();
    drop(reference);
    let (mut engine, _) = slot_engine(&path, None);
    let (store, target, key) = install_drive(&mut engine, &req, &expected.tokens, &directory, false);
    let generated = engine.generate_yielding(&req, |_, _| true, &|| true).unwrap();
    let mut slot = match generated {
        Generated::Slot(slot) => *slot,
        Generated::Done(_) => panic!("synthetic request did not hand over to a slot"),
    };
    for _ in 0..4 {
        if slot.counts.drive.proposed > 0 || slot.done {
            break;
        }
        engine.step_slots(std::slice::from_mut(&mut slot), |_, _, _| true).unwrap();
    }
    assert!(slot.counts.drive.proposed > 0, "Drive did not verify during the slot segment");
    assert!(!slot.done);
    assert!(
        store.start(&target, &key).unwrap().1.is_none(),
        "handover published the in-progress prior"
    );
    let generated = engine.resume_solo(slot, &req, |_, _| true, &|| false).unwrap();
    let actual = engine.finished(generated);
    assert_eq!(actual.tokens, expected.tokens);
    assert_eq!(actual.text, expected.text);
    let (_, prior) = store.start(&target, &key).unwrap();
    assert_eq!(prior.unwrap().observations, 1);
    drop(engine);
    std::fs::remove_file(path).unwrap();
    remove_prior_fixture(&directory);
}
