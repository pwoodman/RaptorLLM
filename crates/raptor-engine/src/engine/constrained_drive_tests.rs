use super::super::control_tests::{fixture, load, request, run};
use super::super::*;
use std::sync::atomic::{AtomicUsize, Ordering};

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

struct SerialVerifier {
    inner: Box<dyn Executor>,
    calls: Arc<AtomicUsize>,
    partial_rollbacks: Arc<AtomicUsize>,
    continuations: Arc<AtomicUsize>,
    last_verify: Option<(usize, Vec<u32>, Vec<u32>)>,
    resume_pos: Option<usize>,
}

impl SerialVerifier {
    fn check_resume(&mut self, pos: usize) {
        if let Some(expected) = self.resume_pos.take() {
            assert_eq!(pos, expected, "continuation must overwrite the first rejected KV position");
            self.continuations.fetch_add(1, Ordering::SeqCst);
        }
    }
}

impl Executor for SerialVerifier {
    fn name(&self) -> String {
        "synthetic serial verifier".into()
    }
    fn set_request_control(&mut self, control: Option<RequestControl>) {
        self.inner.set_request_control(control);
    }
    fn forward(&mut self, token: u32, pos: usize, pages: &[u32], out: Out) -> Result<(), EngineError> {
        self.check_resume(pos);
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
        let Some((mut rows, hidden)) = self.forward_verify_logits(tokens, pos, pages)? else {
            return Ok(None);
        };
        let mut sampler = Sampler::new(crate::sampler::SamplerParams::greedy());
        let predictions = rows.iter_mut().map(|row| sampler.sample(row)).collect();
        Ok(Some((predictions, hidden)))
    }
    fn forward_verify_logits(
        &mut self,
        tokens: &[u32],
        pos: usize,
        pages: &[u32],
    ) -> Result<Option<(Vec<Vec<f32>>, Vec<Vec<f32>>)>, EngineError> {
        self.check_resume(pos);
        self.calls.fetch_add(1, Ordering::SeqCst);
        let mut rows = Vec::new();
        let mut hidden = Vec::new();
        for (offset, &token) in tokens.iter().enumerate() {
            self.inner.forward(
                token,
                pos + offset,
                pages,
                Out {
                    logits: true,
                    hidden: true,
                },
            )?;
            rows.push(self.inner.logits().to_vec());
            hidden.push(self.inner.hidden().to_vec());
        }
        self.last_verify = Some((pos, tokens.to_vec(), pages.to_vec()));
        Ok(Some((rows, hidden)))
    }
    fn restore_recurrent_to(&mut self, k: usize) -> Result<(), EngineError> {
        let (pos, tokens, pages) = self
            .last_verify
            .take()
            .ok_or_else(|| EngineError::Backend("rollback without a verification".into()))?;
        if k >= tokens.len() {
            return Err(EngineError::Backend("rollback outside the verified rows".into()));
        }
        // This fixture is causal pure attention: later KV slots are invisible and overwritten on continuation.
        for (offset, &token) in tokens[..=k].iter().enumerate() {
            self.inner.forward(
                token,
                pos + offset,
                &pages,
                Out {
                    logits: true,
                    hidden: true,
                },
            )?;
        }
        self.resume_pos = Some(pos + k + 1);
        if k > 0 {
            self.partial_rollbacks.fetch_add(1, Ordering::SeqCst);
        }
        Ok(())
    }
}

fn install_drive(engine: &mut NativeEngine, prompt: &[u32], expected: &[u32], mismatch: bool) {
    let mut context = prompt.to_vec();
    let mut rules = Vec::new();
    for n in 0..expected.len().saturating_sub(2) {
        context.push(expected[n]);
        let second = if mismatch { (expected[n + 2] + 7) % 40 } else { expected[n + 2] };
        rules.push((context[context.len() - 3..].to_vec(), vec![expected[n + 1], second]));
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
    engine.raptor = Some(crate::raptor::Drafter::new(pack, "synthetic"));
}

#[test]
#[ignore = "synthetic CPU test: set RAPTOR_LOGPROBS_DRAFTS=1 and RAPTOR_THINKING_DRAFTS=1"]
fn native_mtp_presence_does_not_hide_eligible_drive() {
    assert_eq!(std::env::var("RAPTOR_LOGPROBS_DRAFTS").as_deref(), Ok("1"));
    assert_eq!(std::env::var("RAPTOR_THINKING_DRAFTS").as_deref(), Ok("1"));
    let path = fixture();
    let prompt = [1, 25, 27, 29, 6];
    for thinking in [false, true] {
        for temperature in [0.0, 0.1] {
            for mismatch in [false, true] {
                let mut req = request();
                req.max_tokens = 12;
                req.sampler.temperature = temperature;
                req.sampler.seed = 42;
                req.logprobs = (!thinking).then_some(4);
                req.thinking = thinking.then_some(ThinkingCfg { max_tokens: 4 });
                let mut reference = load(&path);
                let expected = run(&mut reference, &req, &prompt).unwrap();
                drop(reference);
                assert!(expected.tokens.len() >= 6);
                let mut engine = load(&path);
                engine.prompt_lookup = true;
                engine.native_mtp = true;
                engine.verify_cap = 3;
                engine.draft_cap = 3;
                install_drive(&mut engine, &prompt, &expected.tokens, mismatch);
                let calls = Arc::new(AtomicUsize::new(0));
                let partial_rollbacks = Arc::new(AtomicUsize::new(0));
                let continuations = Arc::new(AtomicUsize::new(0));
                let inner = std::mem::replace(&mut engine.exec, Box::new(Placeholder));
                engine.exec = Box::new(SerialVerifier {
                    inner,
                    calls: calls.clone(),
                    partial_rollbacks: partial_rollbacks.clone(),
                    continuations: continuations.clone(),
                    last_verify: None,
                    resume_pos: None,
                });
                let actual = run(&mut engine, &req, &prompt).unwrap();
                assert!(calls.load(Ordering::SeqCst) > 0, "Drive did not invoke target verification");
                assert!(actual.timings.drafts.drive.proposed > 0, "Drive proposed no verified tokens");
                assert!(actual.timings.drafts.drive.accepted > 0, "fixture did not exercise acceptance");
                if mismatch {
                    assert!(actual.timings.drafts.drive.accepted < actual.timings.drafts.drive.proposed);
                    assert!(partial_rollbacks.load(Ordering::SeqCst) > 0, "no partial rollback was exercised");
                    assert!(
                        continuations.load(Ordering::SeqCst) > 0,
                        "no continuation after rollback was exercised"
                    );
                }
                assert_eq!(actual.tokens, expected.tokens);
                assert_eq!(actual.text, expected.text);
                assert_eq!(actual.finish_reason, expected.finish_reason);
                assert_eq!(actual.logprobs.len(), expected.logprobs.len());
                for (a, b) in actual.logprobs.iter().zip(&expected.logprobs) {
                    assert_eq!((a.token, &a.bytes), (b.token, &b.bytes));
                    assert!((a.logprob - b.logprob).abs() < 1e-6);
                    assert_eq!(a.top.len(), b.top.len());
                    for (x, y) in a.top.iter().zip(&b.top) {
                        assert_eq!((x.0, &x.1), (y.0, &y.1));
                        assert!((x.2 - y.2).abs() < 1e-6);
                    }
                }
            }
        }
    }
    std::fs::remove_file(path).unwrap();
}
