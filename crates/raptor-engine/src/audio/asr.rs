//! Speech model selection, timed text assembly and the audio policy ABI.
use super::{cohere::CohereEngine, parakeet::ParakeetEngine, qwen3::Qwen3AsrEngine, whisper::WhisperEngine};
use crate::{engine::BackendKind, exec::EngineError};
use raptor_gguf::GgufFile;
use std::path::{Path, PathBuf};

const RATE: usize = 16_000;

#[derive(Debug, Clone, PartialEq)]
pub struct AsrSegment {
    /// Time of the first piece in seconds.
    pub start: f32,
    /// End of the last spoken piece in seconds.
    pub end: f32,
    pub text: String,
}

#[derive(Debug, Clone, Default)]
pub struct Transcript {
    pub text: String,
    /// Detected language code, if available.
    pub language: Option<String>,
    pub segments: Vec<AsrSegment>,
    /// Includes silences skipped during inference.
    pub duration: f32,
}

pub(crate) use policy::{is_looping, is_silent, piece_bytes};

#[cfg(feature = "blood")]
mod policy {
    use raptor_blood::checked;

    unsafe extern "C" {
        fn raptor_asr_silent(samples: *const f32, n: usize) -> bool;
        fn raptor_asr_looping(ids: *const u32, n: usize) -> bool;
        fn raptor_asr_piece(token: *const u8, n: usize, output: *mut u8, room: usize) -> u64;
        fn raptor_asr_cut(span: *const f32, n: usize) -> u64;
        fn raptor_asr_boundary(previous: *const u8, n: usize, spaced: bool, gap: f32) -> bool;
    }

    pub(crate) fn is_silent(audio: &[f32]) -> bool {
        // SAFETY: Blood borrows the sample slice for the duration of this call.
        checked(unsafe { raptor_asr_silent(audio.as_ptr(), audio.len()) })
    }

    pub(crate) fn is_looping(tokens: &[u32]) -> bool {
        // SAFETY: the ID count is in u32 elements and the decoder retains ownership.
        checked(unsafe { raptor_asr_looping(tokens.as_ptr(), tokens.len()) })
    }

    pub(crate) fn piece_bytes(token: &str) -> Vec<u8> {
        let mut bytes = vec![0; token.len()];
        // SAFETY: the output is exclusive and has room for the unmodified token.
        let size = checked(unsafe { raptor_asr_piece(token.as_ptr(), token.len(), bytes.as_mut_ptr(), bytes.len()) });
        assert!(size <= bytes.len() as u64);
        bytes.truncate(size as usize);
        bytes
    }

    pub(super) fn cut(span: &[f32]) -> usize {
        // SAFETY: only a borrowed span is passed. The caller verifies forward progress.
        checked(unsafe { raptor_asr_cut(span.as_ptr(), span.len()) }) as usize
    }

    pub(super) fn boundary(bytes: &[u8], space: bool, pause: f32) -> bool {
        // SAFETY: byte fragments can be invalid UTF-8. The borrowed buffer cannot move during the call.
        checked(unsafe { raptor_asr_boundary(bytes.as_ptr(), bytes.len(), space, pause) })
    }
}

#[cfg(not(feature = "blood"))]
mod policy {
    pub(crate) fn is_silent(audio: &[f32]) -> bool {
        !audio.iter().any(|sample| !sample.is_finite() || sample.abs() >= 0.0005)
    }

    pub(crate) fn is_looping(tokens: &[u32]) -> bool {
        if tokens.len() < 32 {
            return false;
        }
        let threshold = (tokens.len() - 2) as f32 * 0.4;
        let mut seen = std::collections::HashSet::new();
        for row in tokens.windows(3) {
            if seen.insert([row[0], row[1], row[2]]) && seen.len() as f32 >= threshold {
                return false;
            }
        }
        true
    }

    pub(crate) fn piece_bytes(token: &str) -> Vec<u8> {
        if matches!(token.as_bytes(), [b'<', b'0', b'x', _, _, b'>']) {
            if let Ok(byte) = u8::from_str_radix(&token[3..5], 16) {
                return vec![byte];
            }
        }
        token.replace('▁', " ").into_bytes()
    }

    pub(super) fn cut(span: &[f32]) -> usize {
        const WINDOW: usize = super::RATE / 10;
        let mut pos = span.len() - span.len() / 4;
        let mut winner: Option<(f32, usize)> = None;
        while span.len() - pos > WINDOW {
            let power = span[pos..pos + WINDOW].iter().fold(0.0f32, |sum, v| sum + v * v);
            if winner.is_none_or(|(best, _)| power.total_cmp(&best).is_lt()) {
                winner = Some((power, pos + WINDOW / 2));
            }
            pos += WINDOW / 2;
        }
        winner.map_or(span.len(), |(_, mid)| mid)
    }

    pub(super) fn boundary(bytes: &[u8], space: bool, pause: f32) -> bool {
        match bytes {
            [.., 0xe3, 0x80, 0x82] | [.., 0xef, 0xbc, 0x9f | 0x81] => true,
            [.., b'.' | b'!' | b'?'] | [.., 0xe2, 0x80, 0xa6] => space,
            _ => space && pause > 2.0,
        }
    }
}

pub(crate) fn split_at_pauses(mut audio: &[f32], limit: usize) -> Vec<&[f32]> {
    let mut parts = Vec::new();
    while audio.len() > limit {
        let samples = policy::cut(&audio[..limit]);
        assert!((1..=limit).contains(&samples));
        parts.push(&audio[..samples]);
        audio = &audio[samples..];
    }
    parts.push(audio);
    parts
}

#[derive(Default)]
struct Sentence {
    bytes: Vec<u8>,
    start: f32,
    end: f32,
}

impl Sentence {
    fn flush(&mut self, output: &mut Vec<(f32, f32, String)>) {
        let decoded = String::from_utf8_lossy(&self.bytes);
        let text = decoded.trim();
        if !text.is_empty() {
            output.push((self.start, self.end, text.to_owned()));
        }
        self.bytes.clear();
    }
}

pub(crate) fn sentences<'a>(pieces: impl Iterator<Item = (f32, f32, &'a [u8])>) -> Vec<(f32, f32, String)> {
    let mut pending = Sentence::default();
    let mut output = Vec::new();
    for (begin, finish, bytes) in pieces.filter(|(_, _, data)| !data.is_empty()) {
        if !pending.bytes.is_empty() && policy::boundary(&pending.bytes, bytes[0] == b' ', begin - pending.end) {
            pending.flush(&mut output);
        }
        if pending.bytes.is_empty() {
            pending.start = begin;
            pending.end = finish;
        } else if !std::str::from_utf8(bytes).is_ok_and(|s| !s.contains(char::is_alphanumeric)) {
            // Byte fragments can complete a letter. Delayed punctuation cannot extend speech.
            pending.end = finish;
        }
        pending.bytes.extend_from_slice(bytes);
    }
    pending.flush(&mut output);
    output
}

fn projector_name(file: &Path) -> bool {
    matches!(file.file_name().and_then(|name| name.to_str()), Some(name) if name.starts_with("mmproj") && name.ends_with(".gguf"))
}

/// Select the lexically first projector in the model's own directory.
pub fn find_mmproj(model: &Path) -> Option<PathBuf> {
    std::fs::read_dir(model.parent()?)
        .ok()?
        .filter_map(Result::ok)
        .map(|item| item.path())
        .filter(|path| projector_name(path))
        .min()
}

pub enum AsrEngine {
    Qwen3(Box<Qwen3AsrEngine>),
    Whisper(Box<WhisperEngine>),
    Parakeet(Box<ParakeetEngine>),
    Cohere(Box<CohereEngine>),
}

impl AsrEngine {
    pub fn load(model: &Path, mmproj: Option<&Path>, backend: BackendKind) -> Result<Self, EngineError> {
        let file = GgufFile::open(model).map_err(|err| EngineError::Gguf(err.to_string()))?;
        let accelerated = !matches!(backend, BackendKind::CpuAvx2);
        Ok(match file.architecture() {
            Some("cohere_v2") => Self::Cohere(Box::new(CohereEngine::load(model, accelerated)?)),
            Some("whisper") => Self::Whisper(Box::new(WhisperEngine::load(model, accelerated)?)),
            Some("parakeet") => Self::Parakeet(Box::new(ParakeetEngine::load(model, accelerated)?)),
            _ => {
                let Some(projector) = mmproj else {
                    return Err(EngineError::Unsupported("this speech model needs its mmproj file".into()));
                };
                Self::Qwen3(Box::new(Qwen3AsrEngine::load_with_backend(model, projector, backend)?))
            }
        })
    }

    pub fn backend_name(&self) -> String {
        match self {
            Self::Cohere(model) => model.backend_name().into(),
            Self::Parakeet(model) => model.backend_name().into(),
            Self::Whisper(model) => model.backend_name().into(),
            Self::Qwen3(model) => model.decoder.backend_name().to_string(),
        }
    }

    /// Accepts mono PCM at 16 kHz. Decoders with language hints accept ISO 639-1 codes.
    pub fn transcribe(&mut self, samples: &[f32], language: Option<&str>) -> Result<Transcript, EngineError> {
        match self {
            Self::Cohere(model) => model.transcribe(samples, language),
            Self::Parakeet(model) => model.transcribe(samples),
            Self::Whisper(model) => model.transcribe(samples, language),
            Self::Qwen3(model) => transcribe_chunks(samples, |chunk, budget| model.transcribe_samples(chunk, budget)),
        }
    }
}

fn seconds(samples: usize) -> f32 {
    samples as f32 / RATE as f32
}

fn transcribe_chunks(
    audio: &[f32],
    mut decode: impl FnMut(&[f32], usize) -> Result<String, EngineError>,
) -> Result<Transcript, EngineError> {
    let mut transcript = Transcript {
        duration: seconds(audio.len()),
        ..Transcript::default()
    };
    let mut elapsed = 0;
    for chunk in split_at_pauses(audio, 120 * RATE) {
        let start = seconds(elapsed);
        elapsed += chunk.len();
        if !is_silent(chunk) {
            let response = decode(chunk, 64 + (chunk.len() / RATE) * 12)?;
            transcript.append_response(&response, start, seconds(elapsed));
        }
    }
    Ok(transcript)
}

impl Transcript {
    fn append_response(&mut self, response: &str, start: f32, end: f32) {
        let text = match response.split_once("<asr_text>") {
            Some((header, body)) => {
                if self.language.is_none() {
                    self.language = header
                        .trim()
                        .strip_prefix("language ")
                        .map(str::trim)
                        .filter(|code| !matches!(*code, "" | "None"))
                        .map(String::from);
                }
                body
            }
            None => response,
        }
        .trim();
        if text.is_empty() {
            return;
        }
        if !self.text.is_empty() {
            self.text.push(' ');
        }
        self.text.push_str(text);
        self.segments.push(AsrSegment {
            text: text.into(),
            start,
            end,
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn long_recordings_are_cut_in_pauses() {
        let limit = 10 * RATE;
        let mut audio = vec![0.5; 25 * RATE];
        for center in [9 * RATE, 18 * RATE] {
            audio[center..center + 1600].fill(0.0);
        }
        let chunks = split_at_pauses(&audio, limit);
        assert_eq!(chunks.len(), 3);
        assert_eq!(chunks[0].len(), 9 * RATE + 800);
        assert_eq!(chunks[1].len(), 9 * RATE);
        assert!(chunks.iter().all(|chunk| chunk.len() <= limit));
        assert_eq!(chunks.concat(), audio);
        assert_eq!(split_at_pauses(&audio[..10], 100), [&audio[..10]]);
        assert_eq!(policy::cut(&audio[..6400]), 6400);
        assert_eq!(policy::cut(&audio[..9600]), 8000);
    }

    #[test]
    fn tokens_become_sentences() {
        let bytes: Vec<_> = ["▁Hel", "lo", ".", "", "▁You", "?", "▁You", "。", "好", "！", "<0xC3>", "<0xA9>"]
            .into_iter()
            .map(piece_bytes)
            .collect();
        let spans = [
            (0., 0.1),
            (0.1, 0.4),
            (0.8, 0.9),
            (0.9, 1.),
            (1.6, 2.),
            (2., 2.1),
            (8., 8.1),
            (8.1, 8.2),
            (8.3, 8.4),
            (8.4, 8.5),
            (9., 9.1),
            (9.1, 9.2),
        ];
        let result = sentences(spans.into_iter().zip(&bytes).map(|((a, b), piece)| (a, b, piece.as_slice())));
        assert_eq!(
            result,
            [
                (0.0, 0.4, "Hello.".into()),
                (1.6, 2.0, "You?".into()),
                (8., 8.1, "You。".into()),
                (8.3, 8.4, "好！".into()),
                (9., 9.2, "é".into()),
            ]
        );
        let pieces: [(f32, f32, &[u8]); 5] = [
            (0., 1., b" a"),
            (3., 4., b" b"),
            (6.1, 7., b" c"),
            (10., 11., b"d"),
            (11., 12., &[0xff]),
        ];
        assert_eq!(sentences(pieces.into_iter()), [(0., 4., "a b".into()), (6.1, 12., "cd�".into())]);
        assert!(policy::boundary("？".as_bytes(), false, 0.0));
        assert!(!policy::boundary("…".as_bytes(), false, 5.0));
        assert!(policy::boundary("…".as_bytes(), true, 0.0));
    }

    #[test]
    fn preserve_byte_escapes_and_projector_matching() {
        for n in 0..=255u8 {
            assert_eq!(piece_bytes(&format!("<0x{n:02X}>")), [n]);
            assert_eq!(piece_bytes(&format!("<0x{n:02x}>")), [n]);
        }
        assert_eq!(piece_bytes("<0x+a>"), [10]);
        for literal in ["", "<0Xff>", "<0x1>", "<0x123>", "<0xé>", "<0xGG>", "x<0x20>"] {
            assert_eq!(piece_bytes(literal), literal.as_bytes());
        }
        assert_eq!(piece_bytes("▁a▁b▁"), b" a b ");
        for yes in ["mmproj.gguf", "mmproj-a.gguf", "mmproj世.gguf"] {
            assert!(projector_name(Path::new(yes)));
        }
        for no in ["MMPROJ.gguf", "mmproj.GGUF", "xmmproj.gguf", "mmproj.gguf.tmp", "mmproj/model.gguf"] {
            assert!(!projector_name(Path::new(no)));
        }
    }

    #[test]
    fn speech_decisions_include_exact_thresholds() {
        assert!(is_silent(&[]));
        assert!(is_silent(&[-0.00049, 0.00049]));
        for loud in [0.0005, -0.0005, f32::NAN, f32::INFINITY] {
            assert!(!is_silent(&[0.0, loud]));
        }
        assert!(!is_looping(&[1; 31]));
        for period in [1, 11, 12, 13] {
            let sequence = (0..32).map(|j| (j % period) << 24).collect::<Vec<u32>>();
            assert_eq!(is_looping(&sequence), period < 12);
        }
    }

    #[test]
    fn qwen_preserves_silent_time_budget_and_first_language() {
        let mut pcm = vec![0.; 120 * RATE + 1];
        pcm[120 * RATE] = 0.01;
        let mut calls = 0;
        let mut transcript = transcribe_chunks(&pcm, |part, budget| {
            calls += 1;
            assert_eq!(part.len(), 30 * RATE - 799);
            assert_eq!(budget, 64 + 29 * 12);
            Ok(" language None <asr_text> one ".into())
        })
        .unwrap();
        assert_eq!(calls, 1);
        assert_eq!(transcript.duration, seconds(pcm.len()));
        assert_eq!(transcript.segments[0].start, 90.05);
        assert_eq!(transcript.segments[0].end, transcript.duration);
        assert_eq!(transcript.language, None);
        transcript.append_response("language   es  <asr_text>  ", 121., 122.);
        transcript.append_response("language en<asr_text> dos<asr_text>", 122., 123.);
        transcript.append_response(" language fr ", 123., 124.);
        assert_eq!(transcript.text, "one dos<asr_text> language fr");
        assert_eq!(transcript.language.as_deref(), Some("es"));
        assert_eq!(transcript.segments.len(), 3);
    }
}
