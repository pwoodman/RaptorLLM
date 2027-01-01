//! Align text, spatial patches and causal audio on one paged decoder timeline.
use super::*;
use crate::vision::VisionEmbeds;
use std::sync::Arc;

pub fn audio_pad_token(arch: &str) -> Option<&'static str> {
    crate::arch::arch_spec(arch)?.audio_pad_token
}
pub fn image_pad_token(arch: &str) -> &'static str {
    crate::arch::arch_spec(arch)
        .map(|spec| spec.image_pad_token)
        .unwrap_or("<|image_pad|>")
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Clip {
    marker: u32,
    padding: u32,
    count: usize,
    extent: usize,
    identity: u64,
}

#[repr(C)]
#[derive(Default, Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct ImageSpan {
    first: usize,
    limit: usize,
    clock: usize,
    next: usize,
}

impl ImageSpan {
    pub(super) fn delta(&self) -> i64 {
        self.next as i64 - self.limit as i64
    }
    fn coords(&self, patch: usize, columns: Option<usize>) -> [i32; 3] {
        let t = self.clock as i32;
        match columns {
            None => [t + patch as i32; 3],
            Some(n) => [t, t + (patch / n) as i32, t + (patch % n) as i32],
        }
    }
}

#[cfg(feature = "blood")]
fn layout(
    text: &[u32],
    image: u32,
    audio: u32,
    base: u32,
    clips: &[Clip],
    spans: &mut [ImageSpan],
    tokens: &mut [u32],
    keys: &mut [u32],
) -> bool {
    unsafe extern "C" {
        fn raptor_media_layout(
            text: *const u32,
            n: usize,
            image: u32,
            audio: u32,
            base: u32,
            clips: *const Clip,
            c: usize,
            spans: *mut ImageSpan,
            s: usize,
            tokens: *mut u32,
            t: usize,
            keys: *mut u32,
            k: usize,
        ) -> bool;
    }
    // SAFETY: Clip and ImageSpan are C records on our 64-bit targets. Each span
    // is live for the synchronous call and the three destinations are disjoint.
    raptor_blood::checked(unsafe {
        raptor_media_layout(
            text.as_ptr(),
            text.len(),
            image,
            audio,
            base,
            clips.as_ptr(),
            clips.len(),
            spans.as_mut_ptr(),
            spans.len(),
            tokens.as_mut_ptr(),
            tokens.len(),
            keys.as_mut_ptr(),
            keys.len(),
        )
    })
}
#[cfg(not(feature = "blood"))]
fn layout(
    text: &[u32],
    image: u32,
    audio: u32,
    base: u32,
    clips: &[Clip],
    spans: &mut [ImageSpan],
    tokens: &mut [u32],
    keys: &mut [u32],
) -> bool {
    if base > 0xc0000000 || clips.len() != spans.len() || keys.len() != tokens.len() {
        return false;
    }
    let mut media = clips.iter().zip(spans);
    let (mut slot, mut instant) = (0, 0);
    for &id in text {
        if slot >= tokens.len() {
            return false;
        }
        if id != image && id != audio {
            tokens[slot] = id;
            keys[slot] = id;
            slot += 1;
            instant += 1;
            continue;
        }
        let Some((clip, span)) = media.next() else { return false };
        if clip.marker != id || !(1..=clip.count).contains(&clip.extent) || clip.count > tokens.len() - slot {
            return false;
        }
        let limit = slot + clip.count;
        *span = ImageSpan {
            first: slot,
            limit,
            clock: instant,
            next: instant + clip.extent,
        };
        tokens[slot..limit].fill(id);
        for (index, key) in keys[slot..limit].iter_mut().enumerate() {
            // SplitMix64 finalizer for compatibility with existing prefix identifiers.
            let seed = clip.identity ^ (index as u64).wrapping_mul(0x9e3779b97f4a7c15);
            let z = [(30, 0xbf58476d1ce4e5b9), (27, 0x94d049bb133111eb)]
                .into_iter()
                .fold(seed, |a, (shift, k)| (a ^ (a >> shift)).wrapping_mul(k));
            *key = base + (((z ^ (z >> 31)) & 0x3fffffff) as u32);
        }
        slot = limit;
        instant = span.next;
    }
    slot == tokens.len() && media.next().is_none()
}

fn check_rows(rows: &[Vec<f32>], width: usize) -> Result<(), EngineError> {
    if let Some(row) = rows.iter().find(|row| row.len() != width) {
        return Err(EngineError::Context(format!(
            "media embedding has {} columns, expected {width}",
            row.len()
        )));
    }
    Ok(())
}

fn check_clip(item: &VisionEmbeds, taps: usize, linear: bool, width: usize) -> Result<(), EngineError> {
    let n = item.main.len();
    if n == 0 || (!linear && item.grid.0.checked_mul(item.grid.1) != Some(n)) {
        return Err(EngineError::Context("invalid media embedding grid".into()));
    }
    if item.deepstack.len() != taps || item.deepstack.iter().any(|layer| layer.len() != n) {
        return Err(EngineError::Unsupported(format!(
            "expected {taps} DeepStack taps with {n} rows each"
        )));
    }
    for layer in &item.deepstack {
        check_rows(layer, width)?;
    }
    check_rows(&item.main, width)
}
const SKIP: Out = Out {
    logits: false,
    hidden: false,
};
const PREDICT: Out = Out {
    logits: true,
    hidden: false,
};
type HiddenTail = Option<(usize, Vec<Vec<f32>>)>;

impl NativeEngine {
    pub(super) fn expand_image_tokens(
        &self,
        text: &mut Vec<u32>,
        images: &[Arc<VisionEmbeds>],
    ) -> Result<(Vec<ImageSpan>, Vec<u32>), EngineError> {
        let model = &self.cfg;
        let linear = model.image_linear_positions();
        if (!linear && model.rope_sections.is_none()) || (model.is_hybrid && model.arch != "qwen4exp") {
            return Err(EngineError::Unsupported("this model does not take image input".into()));
        }
        let marker = image_pad_token(&model.arch);
        let photo = self
            .tokenizer
            .token_id(marker)
            .ok_or_else(|| EngineError::Unsupported(format!("model has no {marker} token")))?;
        let sound = audio_pad_token(&model.arch).and_then(|name| self.tokenizer.token_id(name));
        let mut clips = Vec::with_capacity(images.len());
        let mut length = text.len();
        for item in images {
            check_clip(item, model.n_deepstack, linear, model.n_embd)?;
            let count = item.main.len();
            let marker = if item.audio {
                sound.ok_or_else(|| EngineError::Unsupported("this model does not take audio input".into()))?
            } else {
                photo
            };
            let extent = if linear { count } else { item.grid.0.max(item.grid.1) };
            clips.push(Clip {
                marker,
                padding: 0,
                count,
                extent,
                identity: item.key,
            });
            length = length.saturating_add(count - 1);
        }
        if length >= self.max_ctx || length > i32::MAX as usize {
            return Err(EngineError::Context(format!(
                "expanded prompt of {length} tokens exceeds context {}",
                self.max_ctx
            )));
        }
        let base = u32::try_from(model.n_vocab)
            .ok()
            .and_then(|n| n.checked_add(1))
            .ok_or_else(|| EngineError::Unsupported("no cache key space for media".into()))?;
        let mut spans = vec![ImageSpan::default(); clips.len()];
        let mut ids = vec![0; length];
        let mut keys = vec![0; length];
        if !layout(text, photo, sound.unwrap_or(photo), base, &clips, &mut spans, &mut ids, &mut keys) {
            return Err(EngineError::Context(
                "media markers must match the number and order of the supplied images and audio clips".into(),
            ));
        }
        *text = ids;
        Ok((spans, keys))
    }

    // Advance over the ordered spans once, including when a saved prefix
    // ends inside a media item or covers several complete items.
    pub(super) fn prefill_with_images(
        &mut self,
        tokens: &[u32],
        spans: &[ImageSpan],
        images: &[Arc<VisionEmbeds>],
        pages: &[u32],
        from: usize,
        want_hidden: bool,
    ) -> Result<HiddenTail, EngineError> {
        let mut cursor = from;
        let mut delta = 0;
        for (span, clip) in spans.iter().zip(images) {
            if cursor < span.first {
                self.exec.set_rope_delta(delta)?;
                self.exec.forward_batch(&tokens[cursor..span.first], cursor, pages, SKIP)?;
                cursor = span.first;
            }
            if cursor < span.limit {
                let patches = cursor - span.first..clip.main.len();
                let columns = (!self.cfg.image_linear_positions()).then_some(clip.grid.1);
                let coords: Vec<_> = patches.clone().map(|i| span.coords(i, columns)).collect();
                let auxiliary: Vec<Vec<&[f32]>> = patches
                    .clone()
                    .map(|i| clip.deepstack.iter().map(|t| t[i].as_slice()).collect())
                    .collect();
                let raw = &clip.main[patches];
                let normalized;
                let rows = if self.cfg.embd_norm {
                    normalized = raw
                        .iter()
                        .map(|r| {
                            let mut y = vec![0.; r.len()];
                            crate::nn::normalize(r, &[], &[], self.cfg.eps, &mut y);
                            y
                        })
                        .collect::<Vec<_>>();
                    normalized.as_slice()
                } else {
                    raw
                };
                let views: Vec<_> = rows.iter().map(Vec::as_slice).collect();
                let last = span.limit == tokens.len();
                self.exec.set_media_audio(clip.audio);
                let status = self.exec.forward_image_batch(
                    &views,
                    &auxiliary,
                    cursor,
                    &coords,
                    pages,
                    Out {
                        logits: last,
                        hidden: last && want_hidden,
                    },
                );
                self.exec.set_media_audio(false);
                status?;
                cursor = span.limit;
            }
            delta = span.delta();
        }
        self.exec.set_rope_delta(delta)?;
        let suffix = &tokens[cursor..];
        if want_hidden && suffix.len() > 1 {
            let states = self.exec.forward_batch_collect_hiddens_tail(suffix, cursor, pages, 256)?;
            return Ok(Some((cursor, states)));
        }
        if !suffix.is_empty() {
            self.exec.forward_batch(
                suffix,
                cursor,
                pages,
                Out {
                    logits: true,
                    hidden: want_hidden,
                },
            )?;
        }
        Ok(None)
    }
    pub fn generate_image_greedy(
        &mut self,
        prefix: &[u32],
        image: &VisionEmbeds,
        suffix: &[u32],
        budget: usize,
    ) -> Result<String, EngineError> {
        check_clip(image, self.cfg.n_deepstack, false, self.cfg.n_embd)?;
        self.decode_media(prefix, &image.main, Some(image), suffix, budget)
    }

    pub fn generate_multimodal_greedy(
        &mut self,
        prefix: &[u32],
        audio: &[Vec<f32>],
        suffix: &[u32],
        budget: usize,
    ) -> Result<String, EngineError> {
        check_rows(audio, self.cfg.n_embd)?;
        self.decode_media(prefix, audio, None, suffix, budget)
    }

    fn decode_media(
        &mut self,
        prefix: &[u32],
        rows: &[Vec<f32>],
        image: Option<&VisionEmbeds>,
        suffix: &[u32],
        budget: usize,
    ) -> Result<String, EngineError> {
        let first = prefix.len();
        let end = first.saturating_add(rows.len());
        let total = end.saturating_add(suffix.len());
        if total >= self.max_ctx || total == 0 || total > i32::MAX as usize {
            return Err(EngineError::Context(format!(
                "invalid multimodal prompt length {total} for context {}",
                self.max_ctx
            )));
        }
        self.exec.reset_recurrent()?;
        let mut pages = Vec::new();
        let outcome = (|| {
            for slot in 0..total {
                ensure_page(&mut self.pager, &mut pages, slot)?;
            }
            let mode = |slot| if slot + 1 == total { PREDICT } else { SKIP };
            for (i, &token) in prefix.iter().enumerate() {
                self.exec.forward(token, i, &pages, mode(i))?;
            }
            if let Some(photo) = image {
                let span = ImageSpan {
                    first,
                    limit: end,
                    clock: first,
                    next: first + photo.grid.0.max(photo.grid.1),
                };
                for (i, row) in rows.iter().enumerate() {
                    let taps: Vec<_> = photo.deepstack.iter().map(|block| block[i].as_slice()).collect();
                    self.exec
                        .forward_image_embd(row, &taps, first + i, span.coords(i, Some(photo.grid.1)), &pages, mode(first + i))?;
                }
                self.exec.set_rope_delta(span.delta())?;
            } else if !rows.is_empty() {
                let zero = vec![0.; self.cfg.n_embd];
                let extra = vec![vec![zero.as_slice(); self.cfg.n_deepstack]; rows.len()];
                let positions: Vec<_> = (first..end).map(|slot| [slot as i32; 3]).collect();
                let slices: Vec<_> = rows.iter().map(Vec::as_slice).collect();
                self.exec.set_media_audio(true);
                let result = self
                    .exec
                    .forward_image_batch(&slices, &extra, first, &positions, &pages, mode(end - 1));
                self.exec.set_media_audio(false);
                match result {
                    Err(EngineError::Unsupported(_)) => {
                        for (i, row) in rows.iter().enumerate() {
                            self.exec.forward_embd(row, first + i, &pages, mode(first + i))?;
                        }
                    }
                    other => other?,
                }
            }
            for (i, &token) in suffix.iter().enumerate() {
                self.exec.forward(token, end + i, &pages, mode(end + i))?;
            }
            let mut decoder = IncrementalDetokenizer::new();
            let mut reply = String::new();
            let limit = budget.min(self.max_ctx - total + 1);
            for n in 0..limit {
                let logits = self.exec.logits();
                let best = (0..logits.len())
                    .max_by(|&i, &j| logits[i].total_cmp(&logits[j]))
                    .ok_or_else(|| EngineError::Backend("no logits after multimodal prefill".into()))? as u32;
                if self.tokenizer.is_eog(best) {
                    break;
                }
                reply += &decoder.push(self.tokenizer.token_bytes_ref(best));
                if n + 1 < limit {
                    ensure_page(&mut self.pager, &mut pages, total + n)?;
                    self.exec.forward(best, total + n, &pages, PREDICT)?;
                }
            }
            reply += &decoder.flush();
            Ok(reply)
        })();
        self.pager.release(&pages);
        if image.is_some() {
            let reset = self.exec.set_rope_delta(0);
            if outcome.is_ok() {
                reset?;
            }
        }
        outcome
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn coordinates_and_cache_across_mixed_prefix() {
        let clip = Clip {
            marker: 4,
            padding: 0,
            count: 6,
            extent: 3,
            identity: 123,
        };
        let audio = Clip {
            marker: 5,
            count: 2,
            extent: 2,
            ..clip
        };
        let mut spans = [ImageSpan::default(); 2];
        let (mut ids, mut keys) = ([0; 11], [0; 11]);
        assert!(layout(&[1, 4, 2, 5, 3], 4, 5, 10, &[clip, audio], &mut spans, &mut ids, &mut keys));
        assert_eq!(ids, [1, 4, 4, 4, 4, 4, 4, 2, 5, 5, 3]);
        assert_eq!(spans[0].coords(5, Some(3)), [1, 2, 3]);
        assert_eq!(spans[1].coords(1, None), [6, 6, 6]);
        assert_eq!(spans[1].delta(), -3);
        assert_eq!((keys[0], keys[7], keys[10]), (1, 2, 3));
        assert!(keys[1..7].iter().all(|id| *id >= 10));
        assert_eq!(keys[1], keys[8]);
        assert_ne!(keys[1], keys[2]);
        assert!(!layout(&[1, 5, 2, 4, 3], 4, 5, 10, &[clip, audio], &mut spans, &mut ids, &mut keys));
        assert!(!layout(
            &[1, 4, 2, 5, 3],
            4,
            5,
            10,
            &[clip, audio],
            &mut spans,
            &mut ids[..10],
            &mut keys[..10]
        ));
    }

    #[test]
    fn rejects_zero_width_and_truncated_deepstack() {
        let mut pic = VisionEmbeds::new((1, 0), vec![vec![1.]], vec![]);
        assert!(check_clip(&pic, 0, false, 1).is_err());
        pic.grid = (1, 1);
        assert!(check_clip(&pic, 0, false, 1).is_ok());
        pic.deepstack.push(vec![]);
        assert!(check_clip(&pic, 1, false, 1).is_err());
        pic.deepstack[0].push(vec![0.]);
        assert!(check_clip(&pic, 1, false, 1).is_ok());
        for invalid in [vec![], vec![1., 2.]] {
            pic.deepstack[0][0] = invalid.clone();
            assert!(check_clip(&pic, 1, true, 1).is_err());
            assert!(check_rows(std::slice::from_ref(&invalid), 1).is_err());
            pic.main[0] = invalid;
            assert!(check_clip(&pic, 1, false, 1).is_err());
            pic.main[0] = vec![1.];
        }
    }
}
