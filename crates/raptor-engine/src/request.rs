//! Request policies shared by the CLI, in-process desktop and HTTP batcher.
//! The server owns queue locks and samples their state before calling here.
#[cfg(feature = "blood")]
#[repr(C)]
struct PromptInput {
    file: bool,
    dash: bool,
    inline_prompt: bool,
    terminal: bool,
}
#[cfg(feature = "blood")]
#[repr(C)]
struct ReplyInput {
    requested: bool,
    always: bool,
    forced: bool,
    opens: bool,
}

#[cfg(feature = "blood")]
unsafe extern "C" {
    fn raptor_prompt_source(input: &PromptInput) -> u8;
    fn raptor_reply_plan(format: *const u8, len: usize, input: &ReplyInput) -> u8;
    fn raptor_reasoning_limit(requested: usize, limit: usize, protect: bool) -> usize;
    fn raptor_cli_context(base: usize, bytes: usize, reply: usize) -> usize;
    fn raptor_protected_reply(context: usize, prompt: usize, requested: usize) -> usize;
    fn raptor_queue_ready(live: usize, pending: usize, maximum: usize, busy: usize, exclusive: bool) -> bool;
    fn raptor_route_request(route: &Routing) -> bool;
    fn raptor_thinking(data: *const u8, len: usize, setting: u8, default_on: u8, enabled: &mut bool) -> u8;
}

#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub enum PromptSource {
    Missing,
    Inline,
    File,
    Stdin,
}

pub fn prompt_source(file: Option<&std::path::Path>, inline: bool, terminal: bool) -> PromptSource {
    let dash = file == Some(std::path::Path::new("-"));
    #[cfg(feature = "blood")]
    {
        let idx = crate::blood::checked(unsafe {
            raptor_prompt_source(&PromptInput {
                file: file.is_some(),
                dash,
                inline_prompt: inline,
                terminal,
            })
        });
        [PromptSource::Missing, PromptSource::Inline, PromptSource::File, PromptSource::Stdin][usize::from(idx)]
    }
    #[cfg(not(feature = "blood"))]
    match (file, inline, terminal) {
        (Some(_), _, _) if !dash => PromptSource::File,
        (None, true, _) => PromptSource::Inline,
        (None, false, true) => PromptSource::Missing,
        _ => PromptSource::Stdin,
    }
}

#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub struct ReplyPlan {
    pub thinking: bool,
    pub open_think: bool,
    pub json: bool,
    pub schema: bool,
}

pub fn reply_plan(format: Option<&str>, requested: bool, always: bool, forced: bool, opens: bool) -> ReplyPlan {
    #[cfg(feature = "blood")]
    {
        let f = format.unwrap_or_default();
        let flags = crate::blood::checked(unsafe {
            raptor_reply_plan(
                f.as_ptr(),
                f.len(),
                &ReplyInput {
                    requested,
                    always,
                    forced,
                    opens,
                },
            )
        });
        ReplyPlan {
            thinking: flags & 1 != 0,
            open_think: flags & 2 != 0,
            json: flags & 4 != 0,
            schema: flags & 8 != 0,
        }
    }
    #[cfg(not(feature = "blood"))]
    reference_plan(format, requested, always, forced, opens)
}

#[cfg(any(test, not(feature = "blood")))]
fn reference_plan(format: Option<&str>, requested: bool, always: bool, forced: bool, opens: bool) -> ReplyPlan {
    let json = matches!(format, Some("json_object" | "json_schema"));
    let thinking = (requested && !(forced && opens)) || (always && !json);
    ReplyPlan {
        thinking,
        open_think: thinking && !json && opens,
        json,
        schema: format == Some("json_schema"),
    }
}

pub fn reasoning_limit(requested: Option<usize>, limit: usize, protect: bool) -> Option<usize> {
    #[cfg(feature = "blood")]
    {
        std::num::NonZeroUsize::new(crate::blood::checked(unsafe {
            raptor_reasoning_limit(requested.unwrap_or_default(), limit, protect)
        }))
        .map(std::num::NonZeroUsize::get)
    }
    #[cfg(not(feature = "blood"))]
    requested.filter(|&n| n > 0).map(|n| {
        if protect {
            n.min((limit / 4 * 3).min(limit.saturating_sub(12)).max(1))
        } else {
            n
        }
    })
}

pub fn default_context(base: usize, bytes: usize, reply: usize) -> usize {
    #[cfg(feature = "blood")]
    {
        crate::blood::checked(unsafe { raptor_cli_context(base, bytes, reply) })
    }
    #[cfg(not(feature = "blood"))]
    {
        base.max((bytes / 3).saturating_add(reply).saturating_add(1023) / 1024 * 1024)
    }
}

pub fn protected_reply(context: usize, prompt: usize, requested: usize) -> usize {
    #[cfg(feature = "blood")]
    {
        crate::blood::checked(unsafe { raptor_protected_reply(context, prompt, requested) })
    }
    #[cfg(not(feature = "blood"))]
    {
        requested.min(context.saturating_sub(prompt))
    }
}

pub fn queue_ready(live: usize, pending: usize, maximum: usize, busy_at: Option<usize>, exclusive: bool) -> bool {
    #[cfg(feature = "blood")]
    {
        crate::blood::checked(unsafe { raptor_queue_ready(live, pending, maximum, busy_at.unwrap_or(usize::MAX), exclusive) })
    }
    #[cfg(not(feature = "blood"))]
    {
        let used = live.saturating_add(pending);
        used < maximum && busy_at.is_none_or(|n| used < n) && (!exclusive || pending == 0)
    }
}

#[repr(C)]
pub struct Routing {
    pub multi: bool,
    pub solo: bool,
    pub concurrent: bool,
    pub handover: bool,
    pub resume: bool,
    pub overlap: bool,
    pub queued: bool,
}
impl Routing {
    pub fn route_solo(&self) -> bool {
        #[cfg(feature = "blood")]
        {
            crate::blood::checked(unsafe { raptor_route_request(self) })
        }
        #[cfg(not(feature = "blood"))]
        {
            !self.multi || self.solo || (self.concurrent && ((self.handover && self.resume) || !self.overlap) && !self.queued)
        }
    }
}

pub fn thinking(effort: Option<&str>, setting: Option<bool>, default_on: bool) -> (Option<&'static str>, bool) {
    #[cfg(feature = "blood")]
    {
        let effort = effort.unwrap_or_default();
        let mut enabled = false;
        let index = crate::blood::checked(unsafe {
            raptor_thinking(
                effort.as_ptr(),
                effort.len(),
                setting.map_or(0, |v| 1 + u8::from(v)),
                u8::from(default_on),
                &mut enabled,
            )
        });
        (
            [None, Some("off"), Some("low"), Some("medium"), Some("high"), Some("xhigh")][usize::from(index)],
            enabled,
        )
    }
    #[cfg(not(feature = "blood"))]
    thinking_reference(effort, setting, default_on)
}
#[cfg(any(test, not(feature = "blood")))]
fn thinking_reference(effort: Option<&str>, setting: Option<bool>, default_on: bool) -> (Option<&'static str>, bool) {
    let effort = match effort {
        Some("none" | "off") => Some("off"),
        other => ["low", "medium", "high", "xhigh"].into_iter().find(|e| Some(*e) == other),
    };
    (effort, effort != Some("off") && setting.unwrap_or(effort.is_some() || default_on))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn reply_flags_and_limits_match_the_reference() {
        for f in [None, Some("text"), Some("json_schema"), Some("json_object"), Some("json_object\0")] {
            for i in 0..16 {
                let [r, a, c, o] = std::array::from_fn(|shift| i & (1 << shift) != 0);
                assert_eq!(reply_plan(f, r, a, c, o), reference_plan(f, r, a, c, o));
            }
        }
        for limit in [0, 1, 3, 12, 13, 16, 48, 64, usize::MAX] {
            for n in [None, Some(0), Some(1), Some(15), Some(usize::MAX)] {
                let valid = n.filter(|&n| n > 0);
                assert_eq!(reasoning_limit(n, limit, false), valid);
                assert_eq!(
                    reasoning_limit(n, limit, true),
                    valid.map(|n| n.min((limit / 4 * 3).min(limit.saturating_sub(12)).max(1)))
                );
            }
        }
    }
    #[test]
    fn prompt_input_does_not_consume_unrequested_stdin() {
        use std::path::Path;
        for terminal in [false, true] {
            assert_eq!(prompt_source(None, true, terminal), PromptSource::Inline);
            assert_eq!(
                prompt_source(None, false, terminal),
                if terminal { PromptSource::Missing } else { PromptSource::Stdin }
            );
            for inline in [false, true] {
                assert_eq!(prompt_source(Some(Path::new("-")), inline, terminal), PromptSource::Stdin);
                assert_eq!(prompt_source(Some(Path::new("f")), inline, terminal), PromptSource::File);
            }
        }
    }
    #[test]
    fn routing_matches_all_flag_combinations() {
        for i in 0..128 {
            let [m, s, c, h, r, o, q] = std::array::from_fn(|shift| i & (1 << shift) != 0);
            let alone = c && ((h && r) || !o) && !q;
            assert_eq!(
                Routing {
                    multi: m,
                    solo: s,
                    concurrent: c,
                    handover: h,
                    resume: r,
                    overlap: o,
                    queued: q
                }
                .route_solo(),
                !m || alone || s
            );
        }
        for n in 0..=8 {
            assert_eq!(queue_ready(n, 0, 8, Some(5), true), n < 5);
            assert_eq!(queue_ready(n, 1, 8, None, false), n < 7);
            assert!(!queue_ready(n, 1, 8, None, true));
        }
    }
    #[test]
    fn effort_and_window_limits_match() {
        for name in ["none", "off", "low", "medium", "high", "xhigh", "High", "", "unknown", "æ—¥æœ¬èªž"] {
            for flag in [None, Some(false), Some(true)] {
                for default_on in [true, false] {
                    assert_eq!(
                        thinking(Some(name), flag, default_on),
                        thinking_reference(Some(name), flag, default_on)
                    );
                }
            }
        }
        for n in [0usize, 1, 1023, 1024, 16384, usize::MAX] {
            assert_eq!(protected_reply(2048, n, usize::MAX), 2048usize.saturating_sub(n));
            assert_eq!(default_context(2048, n, 64), 2048.max((n / 3 + 64).next_multiple_of(1024)));
        }
    }
}
