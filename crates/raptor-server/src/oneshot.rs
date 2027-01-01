//! Single-turn chat formatting for the CLI. Base models consume the unformatted input.
use crate::{reasoning::StreamReasoningSplitter, tools::ToolDialect};
use raptor_tok::{template, ChatMessage, TemplateFamily, Tokenizer};

pub struct ChatPrompt {
    pub prompt: String,
    pub splitter: StreamReasoningSplitter,
}

#[repr(C)]
struct TurnOptions {
    requested: bool,
    allowed: bool,
    mandatory: bool,
    needs_tag: bool,
}

const OFF: u8 = 0;
const OPEN_TAG: u8 = 2;

impl TurnOptions {
    #[cfg(feature = "blood")]
    fn mode(&self) -> u8 {
        unsafe extern "C" {
            fn raptor_turn_mode(opts: *const TurnOptions) -> u8;
        }
        raptor_blood::checked(unsafe { raptor_turn_mode(self) })
    }

    #[cfg(not(feature = "blood"))]
    fn mode(&self) -> u8 {
        match (self.mandatory || (self.requested && self.allowed), self.needs_tag) {
            (false, _) => OFF,
            (true, true) => OPEN_TAG,
            (true, false) => 1,
        }
    }
}

#[repr(u8)]
#[derive(Clone, Copy)]
enum Syntax {
    Plain,
    Xing,
    Jinja,
    Message,
}

fn reply_open(mode: u8, syntax: Syntax, prompt: &str) -> bool {
    let tail = prompt.trim_end().as_bytes();
    #[cfg(feature = "blood")]
    {
        unsafe extern "C" {
            fn raptor_turn_open(mode: u8, syntax: u8, tail: *const u8, len: usize) -> bool;
        }
        raptor_blood::checked(unsafe { raptor_turn_open(mode, syntax as u8, tail.as_ptr(), tail.len()) })
    }
    #[cfg(not(feature = "blood"))]
    match syntax {
        Syntax::Message => tail.ends_with(b"<|message|>"),
        Syntax::Xing => mode != OFF,
        Syntax::Jinja => mode == OPEN_TAG || tail.ends_with(b"<think>") || tail.ends_with(b"<|channel>thought"),
        Syntax::Plain => mode == OPEN_TAG,
    }
}

pub fn chat_prompt(tok: &Tokenizer, arch: &str, user: &str, think: bool) -> Option<ChatPrompt> {
    let source = tok.chat_template()?;
    let (family, renderer) = crate::state::resolve_for(tok);
    let mode = TurnOptions {
        requested: think,
        allowed: renderer.as_ref().is_none_or(|j| j.thinks_by_default()),
        mandatory: crate::tools::always_thinks(arch),
        needs_tag: family == TemplateFamily::ChatMl && template::opens_think_on_request(Some(source)),
    }
    .mode();
    let mut prompt = template::render_resolved_effort(
        family,
        renderer.as_deref(),
        &[ChatMessage::new("user", user)],
        true,
        mode != OFF,
        (mode == OFF).then_some("off"),
    );
    if mode == OPEN_TAG {
        prompt.push_str("<think>\n");
    }

    let dialect = ToolDialect::from_template(Some(source)).unwrap_or_else(|| ToolDialect::for_model(family, arch));
    let syntax = match (dialect, family) {
        (ToolDialect::Atem | ToolDialect::Harmony, _) => Syntax::Message,
        (_, TemplateFamily::Xing) => Syntax::Xing,
        (_, TemplateFamily::Jinja) => Syntax::Jinja,
        _ => Syntax::Plain,
    };
    let opened = reply_open(mode, syntax, &prompt);
    let splitter = match dialect {
        ToolDialect::Atem => StreamReasoningSplitter::new_muse(opened),
        ToolDialect::Harmony => StreamReasoningSplitter::new_harmony(opened),
        _ => StreamReasoningSplitter::new(opened),
    };
    Some(ChatPrompt { prompt, splitter })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mandatory_models_and_template_options() {
        for mask in 0u8..16 {
            let opts = TurnOptions {
                requested: mask & 1 != 0,
                allowed: mask & 2 != 0,
                mandatory: mask & 4 != 0,
                needs_tag: mask & 8 != 0,
            };
            let enabled = mask & 4 != 0 || mask & 3 == 3;
            assert_eq!(opts.mode() != OFF, enabled);
            assert_eq!(opts.mode() == OPEN_TAG, enabled && mask & 8 != 0);
        }
    }

    #[test]
    fn prompt_suffix_is_interpreted_in_the_active_wire_format() {
        assert!(reply_open(OFF, Syntax::Jinja, "文<|channel>thought\n"));
        assert!(reply_open(1, Syntax::Xing, ""));
        assert!(reply_open(OPEN_TAG, Syntax::Plain, ""));
        assert!(reply_open(OFF, Syntax::Message, "<|message|>  "));
        assert!(!reply_open(OPEN_TAG, Syntax::Message, "<think>"));
        assert!(!reply_open(OFF, Syntax::Jinja, "<think>answer"));
        assert!(!reply_open(1, Syntax::Plain, "<think>"));
    }
}
