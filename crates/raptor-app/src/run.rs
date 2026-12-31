//! `raptor-cli run`: where the prompt comes from, how much context it needs, and printing the reply.
use anyhow::{bail, Context, Result};
use raptor_server::reasoning::StreamReasoningSplitter;
use std::io::{IsTerminal, Read, Write};
use std::path::Path;

/// The prompt text: `--prompt-file` (`-` = stdin), then `--prompt`; piped stdin when neither is given. Stdin is not
/// read next to `--prompt`: in a script it may be a pipe that never ends, or input meant for something else.
pub fn prompt_text(prompt: Option<String>, file: Option<&Path>) -> Result<String> {
    let stdin = || -> Result<String> {
        let mut s = String::new();
        std::io::stdin().read_to_string(&mut s).context("reading the prompt from stdin")?;
        Ok(s)
    };
    use raptor_engine::request::{prompt_source, PromptSource};
    let source = prompt_source(
        file,
        prompt.is_some(),
        file.is_none() && prompt.is_none() && std::io::stdin().is_terminal(),
    );
    let text = match source {
        PromptSource::Inline => prompt.context("missing inline prompt")?,
        PromptSource::Missing => bail!("no prompt: use --prompt, --prompt-file, or pipe text in"),
        PromptSource::File | PromptSource::Stdin => {
            let mut t = if source == PromptSource::Stdin {
                stdin()?
            } else {
                let f = file.context("missing prompt file")?;
                std::fs::read_to_string(f).with_context(|| format!("reading {}", f.display()))?
            };
            if let Some(p) = prompt {
                t.truncate(t.trim_end().len());
                t.push_str("\n\n");
                t.push_str(&p);
            }
            t
        }
    };
    if text.trim().is_empty() {
        bail!("the prompt is empty");
    }
    Ok(text)
}

/// Context when `--max-ctx` is not given: `base`, or more for a long prompt (3 bytes a token is on the safe side for
/// prose and code) plus room for the reply.
pub fn default_ctx(base: usize, prompt_bytes: usize, reply: usize) -> usize {
    raptor_engine::request::default_context(base, prompt_bytes, reply)
}

/// Prints the reply as it comes: the answer to stdout, the model's reasoning to stderr (dim on a terminal).
pub struct Printer {
    splitter: Option<StreamReasoningSplitter>,
    dim: (&'static str, &'static str),
    thinking: bool,
    pub answered: bool,
}

impl Printer {
    /// `splitter`: `None` prints everything to stdout (raw prompts).
    pub fn new(splitter: Option<StreamReasoningSplitter>) -> Self {
        let color = std::io::stderr().is_terminal() && std::env::var_os("NO_COLOR").is_none();
        Self {
            splitter,
            dim: if color { ("\x1b[2m", "\x1b[0m") } else { ("", "") },
            thinking: false,
            answered: false,
        }
    }

    /// False once stdout is closed (`raptor-cli run ... | head`).
    pub fn push(&mut self, piece: &str) -> bool {
        let (r, a) = match &mut self.splitter {
            Some(s) => s.push(piece),
            None => (String::new(), piece.to_string()),
        };
        self.show(&r, &a)
    }

    pub fn finish(&mut self) {
        let (r, a) = self.splitter.as_mut().map(|s| s.flush()).unwrap_or_default();
        self.show(&r, &a);
        if self.thinking {
            eprintln!();
        }
        let _ = writeln!(std::io::stdout());
    }

    fn show(&mut self, reasoning: &str, answer: &str) -> bool {
        if !reasoning.is_empty() {
            self.thinking = true;
            eprint!("{}{reasoning}{}", self.dim.0, self.dim.1);
        }
        if answer.is_empty() {
            return true;
        }
        if std::mem::take(&mut self.thinking) {
            eprintln!("\n");
        }
        self.answered |= !answer.trim().is_empty();
        let mut out = std::io::stdout();
        out.write_all(answer.as_bytes()).and_then(|()| out.flush()).is_ok()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prompt_sources() {
        let f = std::env::temp_dir().join(format!("raptor-run-prompt-{}", std::process::id()));
        std::fs::write(&f, "Some notes.\n\n").unwrap();
        assert_eq!(prompt_text(Some("Hi".into()), None).unwrap(), "Hi");
        assert_eq!(prompt_text(None, Some(&f)).unwrap(), "Some notes.\n\n");
        // The question comes after the text it is about.
        assert_eq!(
            prompt_text(Some("Summarize.".into()), Some(&f)).unwrap(),
            "Some notes.\n\nSummarize."
        );
        std::fs::write(&f, " \n").unwrap();
        assert!(prompt_text(None, Some(&f)).is_err());
        std::fs::remove_file(&f).unwrap();
        assert!(prompt_text(None, Some(&f)).is_err());
    }

    #[test]
    fn context_grows_with_the_prompt() {
        assert_eq!(default_ctx(8192, 100, 4096), 8192);
        assert_eq!(default_ctx(2048, 100, 64), 2048);
        assert!(default_ctx(8192, 80_000, 4096) >= 80_000 / 3 + 4096);
    }
}
