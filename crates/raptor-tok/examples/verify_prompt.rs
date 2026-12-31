//! Reference prompt renderer for scripts/diagnose_llama_rows.py.
use raptor_gguf::GgufFile;
use raptor_tok::{
    template::{render_resolved_effort, resolve_template},
    ChatMessage, Tokenizer,
};
use std::{error::Error, path::PathBuf};

fn main() -> Result<(), Box<dyn Error>> {
    let mut args = std::env::args().skip(1);
    let path = PathBuf::from(args.next().ok_or("missing isolated model file")?);
    let user = args.next().ok_or("missing user prompt")?;
    let file = GgufFile::open(&path)?;
    let tok = Tokenizer::from_gguf(&file)?;
    // Same single-message --no-think rendering as oneshot::chat_prompt
    // for Muse Glimmer. No generation or native GPU runtime is required.
    let text = |id: Option<u32>| id.and_then(|i| tok.token_text(i)).unwrap_or("").to_owned();
    let (family, jinja) = resolve_template(tok.chat_template(), &text(tok.bos()), &text(tok.eos()), tok.add_bos());
    let message = [ChatMessage::new("user", &user)];
    let prompt = render_resolved_effort(family, jinja.as_deref(), &message, true, false, Some("off"));
    let ids = tok.encode(&prompt, true, true);
    println!("{}", serde_json::json!({"vocab": tok.n_vocab(), "ids": ids}));
    Ok(())
}
