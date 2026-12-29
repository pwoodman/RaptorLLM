//! Build a local Raptor Drive pack without loading inference weights on the GPU.
use raptor_engine::raptor::{Pack, Target};
use raptor_gguf::GgufFile;
use raptor_tok::Tokenizer;
use sha2::{Digest, Sha256};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args_os().skip(1);
    let file = GgufFile::open(args.next().ok_or("Expected input GGUF")?)?;
    let dst = args.next().ok_or("Expected output path")?;
    let examples = args.next().map(std::fs::read_to_string).transpose()?.unwrap_or_default();
    let tok = Tokenizer::from_gguf(&file)?;
    let target = Target::identify(&file, &tok);
    let pack = Pack::train(target.clone(), &tok, &examples)?;
    let bytes = serde_json::to_vec(&pack)?;
    let checked = Pack::decode(&bytes, &target)?;
    std::fs::OpenOptions::new()
        .create_new(true)
        .write(true)
        .open(&dst)
        .and_then(|mut f| std::io::Write::write_all(&mut f, &bytes))?;
    println!(
        "{} {} {} {} rules SHA256 {:x}",
        target.family(),
        target.arch,
        target.fingerprint,
        checked.rules.len(),
        Sha256::digest(&bytes)
    );
    Ok(())
}
