> Use the [native Rust desktop guide](docs/DESKTOP.md) for current application builds, packages and checks.

# Contributing

Thanks for helping! Bug reports, benchmark numbers from GPUs we don't have and pull requests are all welcome.

- Search [RaptorLLM issues](https://github.com/pwoodman/RaptorLLM/issues) before starting a larger change. Check the [feature map](docs/FEATURE-MAP.md) and [experiment log](docs/DECODE-EXPERIMENTS.md) for related work.
- For bugs, include the output of `raptor-cli hw` and `raptor-cli --version`.
- **Security problems:** privately, see [SECURITY.md](SECURITY.md).

## Pull requests

[docs/DEVELOPMENT.md](docs/DEVELOPMENT.md) covers the build requirements and [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)
the crates. Small, single-purpose pull requests are the easiest to review. CI runs these checks, so please run them
before pushing:

```bash
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -A clippy::too_many_arguments \
  -A clippy::needless_range_loop -A clippy::type_complexity -D warnings
RUSTFLAGS="-D warnings" cargo check --workspace --no-default-features
cargo test --workspace --exclude raptor-vk --exclude raptor-server
cargo test -p raptor-vk --lib -- shader_limits
cargo test -p raptor-server --lib loopback
```

CI has no GPU. For changes to shaders, executors or the KV cache, also run `cargo test -p raptor-vk --lib` and try a
model that uses the changed path. Then say in the pull request:

- your GPU, driver and OS, and which model and quantization you ran
- for speed changes, the numbers before and after (`raptor-cli bench`, GPU otherwise idle)
- what you could not test: that is fine, we can run it on other hardware

Vulkan is the main backend and HIP is experimental: HIP changes should fall back to Vulkan when they cannot run.

Contributions are licensed under the [MIT license](LICENSE).
