"""Synthetic GPU integration check. Run with the pinned llama.cpp gguf-py on PYTHONPATH."""
import argparse
import json
import os
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory

if __package__:
    from . import bench_control
else:
    import bench_control


def fixture(path, draft, choice, *, large=False):
    import gguf
    import numpy as np

    # A tiny constant-logit transformer and a matching or disagreeing draft
    # exercise both acceptance and full rollback without any real weights.
    arch = "dflash" if draft else "llama"
    writer = gguf.GGUFWriter(path, arch)
    dim, layers = 128, 1 if draft else 3
    tokens = ["<unk>", "<s>", "</s>", "<mask>"] + [f"<0x{i:02X}>" for i in range(256)]
    tokens += [chr(i) for i in range(32, 127)] + ["▁"]
    if large:
        tokens.extend(f"<synthetic{i}>" for i in range(202048 - len(tokens)))
    vocab = len(tokens)
    writer.add_tokenizer_model("llama")
    writer.add_token_list(tokens)
    writer.add_token_types([2, 3, 3, 3] + [6] * 256 + [1] * (vocab - 260))
    writer.add_token_scores([0.] * vocab)
    writer.add_bos_token_id(1)
    writer.add_eos_token_id(2)
    writer.add_unk_token_id(0)
    writer.add_mask_token_id(3)
    writer.add_context_length(2048)
    writer.add_embedding_length(dim)
    writer.add_block_count(layers)
    writer.add_head_count(2)
    writer.add_head_count_kv(2)
    writer.add_layer_norm_rms_eps(1e-5)
    writer.add_feed_forward_length(dim)
    if draft:
        for key, value in dict(block_size=16, conv_kernel_size=2, conv_group_size=16,
                               selector_rank=16, selector_top_k=4).items():
            writer.add_uint32("dflash." + key, value)
        writer.add_array("dflash.target_layers", [1])
        writer.add_tensor("fc.weight", np.zeros((dim, dim), np.float32))
        writer.add_tensor("enc.output_norm.weight", np.ones(dim, np.float32))
        writer.add_tensor("selector_hidden.weight", np.zeros((16, dim), np.float32))
        for name in ("predecessor", "successor"):
            writer.add_tensor(f"selector_{name}.weight", np.zeros((vocab, 16), np.float32))
    embeddings = np.ones((vocab, dim), np.float32)
    head = np.zeros((vocab, dim), np.float32)
    a = 260 + ord("A") - 32
    if choice == "outside":
        # A full-vocabulary draft chooses an ID outside the 128K prefix.
        head[a], head[150000] = 1., 2.
    elif choice == "memory":
        # A causal average that responds to changing the prefix, even when
        # both prompts end with exactly the same suffix.
        embeddings[a, :dim // 2] = -1.
        head[a, :dim // 2], head[a + 1, dim // 2:] = 1., 1.
    elif choice == "tie":
        # Equal winners in different warps. The smaller token ID must win
        # even though the larger ID occupies lane zero.
        head[a], head[320] = 1., 1.
    elif choice == "AB":
        # A target alternates between two tokens. An all-A draft must retain
        # the correct prefix and reject the next proposal in the same block.
        embeddings[a] = -1.
        head[a], head[a + 1] = 1., -1.
    else:
        head[260 + ord(choice) - 32] = 1.
    writer.add_tensor("token_embd.weight", embeddings)
    writer.add_tensor("output.weight", head)
    writer.add_tensor("output_norm.weight", np.ones(dim, np.float32))
    for layer in range(layers):
        prefix = f"blk.{layer}."
        for part in ("attn", "ffn"):
            writer.add_tensor(prefix + part + "_norm.weight", np.ones(dim, np.float32))
            if draft:
                writer.add_tensor(prefix + part + "_conv_base", np.zeros((2, 2, dim), np.float32))
                writer.add_tensor(prefix + part + "_conv_proj.weight", np.zeros((32, dim), np.float32))
        for name in ("attn_q", "attn_k", "attn_v", "attn_output", "ffn_gate", "ffn_up", "ffn_down"):
            causal = choice == "memory" and name in ("attn_v", "attn_output")
            writer.add_tensor(prefix + name + ".weight", np.eye(dim, dtype=np.float32) if causal else np.zeros((dim, dim), np.float32))
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("cli", type=Path)
    parser.add_argument("backend", choices=["llama-hip", "llama-cuda"])
    parser.add_argument("--large-vocab", action="store_true", help="Exercise 202,048 logits per verification row")
    parser.add_argument("--require-device-greedy", action="store_true",
                        help="Require a patched HIP/CUDA bridge to return greedy token IDs")
    parser.add_argument("--check-hip-placement", action="store_true",
                        help="Check the Windows HIP draft allocation limit and its opt-out")
    args = parser.parse_args()
    if args.check_hip_placement and (os.name != "nt" or args.backend != "llama-hip"):
        parser.error("--check-hip-placement requires Windows and llama-hip")
    with TemporaryDirectory() as tmp, bench_control.reservation(1800):
        root = Path(tmp)
        target, draft = root / "synthetic.gguf", root / "dflash-synthetic.gguf"
        fixture(target, False, "A", large=args.large_vocab)
        env = {k: v for k, v in os.environ.items() if not k.upper().startswith(("RAPTOR_", "OCAK_"))}
        env.update(HOME=tmp, RAPTOR_MEASURE="1", RAPTOR_MODELS_DIR=tmp, RAPTORLLM_STATE_DIR=tmp)
        # Disable prompt lookup on all-rejected runs so the
        # timing probe can only use plain decoding. Run the forced control
        # before switching the target from constant to alternating tokens.
        cases = [
            # target/draft fixture, runtime, temperature, repeat penalty, force
            ("A", args.backend, "0", "1", False),
            ("B", args.backend, "0", "1", False),
            ("A", args.backend, "0", "1.01", False),
            ("A", "llama-auto", "0.6", "1", False),
            ("B", "llama-auto", "0.6", "1", False),
            ("B", args.backend, "0.6", "1", True),
            ("AB", None, "0", "1", False),
            ("AB", None, "0.6", "1", False),
            ("AB", args.backend, "0.6", "1.01", False),
            ("tie-host", args.backend, "0", "1", False),
            ("tie", args.backend, "0", "1", False),
        ]
        for choice, mode, temperature, penalty, force in cases:
            host = choice == "tie-host"
            if choice.startswith("tie"):
                fixture(target, False, "tie", large=args.large_vocab)
                choice = "A"
            elif choice == "AB":
                fixture(target, False, "AB", large=args.large_vocab)
            fixture(draft, True, choice[0], large=args.large_vocab)
            cmd = [args.cli, "run", "--model", target, "--dflash-model", draft, "--raw",
                   "--prompt", "test", "--max-ctx", "2048", "--max-tokens", "35",
                   "--temp", temperature, "--repeat-penalty", penalty, "--seed", "42"]
            if mode:
                cmd.extend(["--backend", mode])
            run_env = env.copy()
            if args.check_hip_placement:
                run_env["RAPTOR_LLAMA_VERBOSE"] = "1"
                if host:
                    run_env["RAPTOR_HIP_DRAFT_CHUNK_MIB"] = "0"
                elif force:
                    run_env["RAPTOR_HIP_DRAFT_CHUNK_MIB"] = "128"
            if choice == "AB":
                run_env["RAPTOR_VERIFY_WIDTHS"] = "1"
            if host:
                run_env["RAPTOR_LLAMA_DEVICE_GREEDY"] = "0"
            elif args.require_device_greedy:
                run_env["RAPTOR_LLAMA_REQUIRE_DEVICE_GREEDY"] = "1"
            if choice == "B":
                run_env["RAPTOR_PROMPT_LOOKUP"] = "0"
            if force:
                run_env["RAPTOR_SELF_DRAFT"] = "always"
            result = subprocess.run(cmd, capture_output=True, env=run_env, timeout=180)
            log = result.stderr.decode(errors="replace")
            if result.returncode or f"on {args.backend} (" not in log:
                raise RuntimeError(log[-2000:])
            if args.check_hip_placement:
                limits = set(re.findall(r"ROCm\d+ DFlash2 weight allocation limit (\d+) MiB", log))
                expected_limits = set() if host else {"128" if force else "64"}
                if limits != expected_limits:
                    raise AssertionError(("unexpected draft allocation limit", limits, expected_limits))
            reduced = f"{args.backend} greedy reduction returned token IDs" in log
            eligible = temperature == "0" and penalty == "1" and not host
            if reduced and not eligible:
                raise AssertionError("greedy reduction bypassed host sampling or the explicit override")
            if eligible and args.require_device_greedy and not reduced:
                raise AssertionError("patched device greedy reduction did not run")
            drafting = json.loads(re.search(r"^\[runtime-measure\] (.+)$", log, re.M)[1])["drafting"]
            stats = drafting["dflash"]
            plain = drafting.get("plain", {}).get("steps", 0)
            print(mode, temperature, choice, stats, "forced", force, "plain", plain, "reduced", reduced, result.stdout.strip())
            if choice == "B" and ((force and plain >= 3) or (not force and plain < 3)):
                raise AssertionError("unexpected DFlash2 backoff or forced-draft behavior")
            if choice == "A" and plain:
                raise AssertionError("a matching draft should start immediately")
            expected = (b"AB" * 18)[:35] if choice == "AB" else b"A" * 35
            kept, total = stats["accepted"], stats["proposed"]
            valid = {"A": kept == total, "B": kept == 0, "AB": 0 < kept < total}
            if result.stdout.strip() != expected or not total or not valid[choice]:
                raise AssertionError("DFlash2 did not preserve the target sequence")


if __name__ == "__main__":
    main()
