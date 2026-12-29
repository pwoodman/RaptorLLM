# Security

## Reporting a vulnerability

Please report it privately with
[**Report a vulnerability**](https://github.com/pwoodman/RaptorLLM/security/advisories/new) (the repository's Security tab)
instead of opening a public issue. Useful details: the RaptorLLM version (`raptor-cli --version`), OS and GPU, how `raptor-server` was
started, and the request or model file that triggers the problem.

RaptorLLM is maintained by one person in their free time, so there is no guaranteed response time. Fixes go into the next
release; only the latest release is supported.

## What counts

- Anything a client can do to `raptor-server` beyond what the API allows: crashing it, reading files, getting past the API key
  or the loopback `Host` / origin checks.
- Memory errors or crashes from a crafted GGUF, image, audio file or document.
- Problems in the installers or release files.

Wrong or unsafe model output is not a vulnerability in RaptorLLM. How to expose the server safely is described in
[docs/SERVER.md](docs/SERVER.md#security).
