# RaptorLLM 2.0.0 candidate notes

This is a release candidate, not a published or verified release. Remote builds, native desktop and package checks, real-model and GPU tests, release inventory and review remain required before publication.

The candidate changes the product and package names to RaptorLLM and retains compatibility paths for earlier settings, routes and profile data. It includes native desktop, CLI and server changes, including chat, library and diagnostics work. Those changes still need the verification described above.

The product, engine and bundled Drive runtime share version 2.0.0. Drive packs retain their independent versions and format checks. A catalog entry requiring engine 2.0.0 or earlier passes the version threshold; one requiring a later version does not. Existing v1 packs remain supported subject to target, format and pack validation. No pack requirement or compatibility claim has been updated based on the version change alone.

Experimental drafting features remain opt-in. Performance improvements and real-model behavior have not been established by the candidate checks completed so far.
