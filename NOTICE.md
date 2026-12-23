# Third-party material

The code and docs in this repo are MIT-licensed (see `LICENSE`).

No third-party data is committed. The evaluation cases, training templates and policy documents were written for this repo and are invented. The models below are downloaded at build time and never committed:

- `Qwen/Qwen2.5-0.5B-Instruct`, Apache-2.0. The fine-tuned adapter and the GGUF files are derived from it and stay out of the repo.
- `sentence-transformers/all-MiniLM-L6-v2`, Apache-2.0.
- llama.cpp source (converter only), MIT.

## Telemetry in onnxruntime

The shared environment has onnxruntime 1.31.1, which includes a client for Microsoft's telemetry collector and keeps a device ID and an event queue in `~/.cache/Microsoft/DeveloperTools/.onnxruntime/`. `./vl` sets `ORT_DISABLE_TELEMETRY=1`, so any run here that loads onnxruntime, directly or through another library, leaves it off. In a test with a fresh cache folder, that setting stopped it writing either file. Runs made before 24 December 2026 did not have it set.
