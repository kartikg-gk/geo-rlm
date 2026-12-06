"""Serve the policy model with vLLM, configured like FineEnvs' eval endpoint.

    python -m deploy.serve_vllm --model Qwen/Qwen3.5-4B --port 8001 [--adapter run1=/ckpt/run1-200 ...]

Flags copied from FineEnvs `eval/serve_checkpoint.py` (so both projects score the same model
the same way): 32k context, Qwen3 XML tool calls, Qwen3 reasoning parser, thinking off by
default, LoRA rank 16 with up to 8 adapters resident. Added here:

- `--limit-mm-per-prompt`: an RLM episode carries the opening view, every auto-shown view and
  any image the model re-attaches, so allow far more than one image per request.
- `--allowed-media-domains invalid.invalid`: vLLM fetches remote media URLs; the gateway
  already refuses them, this closes the same road at the server (Prime Intellect, "Uncovering
  a universal offline sandbox escape", 2026). No `--allowed-local-media-path`, so no file://.

Adapters are checked against the base before serving (FineEnvs: vLLM served 2B LoRAs on a 4B
base without complaint and produced a table of invalid scores).
"""

import argparse
import os
import sys

from eval.common import check_adapter_base

MAX_IMAGES = 64


def serve_args(model: str, port: int, adapters: list[tuple[str, str]], gpu_mem: float = 0.92) -> list[str]:
    args = [
        "vllm", "serve", model,
        "--host", "0.0.0.0", "--port", str(port),
        "--max-model-len", "32768",
        "--gpu-memory-utilization", str(gpu_mem),
        "--enable-auto-tool-choice", "--tool-call-parser", "qwen3_xml",
        "--reasoning-parser", "qwen3",
        "--default-chat-template-kwargs", '{"enable_thinking": false}',
        "--limit-mm-per-prompt", f'{{"image": {MAX_IMAGES}}}',
        "--allowed-media-domains", "invalid.invalid",
        # RLM rounds re-send the whole conversation every call: measured 95% of input tokens are
        # a repeated prefix (HANDOFF §18), so the prefix cache cuts prefill ~19x.
        "--enable-prefix-caching",
    ]
    if adapters:
        args += ["--enable-lora", "--max-lora-rank", "16", "--max-loras", str(max(len(adapters), 1)),
                 "--lora-modules", *[f"{name}={path}" for name, path in adapters]]
    return args


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3.5-4B")
    ap.add_argument("--port", type=int, default=8001)
    ap.add_argument("--adapter", action="append", default=[], help="name=path, repeatable")
    ap.add_argument("--gpu-mem", type=float, default=0.92)
    args = ap.parse_args()
    adapters = [tuple(a.split("=", 1)) for a in args.adapter]
    for _, path in adapters:
        check_adapter_base(path, args.model)
    cmd = serve_args(args.model, args.port, adapters, args.gpu_mem)
    env = {**os.environ, "VLLM_USE_DEEP_GEMM": "0", "VLLM_DEEP_GEMM_WARMUP": "skip"}  # FineEnvs: H200 boot fix
    print(" ".join(cmd), file=sys.stderr)
    os.execvpe(cmd[0], cmd, env)


if __name__ == "__main__":
    main()
