from deploy.serve_vllm import serve_args


def test_serve_matches_fineenvs_and_locks_media():
    a = serve_args("Qwen/Qwen3.5-4B", 8001, [])
    s = " ".join(a)
    assert '--default-chat-template-kwargs {"enable_thinking": false}' in s  # FineEnvs: thinking off
    assert "--tool-call-parser qwen3_xml" in s and "--max-model-len 32768" in s
    assert "--allowed-media-domains invalid.invalid" in s and "--allowed-local-media-path" not in s
    assert '--limit-mm-per-prompt {"image": 64}' in s
    assert "--enable-lora" not in a
    assert "--enable-prefix-caching" in a


def test_serve_with_adapters():
    a = serve_args("Qwen/Qwen3.5-4B", 8001, [("run1", "/ckpt/a"), ("run2", "/ckpt/b")])
    assert a[a.index("--max-lora-rank") + 1] == "16" and "run1=/ckpt/a" in a and "run2=/ckpt/b" in a
