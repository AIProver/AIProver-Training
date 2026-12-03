# ---
# pytest: false
# ---

# Modal vLLM server (OpenAI-compatible). Based on the Modal example that worked
# with Kimina; MODEL_ID / NUM_GPUS / etc. are read from env at `modal deploy`
# time (see step1_run_inference.sh or export MODAL_* manually).

import json
import os
import subprocess
from pathlib import Path
from typing import Any

import aiohttp
import modal

_DEPLOY_ENV_FILE = Path(__file__).with_name(".modal_deploy.env")


def _load_deploy_env() -> dict[str, str]:
    """Read step0_deploy_modal.sh config file (preferred over shell env at deploy)."""
    out: dict[str, str] = {}
    if not _DEPLOY_ENV_FILE.is_file():
        return out
    for line in _DEPLOY_ENV_FILE.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        out[key.strip()] = val.strip()
    return out


_deploy = _load_deploy_env()


def _cfg(key: str, default: str) -> str:
    return _deploy.get(key) or os.environ.get(key, default)


# Defaults: H200 + vLLM 0.15.0. Kimina default only if no .modal_deploy.env and no env.
MODEL_ID = _cfg("MODAL_MODEL_ID", "AI-MO/Kimina-Prover-RL-1.7B")
NUM_GPUS = int(_cfg("MODAL_NUM_GPUS", "1"))
NUM_SAMPLES_K = int(_cfg("MODAL_NUM_SAMPLES_K", "4"))
VLLM_MAX_MODEL_LEN = int(_cfg("MODAL_VLLM_MAX_MODEL_LEN", "40960"))
MODAL_GPU_TYPE = _cfg("MODAL_GPU_TYPE", "H200")
GPU_CONFIG = f"{MODAL_GPU_TYPE}:{NUM_GPUS}"

# Baked into the deployment manifest at `modal deploy` time (local machine).
# Remote containers do NOT see .modal_deploy.env — they only get these env vars.
_DEPLOY_ENV = {
    "MODAL_MODEL_ID": MODEL_ID,
    "MODAL_NUM_GPUS": str(NUM_GPUS),
    "MODAL_VLLM_MAX_MODEL_LEN": str(VLLM_MAX_MODEL_LEN),
}

VLLM_PORT = 11111

MINUTES = 60

VLLM_VERSION = os.environ.get("MODAL_VLLM_VERSION", "0.15.0")

FAST_BOOT = True

vllm_image = (
    modal.Image.from_registry("nvidia/cuda:12.8.0-devel-ubuntu22.04", add_python="3.12")
    .entrypoint([])
    .uv_pip_install(
        f"vllm=={VLLM_VERSION}",
        "huggingface-hub==0.36.0",
    )
    .env({"HF_XET_HIGH_PERFORMANCE": "1"})
)

hf_cache_vol = modal.Volume.from_name("huggingface-cache", create_if_missing=True)
vllm_cache_vol = modal.Volume.from_name("vllm-cache", create_if_missing=True)

app = modal.App("example-vllm-inference")


@app.function(
    image=vllm_image,
    gpu=GPU_CONFIG,
    scaledown_window=15 * MINUTES,
    timeout=10 * MINUTES,
    env=_DEPLOY_ENV,
    volumes={
        "/root/.cache/huggingface": hf_cache_vol,
        "/root/.cache/vllm": vllm_cache_vol,
    },
)
@modal.concurrent(max_inputs=NUM_SAMPLES_K)
@modal.web_server(port=VLLM_PORT, startup_timeout=10 * MINUTES)
def serve():
    model_id = os.environ["MODAL_MODEL_ID"]
    num_gpus = int(os.environ["MODAL_NUM_GPUS"])
    max_model_len = int(os.environ["MODAL_VLLM_MAX_MODEL_LEN"])
    print(
        f"[serve] loading model: {model_id}  gpus={num_gpus}  max_len={max_model_len}"
    )
    # Same vLLM command shape as the original working Modal example.
    cmd = [
        "vllm",
        "serve",
        "--uvicorn-log-level=info",
        model_id,
        "--served-model-name",
        model_id,
        "llm",
        "--host",
        "0.0.0.0",
        "--port",
        str(VLLM_PORT),
    ]

    cmd += ["--enforce-eager" if FAST_BOOT else "--no-enforce-eager"]
    cmd += ["--tensor-parallel-size", str(num_gpus)]
    cmd += ["--max_model_len", str(max_model_len)]

    if "Qwen3-Coder-Next" in model_id:
        cmd += [
            "--trust-remote-code",
            "--enable-auto-tool-choice",
            "--tool-call-parser",
            "qwen3_coder",
        ]
    elif "Qwen3-Coder" in model_id:
        cmd += ["--trust-remote-code"]

    print(*cmd)
    subprocess.Popen(" ".join(cmd), shell=True)


@app.local_entrypoint()
async def test(
    test_timeout: int = 10 * MINUTES,
    content: str = None,
    twice: bool = True,
):
    url = await serve.get_web_url.aio()

    system_prompt = {
        "role": "system",
        "content": "You are a pirate who can't help but drop sly reminders that he went to Harvard.",
    }
    if content is None:
        content = "Explain the singular value decomposition."

    messages = [
        system_prompt,
        {"role": "user", "content": content},
    ]

    async with aiohttp.ClientSession(base_url=url) as session:
        print(f"Running health check for server at {url}")
        async with session.get("/health", timeout=test_timeout - 1 * MINUTES) as resp:
            up = resp.status == 200
        assert up, f"Failed health check for server at {url}"
        print(f"Successful health check for server at {url}")

        print(f"Sending messages to {url}:", *messages, sep="\n\t")
        await _send_request(session, MODEL_ID, messages)
        if twice:
            messages[0]["content"] = "You are Jar Jar Binks."
            print(f"Sending messages to {url}:", *messages, sep="\n\t")
            await _send_request(session, MODEL_ID, messages)


async def _send_request(
    session: aiohttp.ClientSession, model: str, messages: list
) -> None:
    payload: dict[str, Any] = {"messages": messages, "model": model, "stream": True}
    headers = {"Content-Type": "application/json", "Accept": "text/event-stream"}

    async with session.post(
        "/v1/chat/completions", json=payload, headers=headers
    ) as resp:
        async for raw in resp.content:
            resp.raise_for_status()
            line = raw.decode().strip()
            if not line or line == "data: [DONE]":
                continue
            if line.startswith("data: "):
                line = line[len("data: ") :]

            chunk = json.loads(line)
            assert chunk["object"] == "chat.completion.chunk"
            print(chunk["choices"][0]["delta"]["content"], end="")
    print()
