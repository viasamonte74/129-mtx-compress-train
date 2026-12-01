"""Run a model the way validators do: vLLM 0.32 with the validators' own engine arguments.

The arguments come from microtensor_subnet.validator.sandbox.slm.engine_command() for the arena's
profile: bf16, --max-model-len 125952, --seed 0, one sequence at a time, no prefix caching,
--max-logprobs 1. Only the host and port change. Calls go through the validators' SlmClient
(streaming /v1/completions at temperature 0), which also times the first token.
"""
from __future__ import annotations

import os
import signal
import subprocess
import time
from pathlib import Path

import httpx

from .arena import Arena, load_arena
from .paths import VLLM_PYTHON, use_subnet

use_subnet()
from microtensor_subnet.validator.sandbox import slm  # noqa: E402


def _set(argv: list[str], flag: str, value: str) -> list[str]:
    out = list(argv)
    if flag in out:
        out[out.index(flag) + 1] = value
    else:
        out += [flag, value]
    return out


class Engine:
    def __init__(self, model_dir: str | Path, *, port: int = 18200, arena: Arena | None = None,
                 gpu_share: float | None = None, max_num_seqs: int | None = None,
                 prefix_caching: bool = False, log_path: str | Path | None = None,
                 extra_args: tuple[str, ...] = ()):
        self.arena = arena or load_arena()
        self.port = port
        argv = slm.engine_command(str(model_dir), profile=self.arena.profile,
                                  max_model_len=self.arena.max_model_len,
                                  memory_share=gpu_share or slm.MEMORY_SHARE)
        argv = _set(_set(argv, "--port", str(port)), "--host", "127.0.0.1")
        if max_num_seqs:
            argv = _set(argv, "--max-num-seqs", str(max_num_seqs))
        if prefix_caching:
            argv = [a for a in argv if a != "--no-enable-prefix-caching"] + ["--enable-prefix-caching"]
        self.parity = not (max_num_seqs or prefix_caching or extra_args)
        self.cmd = [VLLM_PYTHON, "-m", "vllm.entrypoints.openai.api_server", *argv, *extra_args]
        self.env = {**os.environ, **slm.engine_env(self.arena.profile)}
        self.log_path = Path(log_path) if log_path else Path(model_dir).parent / f"engine-{port}.log"
        self.proc: subprocess.Popen | None = None

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def client(self, timeout: float = 900.0) -> slm.SlmClient:
        return slm.SlmClient(self.url, timeout=timeout)

    def start(self, timeout: float = 1800.0) -> "Engine":
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        log = self.log_path.open("ab")
        log.write(("\n$ " + " ".join(self.cmd) + "\n").encode())
        log.flush()
        self.proc = subprocess.Popen(self.cmd, stdout=log, stderr=subprocess.STDOUT, env=self.env,
                                     start_new_session=True)
        deadline = time.time() + timeout
        while time.time() < deadline:
            if self.proc.poll() is not None:
                tail = self.log_path.read_text(errors="replace")[-3000:]
                raise RuntimeError(f"vLLM exited with {self.proc.returncode}:\n{tail}")
            try:
                if httpx.get(self.url + "/v1/models", timeout=5).status_code == 200:
                    return self
            except httpx.HTTPError:
                pass
            time.sleep(3)
        self.stop()
        raise TimeoutError(f"vLLM did not become ready in {timeout:.0f} s; see {self.log_path}")

    def stop(self) -> None:
        """Stop the server and its engine process (the whole process group)."""
        if self.proc is None:
            return
        try:
            os.killpg(self.proc.pid, signal.SIGTERM)
            self.proc.wait(timeout=90)
        except (ProcessLookupError, subprocess.TimeoutExpired):
            try:
                os.killpg(self.proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        self.proc = None

    def __enter__(self) -> "Engine":
        return self.start()

    def __exit__(self, *exc) -> None:
        self.stop()

    def sample(self, prompt: str, *, n: int, temperature: float, top_p: float = 1.0,
               max_tokens: int | None = None, seed: int | None = None, timeout: float = 1800) -> list[dict]:
        """n sampled completions of one prompt (for rejection sampling), with finish reasons."""
        body = {"model": slm.MODEL_NAME, "prompt": prompt, "n": n, "temperature": temperature,
                "top_p": top_p, "max_tokens": max_tokens or self.arena.max_tokens,
                "stop": list(self.arena.stop)}
        if seed is not None:
            body["seed"] = slm.engine_seed(seed)
        r = httpx.post(self.url + "/v1/completions", json=body, timeout=timeout)
        r.raise_for_status()
        return [{"text": c["text"], "finish_reason": c.get("finish_reason")} for c in r.json()["choices"]]
