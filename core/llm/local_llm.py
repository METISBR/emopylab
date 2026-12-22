"""Local LLM client for EmoPyLab — auto-detects Apple Silicon and
uses mlx-lm runtime when available, otherwise falls back to any
OpenAI-compatible HTTP endpoint.

This module is the single entry point of the offline problem-formulation
assistant (``core.llm.formulation``).  It exposes a uniform
``LocalLLMClient`` with a ``__call__(prompt)`` interface so the assistant
stays backend-agnostic.  The client is not used by any solver: the language
model translates problem descriptions and takes no part in the search.

Usage
-----
The model is discovered in the ``models/`` directory at run time; no file
name is hard-coded, so dropping a new artifact in that directory switches
the local engine on the next call:

    from core.llm.local_llm import LocalLLMClient
    client = LocalLLMClient()
    response = client("Return JSON with n_var=30 and n_obj=2")

Backend chain (highest priority first)
--------------------------------------
1. **Local GGUF in ``models/`` + ``llama_cpp`` installed** — in-process
   runtime via ``Llama(model_path=...)``; no external server needed.
2. **Apple Silicon + mlx-lm server reachable** — HTTP via
   ``http://127.0.0.1:8080/v1``.
3. **Any other reachable OpenAI-compatible HTTP server** as a fallback.

Splash screen
-------------
``core.llm.splash.ensure_llm_ready_or_skip`` shows a modal dialog at
application startup that waits for the local LLM to become responsive
(and, on Apple Silicon, attempts to start mlx-lm in the background).
"""

from __future__ import annotations

import importlib.util as _importlib_util
import inspect
import json
import logging
import os
import platform
import re
import shlex
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, Mapping, Optional


logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Defaults — the model itself is discovered in ``models/`` at run time
# ---------------------------------------------------------------------------

# mlx-lm default server port (see: ``python -m mlx_lm server --help``)
DEFAULT_BASE_URL = "http://127.0.0.1:8080/v1"
DEFAULT_MLX_PORT = 8080
DEFAULT_TIMEOUT = 15.0
DEFAULT_TEMPERATURE = 0.3
DEFAULT_MAX_TOKENS = 1024

# Format priority for deterministic sorting
_MODEL_FORMAT_PRIORITY = {"gguf": 0, "bin": 1, "safetensors": 2}

# ---------------------------------------------------------------------------
# Backend detection & Model Discovery
# ---------------------------------------------------------------------------

def get_models_directory() -> Path:
    """Return the canonical models directory for EmoPyLab."""
    env_dir = os.environ.get("EMOPYLAB_MODELS_DIR")
    if env_dir:
        p = Path(env_dir).resolve()
        if p.exists():
            return p
    return (Path(__file__).resolve().parents[2] / "models").resolve()


def list_local_models(models_dir: Optional[str | Path] = None) -> list[dict[str, Any]]:
    """Discover and list all available model files in the models directory.

    Scans for .gguf, .bin, .safetensors and returns metadata for each model.
    The directory is read on every call, so moving files in and out of
    ``models/`` changes the result without restarting the process.
    """
    target_dir = Path(models_dir).resolve() if models_dir is not None else get_models_directory()
    if not target_dir.is_dir():
        return []

    models = []
    for ext in ("*.gguf", "*.bin", "*.safetensors"):
        for path in target_dir.glob(ext):
            if path.is_file():
                size_mb = round(path.stat().st_size / (1024 * 1024), 2)
                models.append({
                    "name": path.stem,
                    "filename": path.name,
                    "path": str(path),
                    "size_mb": size_mb,
                    "format": path.suffix.lstrip(".").lower(),
                })
    models.sort(key=lambda m: (_MODEL_FORMAT_PRIORITY.get(m["format"], 99), m["name"].lower()))
    return models


def select_local_model(
    model_identifier: Optional[str | Path] = None,
    models_dir: Optional[str | Path] = None,
) -> Optional[dict[str, Any]]:
    """Select a model from the ``models/`` directory at run time.

    Selection order:
      1. An identifier that points to a file inside the models directory.
      2. An exact filename/stem match against the discovered files.
      3. A partial filename/stem match against the discovered files.
      4. The first discovered model (deterministic order).

    Paths outside the models directory are never returned: an external path
    is reduced to its basename and only matched against locally discovered
    files.  ``None`` is returned when the directory holds no model.
    """
    target_dir = Path(models_dir).resolve() if models_dir is not None else get_models_directory()
    available = list_local_models(target_dir)

    if model_identifier:
        candidate = Path(str(model_identifier)).expanduser()
        if candidate.is_file():
            resolved = candidate.resolve()
            if resolved.parent == target_dir:
                for model in available:
                    if Path(model["path"]) == resolved:
                        return model
        name = candidate.name.lower()
        stem = candidate.stem.lower()
        for model in available:
            if model["filename"].lower() == name or model["name"].lower() == stem:
                return model
        if name:
            for model in available:
                if name in model["filename"].lower() or stem in model["name"].lower():
                    return model
    return available[0] if available else None


def resolve_local_model_path(
    model_identifier: Optional[str | Path] = None,
    models_dir: Optional[str | Path] = None,
) -> Optional[Path]:
    """Resolve a model name, filename, or in-directory path to a local file.

    Delegates to :func:`select_local_model`; never returns a file outside the
    models directory and never falls back to a compiled-in model name.
    """
    choice = select_local_model(model_identifier, models_dir)
    return Path(choice["path"]) if choice else None


def active_local_model_name(models_dir: Optional[str | Path] = None) -> str:
    """Return the filename of the model currently discovered in ``models/``, or ``""``."""
    choice = select_local_model(None, models_dir)
    return str(choice["filename"]) if choice else ""


def active_local_model_label(models_dir: Optional[str | Path] = None) -> str:
    """Return a human-readable label for the model discovered in ``models/``."""
    return active_local_model_name(models_dir) or "no local model in models/"


def is_apple_silicon() -> bool:
    """Return True when running on Apple Silicon (macOS, arm64)."""
    return sys.platform == "darwin" and platform.machine().lower() in {"arm64", "aarch64"}


def mlx_runtime_available() -> bool:
    """Return True when mlx-lm is importable on this machine."""
    try:
        import mlx_lm  # noqa: F401
        return True
    except Exception:
        return False


def llama_cpp_python_available() -> bool:
    """Return True when llama-cpp-python is importable on this machine.

    Used as the in-process fallback for Windows / Linux / Intel macOS hosts
    where mlx-lm cannot run.
    """
    return _importlib_util.find_spec("llama_cpp") is not None


def auto_backend_status() -> Dict[str, Any]:
    """Report which local LLM backends are usable on this host.

    Backend selection rule (highest priority first):
      1. Explicit env var (EMOPYLAB_LLM_URL / EMOPYLAB_LMSTUDIO_URL) reachable
      2. Running local ports (8080..8090) reachable -> HTTP
      3. llama-cpp-python in-process
      4. Fallback HTTP
    """
    from .splash import probe_openai_models

    apple = is_apple_silicon()
    mlx_ok = mlx_runtime_available()
    llama_ok = llama_cpp_python_available()

    # Discover actively running local ports (e.g. 8080..8090)
    discovered_url = DEFAULT_BASE_URL
    env_url = (
        os.environ.get("EMOPYLAB_LLM_URL")
        or os.environ.get("EMOPYLAB_LMSTUDIO_URL")
    )
    if env_url:
        clean_env = env_url.rsplit("/chat/completions", 1)[0].rstrip("/")
        if probe_openai_models(clean_env, timeout=0.5).ready:
            discovered_url = clean_env

    # Scan local ports for a reachable mlx-lm/llama.cpp server.
    # Exclude well-known non-emopylab ports (20128 = omp/9router gateway).
    _EXCLUDED_PORTS = frozenset({20128})
    if discovered_url == DEFAULT_BASE_URL:
        for port in (8080, 8088, 8087, 8086, 8085, 8084, 8083, 8082, 8081, 8090):
            if port in _EXCLUDED_PORTS:
                continue
            url = f"http://127.0.0.1:{port}/v1"
            if probe_openai_models(url, timeout=0.3).ready:
                discovered_url = url
                break
    # The runtime model decides the preferred backend; nothing is hard-coded.
    active_choice = select_local_model()
    active_model = str(active_choice["filename"]) if active_choice else ""
    active_format = str(active_choice["format"]) if active_choice else ""
    if active_model and active_format == "gguf" and llama_ok:
        preferred = "llama-cpp-python"
    elif active_model and active_format != "gguf" and apple and mlx_ok:
        preferred = "mlx-lm"
    elif active_model and llama_ok:
        preferred = "llama-cpp-python"
    else:
        preferred = "http-fallback"
    auto_start = None
    if preferred == "mlx-lm" and active_choice is not None:
        auto_start = (
            "python -m mlx_lm server "
            f"--model {shlex.quote(str(active_choice['path']))} --port {DEFAULT_MLX_PORT}"
        )
    return {
        "apple_silicon": apple,
        "mlx_available": mlx_ok,
        "llama_cpp_available": llama_ok,
        "preferred_backend": preferred,
        "preferred_endpoint": discovered_url,
        "preferred_model": active_model,
        "in_process_gguf_path": str(active_choice["path"]) if active_choice else "",
        "auto_start_command": auto_start,
    }


def terminate_local_server(port: int = DEFAULT_MLX_PORT, timeout_sec: float = 3.0) -> bool:
    """Safely terminate any local server process listening on the given port across platforms.

    Uses psutil to find matching process IDs on Windows, macOS, and Linux,
    falling back to standard platform signals if needed.
    """
    terminated = False
    try:
        import psutil
        for conn in psutil.net_connections(kind="inet"):
            if conn.laddr and conn.laddr.port == port and conn.pid:
                try:
                    p = psutil.Process(conn.pid)
                    p.terminate()
                    try:
                        p.wait(timeout=timeout_sec)
                    except psutil.TimeoutExpired:
                        p.kill()
                    terminated = True
                except (psutil.NoSuchProcess, psutil.AccessDenied):
                    pass
    except Exception:
        # Fallback if psutil fails or permissions prevent full socket scan
        if shutil.which("lsof") is not None:
            try:
                cmd = f"lsof -ti:{int(port)} | xargs kill -9 2>/dev/null || true"
                subprocess.run(cmd, shell=True, timeout=int(timeout_sec))
                terminated = True
            except Exception:
                pass
    return terminated


def ensure_mlx_server_running(base_url: str = DEFAULT_BASE_URL,
                              model: Optional[str] = None,
                              port: int = DEFAULT_MLX_PORT,
                              start_if_missing: bool = False) -> bool:
    """Probe the local server.  Optionally launch mlx-lm.server in the
    background if ``start_if_missing`` is True and the endpoint is
    unreachable.

    Returns True when the server is responsive.
    """
    from .splash import probe_openai_models

    if probe_openai_models(base_url, timeout=0.75).ready:
        return True
    # Resolve model at run time; mlx-lm cannot serve GGUF directly
    choice = select_local_model(model)
    if not (start_if_missing and is_apple_silicon() and mlx_runtime_available()
            and choice is not None and choice["format"] != "gguf"):
        return False
    cmd = [sys.executable, "-m", "mlx_lm", "server", "--model", shlex.quote(str(choice["path"])), "--port", str(port)]
    if shutil.which("nohup") is not None:
        subprocess.Popen(
            ["nohup"] + cmd,
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            start_new_session=True,
        )
    else:
        subprocess.Popen(
            cmd,
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            start_new_session=True,
        )
    return True


# ---------------------------------------------------------------------------
# HTTP transport — robust to SSE streaming and non-streaming responses
# ---------------------------------------------------------------------------

def _post_chat_completion(url: str, payload: Dict[str, Any],
                          timeout: float) -> tuple[Optional[str], str, str]:
    """POST a chat completion and return ``(content, status, detail)``.

    The status is intentionally explicit so a scientific caller can
    distinguish transport failure, an empty response, and a response that
    cannot be interpreted as an OpenAI-compatible completion.
    """
    body = json.dumps(payload)
    try:
        proc = subprocess.run(
            ["curl", "-s", "--connect-timeout", "3",
             "--max-time", str(int(timeout)),
             "-H", "Content-Type: application/json",
             "-d", body, url],
            capture_output=True, text=True, timeout=timeout + 5,
        )
    except subprocess.TimeoutExpired as exc:
        return None, "transport_error", f"curl timed out: {exc}"
    except FileNotFoundError as exc:
        return None, "transport_error", f"curl unavailable: {exc}"
    except OSError as exc:
        return None, "transport_error", str(exc)

    if proc.returncode != 0:
        return None, "transport_error", (proc.stderr or f"curl exit {proc.returncode}").strip()
    raw = (proc.stdout or "").strip()
    if not raw:
        return None, "no_response", "empty HTTP response body"
    content = _extract_content(raw)
    if not content:
        return None, "invalid_response", "response did not contain assistant content"
    return content, "success", ""


_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", flags=re.DOTALL | re.IGNORECASE)
_THINK_UNCLOSED_RE = re.compile(r"<think>.*$", flags=re.DOTALL | re.IGNORECASE)


def _strip_thinking_and_fences(text: str) -> str:
    """Strip ``<think>...</think>`` reasoning blocks and markdown code fences."""
    content = str(text or "").strip()
    if not content:
        return ""
    content = _THINK_BLOCK_RE.sub("", content)
    content = _THINK_UNCLOSED_RE.sub("", content).strip()
    if content.startswith("```"):
        lines = [line for line in content.split("\n") if not line.startswith("```")]
        content = "\n".join(lines).strip()
    return content


def _resolve_gguf_threads(requested: Optional[int]) -> int:
    """Resolve CPU thread count for in-process GGUF without oversubscribing pooled workers."""
    if requested is not None:
        return max(1, int(requested))
    for env_key in ("EMOPYLAB_LLM_THREADS", "OMP_NUM_THREADS"):
        raw = os.environ.get(env_key)
        if raw:
            try:
                return max(1, int(raw))
            except ValueError:
                pass
    return max(1, min(8, os.cpu_count() or 8))


def _load_inprocess_llama(gguf_path: Optional[Path], n_ctx: int, n_threads: int) -> Any:
    """Validate and instantiate an in-process ``llama_cpp.Llama`` model."""
    if not llama_cpp_python_available():
        raise RuntimeError("in-process GGUF requires llama-cpp-python")
    if gguf_path is None or not gguf_path.is_file() or gguf_path.stat().st_size <= 0:
        raise FileNotFoundError(f"Local GGUF model not found: {gguf_path}")
    with gguf_path.open("rb") as model_file:
        if model_file.read(4) != b"GGUF":
            raise ValueError(f"Invalid GGUF magic header: {gguf_path}")
    from llama_cpp import Llama  # type: ignore[import-not-found]
    return Llama(
        model_path=str(gguf_path),
        n_ctx=int(n_ctx),
        n_threads=int(n_threads),
        n_gpu_layers=-1,
        verbose=False,
    )


def _filter_inprocess_kwargs(create_fn: Any, extra_body: Mapping[str, Any]) -> Dict[str, Any]:
    """Keep only ``extra_body`` keys accepted by ``Llama.create_chat_completion``."""
    if not extra_body:
        return {}
    try:
        sig = inspect.signature(create_fn)
    except (TypeError, ValueError):
        return {k: v for k, v in extra_body.items() if k != "chat_template_kwargs"}
    accepts_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
    if accepts_var_kw:
        return dict(extra_body)
    return {k: v for k, v in extra_body.items() if k in sig.parameters}


def _extract_content(raw: str) -> str:
    """Extract the assistant content from either a JSON body or SSE stream."""
    if raw.startswith("data:"):
        parts = []
        for line in raw.split("\n"):
            line = line.strip()
            if not line.startswith("data:"):
                continue
            chunk_str = line[len("data:"):].strip()
            if chunk_str == "[DONE]":
                break
            try:
                chunk = json.loads(chunk_str)
                delta = chunk.get("choices", [{}])[0].get("delta", {})
                p = delta.get("content", "")
                if p:
                    parts.append(p)
            except (json.JSONDecodeError, IndexError, KeyError):
                continue
        content = "".join(parts).strip()
    else:
        try:
            body = json.loads(raw)
            msg = body["choices"][0]["message"]
            content = str(msg.get("content") or "").strip()
        except (json.JSONDecodeError, KeyError, IndexError, TypeError, AttributeError):
            return ""
    return _strip_thinking_and_fences(content)


# ---------------------------------------------------------------------------
# Public client
# ---------------------------------------------------------------------------

class LocalLLMClient:
    """Uniform LLM client for EmoPyLab algorithms.

    Backend selection (highest priority first):
      1. **Explicit HTTP endpoint** (base_url or ``EMOPYLAB_LLM_URL``) reachable
         and serving models.
      2. **Local model in ``models/`` + ``llama_cpp`` available** — in-process
         GGUF runtime via ``Llama(model_path=...)``.
      3. **Any other reachable OpenAI-compatible HTTP server** as a fallback.

    The model is discovered at run time from ``models/``; no file name is
    compiled into this code.  Dropping a new archive in that directory
    switches the default for every caller without a code change.

    Callers should share a single ``LocalLLMClient`` instance to amortize
    connection setup.
    """

    def __init__(self,
                 base_url: Optional[str] = None,
                 model: Optional[str] = None,
                 model_name: Optional[str] = None,
                 timeout: float = DEFAULT_TIMEOUT,
                 temperature: float = DEFAULT_TEMPERATURE,
                 max_tokens: int = DEFAULT_MAX_TOKENS,
                 auto_start: bool = False,
                 use_inprocess_if_available: bool = True,
                 force_inprocess: bool = False,
                 model_path: Optional[str | Path] = None,
                 gguf_n_ctx: int = 512,
                 gguf_n_threads: Optional[int] = None,
                 extra_body: Optional[Dict[str, Any]] = None,
                 enable_thinking: Optional[bool] = False):
        from .splash import probe_openai_models

        def _clean_url(raw: Optional[str]) -> Optional[str]:
            if not raw:
                return None
            cleaned = str(raw).strip().rstrip("/")
            if cleaned.endswith("/chat/completions"):
                cleaned = cleaned[:-len("/chat/completions")].rstrip("/")
            return cleaned or None

        clean_base = _clean_url(base_url)
        clean_env = _clean_url(
            os.environ.get("EMOPYLAB_LLM_URL")
            or os.environ.get("EMOPYLAB_LMSTUDIO_URL")
        )
        operator_url = clean_base or clean_env
        operator_http_ready = bool(
            operator_url and probe_openai_models(operator_url, timeout=0.3).ready
        )

        # Operator-specified reachable HTTP endpoint (explicit base_url or EMOPYLAB_LLM_URL)
        # takes precedence over force_inprocess so pooled/Slurm workers can share one llama-server.
        self.force_inprocess = bool(force_inprocess) and not operator_http_ready
        if operator_http_ready:
            self.backend_info = {"preferred_endpoint": operator_url}
        elif self.force_inprocess:
            self.backend_info = {}
        else:
            self.backend_info = auto_backend_status()
        target_url = str(operator_url or self.backend_info.get("preferred_endpoint") or DEFAULT_BASE_URL)
        if (not self.force_inprocess and not operator_http_ready
                and not probe_openai_models(target_url, timeout=0.2).ready
                and self.backend_info.get("preferred_endpoint")):
            target_url = str(self.backend_info["preferred_endpoint"])
        self.base_url = _clean_url(target_url) or DEFAULT_BASE_URL
        self.timeout = float(timeout)
        self.temperature = float(max(0.0, min(temperature, 1.0)))
        self.max_tokens = int(max_tokens)
        self.extra_body = dict(extra_body or {})
        self.enable_thinking = enable_thinking
        self._resolved_model: Optional[str] = None
        self.call_count = 0
        self.last_call_status: Dict[str, Any] = {
            "status": "not_called",
            "detail": "",
            "latency_ms": 0.0,
            "model": "",
            "backend": "unresolved",
        }
        self.gguf_n_ctx = int(gguf_n_ctx)
        self.gguf_n_threads = _resolve_gguf_threads(gguf_n_threads)
        self._inprocess: Any = None

        # Dynamic local model resolution from models/ directory at this call time
        target_model_id = model_path or model_name or model or os.environ.get("EMOPYLAB_LLM_MODEL")
        local_gguf_path = resolve_local_model_path(target_model_id)
        requested_model = str(model or model_name or "").strip()
        explicit_http = bool(operator_http_ready or clean_base is not None)
        if local_gguf_path is not None and not explicit_http:
            self.model = local_gguf_path.name
        else:
            self.model = requested_model

        if self.force_inprocess:
            if local_gguf_path is None or not local_gguf_path.is_file():
                raise FileNotFoundError("Local GGUF model not found in models/")
            self._inprocess = _load_inprocess_llama(
                local_gguf_path, self.gguf_n_ctx, self.gguf_n_threads
            )
            self._resolved_model = str(local_gguf_path)
            self.last_call_status["model"] = self.model
            return

        _local_gguf_ready = (
            local_gguf_path is not None
            and local_gguf_path.is_file()
            and local_gguf_path.stat().st_size > 0
        )
        if (
            not operator_http_ready
            and _local_gguf_ready
            and use_inprocess_if_available
            and llama_cpp_python_available()
        ):
            try:
                self._inprocess = _load_inprocess_llama(
                    local_gguf_path, self.gguf_n_ctx, self.gguf_n_threads
                )
                logger.info("LocalLLMClient: in-process GGUF loaded from %s", local_gguf_path)
                self._resolved_model = str(local_gguf_path)
            except Exception as exc:
                logger.warning(
                    "Failed to load in-process GGUF (%s); falling back to HTTP server.",
                    exc,
                )
                self._inprocess = None
        self.last_call_status["model"] = self.model
        if auto_start and is_apple_silicon() and self._inprocess is None and not operator_http_ready:
            ensure_mlx_server_running(self.base_url, self.model, start_if_missing=True)
        if self._inprocess is None:
            self._resolved_model = self._resolve_model_id()
        elif self._resolved_model is None:
            self._resolved_model = str(local_gguf_path) if _local_gguf_ready else self.model

    @property
    def backend_name(self) -> str:
        if self._inprocess is not None:
            return "llama-cpp-python (in-process Metal/GPU)" if is_apple_silicon() else "llama-cpp-python (in-process)"
        if is_apple_silicon() and mlx_runtime_available():
            return "mlx-lm (HTTP server)"
        return "http (OpenAI-compatible)"

    def _resolve_model_id(self) -> str:
        """Return the best available model id from an HTTP server, or our model name."""
        import urllib.request
        import urllib.error
        url = self.base_url.rstrip("/") + "/models"
        try:
            with urllib.request.urlopen(url, timeout=2.0) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            ids = [m.get("id") for m in data.get("data", []) if m.get("id")]
            if self.model and self.model in ids:
                return self.model
            if self.model:
                model_name = Path(self.model).name.lower()
                model_stem = Path(self.model).stem.lower()
                for mid in ids:
                    mid_low = mid.lower()
                    if (model_name and model_name in mid_low) or (model_stem and model_stem in mid_low):
                        return mid
            if ids:
                return ids[0]
        except (urllib.error.URLError, ConnectionError, TimeoutError,
                json.JSONDecodeError, OSError):
            pass
        return self.model

    @property
    def resolved_model(self) -> str:
        return self._resolved_model or self.model

    def _set_last_call_status(self, status: str, detail: str,
                              started_at: float) -> None:
        self.last_call_status = {
            "status": status,
            "detail": detail,
            "latency_ms": round((time.perf_counter() - started_at) * 1000.0, 3),
            "model": self.resolved_model,
            "backend": self.backend_name,
        }

    def __call__(self, prompt: str,
                 system: Optional[str] = None,
                 json_only: bool = False) -> Optional[str]:
        """Dispatch a chat completion and expose a structured call status.

        The return type remains backward-compatible: assistant text on success,
        otherwise ``None``. Callers needing the reason inspect
        ``last_call_status``.
        """
        started_at = time.perf_counter()
        self.call_count += 1
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})

        # ----- In-process branch (Metal / CPU / CUDA via llama-cpp-python) -----
        if self._inprocess is not None:
            try:
                kwargs: Dict[str, Any] = {
                    "messages": messages,
                    "temperature": self.temperature,
                    "max_tokens": self.max_tokens,
                }
                kwargs.update(_filter_inprocess_kwargs(self._inprocess.create_chat_completion, self.extra_body))
                result = self._inprocess.create_chat_completion(**kwargs)
                raw_content = result["choices"][0]["message"].get("content") or ""
                content = _strip_thinking_and_fences(str(raw_content))
                if not content:
                    self._set_last_call_status("no_response", "in-process model returned empty content", started_at)
                    return None
                self._set_last_call_status("success", "", started_at)
                return content
            except Exception as exc:
                self._set_last_call_status("inprocess_error", str(exc), started_at)
                return None

        # ----- HTTP server branch (llama-server / mlx-lm / OpenAI-compatible) -----
        payload: Dict[str, Any] = {
            "model": self.resolved_model,
            "messages": messages,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "stream": False,
        }
        for key, value in self.extra_body.items():
            if key != "chat_template_kwargs":
                payload[key] = value
        user_template_kwargs = self.extra_body.get("chat_template_kwargs")
        if self.enable_thinking is not None or isinstance(user_template_kwargs, Mapping):
            template_kwargs = dict(user_template_kwargs) if isinstance(user_template_kwargs, Mapping) else {}
            if self.enable_thinking is not None:
                template_kwargs.setdefault("enable_thinking", bool(self.enable_thinking))
            payload["chat_template_kwargs"] = template_kwargs
        url = self.base_url.rstrip("/") + "/chat/completions"
        content, status, detail = _post_chat_completion(url, payload, self.timeout)
        self._set_last_call_status(status, detail, started_at)
        return content

    def json_call(self, prompt: str, system: Optional[str] = None) -> Optional[Any]:
        """Dispatch a chat completion and parse the response as JSON.

        Parsing status is recorded in ``last_call_status`` so an algorithm can
        distinguish invalid JSON from a transport or empty-response failure.
        """
        content = self(prompt, system=system, json_only=True)
        if not content:
            return None
        try:
            payload = json.loads(content)
            self.last_call_status["status"] = "success"
            return payload
        except json.JSONDecodeError:
            # Try to find the first JSON object/array in explanatory text.
            for opener, closer in (("{", "}"), ("[", "]")):
                start = content.find(opener)
                end = content.rfind(closer)
                if start != -1 and end > start:
                    try:
                        payload = json.loads(content[start:end + 1])
                        self.last_call_status["status"] = "success"
                        self.last_call_status["detail"] = "JSON recovered from explanatory content"
                        return payload
                    except json.JSONDecodeError:
                        continue
            self.last_call_status["status"] = "invalid_json"
            self.last_call_status["detail"] = "assistant content was not valid JSON"
            return None
