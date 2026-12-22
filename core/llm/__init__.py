"""Language-model modules of the offline problem-formulation assistant.

Re-exports the local client (``LocalLLMClient``) used by ``core.llm.formulation``
to translate natural-language problem descriptions into vectorized problem
classes.  The model is discovered at run time from ``models/``; no file name is
compiled in.  No solver imports this package.
"""

from .local_llm import (
    DEFAULT_BASE_URL,
    DEFAULT_MLX_PORT,
    DEFAULT_TIMEOUT,
    LocalLLMClient,
    active_local_model_label,
    active_local_model_name,
    auto_backend_status,
    ensure_mlx_server_running,
    is_apple_silicon,
    list_local_models,
    llama_cpp_python_available,
    mlx_runtime_available,
    resolve_local_model_path,
    select_local_model,
)

from .splash import (
    EndpointProbe,
    LLMStartupUpdate,
    LocalLLMStartupCoordinator,
    EmoPyLabStartupSplash,
    SplashDecision,
    base_url_for_port,
    ensure_llm_ready_or_skip,
    find_available_local_port,
    probe_openai_models,
    show_startup_splash,
    wait_for_port,
    wait_for_server,
)

__all__ = [
    "DEFAULT_BASE_URL",
    "DEFAULT_MLX_PORT",
    "DEFAULT_TIMEOUT",
    "LocalLLMClient",
    "active_local_model_label",
    "active_local_model_name",
    "auto_backend_status",
    "EndpointProbe",
    "LLMStartupUpdate",
    "LocalLLMStartupCoordinator",
    "SplashDecision",
    "base_url_for_port",
    "ensure_llm_ready_or_skip",
    "find_available_local_port",
    "probe_openai_models",
    "show_startup_splash",
    "ensure_mlx_server_running",
    "is_apple_silicon",
    "llama_cpp_python_available",
    "mlx_runtime_available",
    "list_local_models",
    "resolve_local_model_path",
    "select_local_model",
    "wait_for_port",
    "wait_for_server",
]