"""Gateway settings, read from environment variables or .env.
Keeps URLs and keys out of the code, so moving from Ollama to vLLM is a config change."""

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    # extra="ignore": an unknown line in .env should not stop the server from starting.
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    upstream_base_url: str = "http://localhost:11434/v1"
    upstream_api_key: str = ""
    upstream_timeout_seconds: float = 120.0
    # Above this temperature the caller wants variety, so a stored answer would be wrong.
    max_cache_temperature: float = 0.3
    # 24 h: answers can go stale, so entries expire.
    cache_ttl_seconds: int = 86400
    # Similarity at or above this is a direct hit (the founder's 98%).
    tau_high: float = 0.98
    # Start of the grey zone [tau_low, tau_high), where the verifier decides; chosen in the
    # threshold study (see bench/results/threshold_summary.md).
    tau_low: float = 0.87
    # Verifier probability needed for a grey-zone hit; chosen in the threshold study
    # (see bench/results/threshold_summary.md).
    p_verify: float = 0.9
    # False = "pure tau_high" mode (no grey zone), used in the benchmark.
    verifier_enabled: bool = True
    verifier_model: str = "cross-encoder/quora-distilroberta-base"
    # 384-d vectors, small enough to run on CPU.
    embed_model: str = "BAAI/bge-small-en-v1.5"
    redis_url: str = "redis://localhost:6379"
    # "redis" or "memory"; memory needs no Docker.
    cache_backend: str = "redis"
    # Empty means the admin endpoint is disabled.
    admin_token: str = ""
    # Extra response headers for benchmarks; off in normal use, so clients don't learn
    # how close their question was to someone else's.
    debug_headers: bool = False
