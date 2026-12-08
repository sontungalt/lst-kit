"""Load lst-kit.toml. API keys stay in the environment."""

import os
import tomllib
from dataclasses import dataclass
from pathlib import Path

from lst_kit.provider import AnthropicProvider, GeminiProvider, OpenAICompatProvider, Provider
from lst_kit.types import HarnessError

INIT_TOML = """\
# Written by `lst-kit init`. Put API keys in the environment, not here.

[run]
provider = "ollama"
model = "llama3.2"
cheap_provider = "ollama"
cheap_model = "llama3.2"
request_timeout = 120

[skills]
paths = ["skills"]

[providers.ollama]
kind = "openai"
base_url = "http://127.0.0.1:11434/v1"
model = "llama3.2"
"""


@dataclass(frozen=True)
class ProviderSpec:
    name: str
    kind: str
    model: str
    base_url: str = ""
    api_key_env: str = ""


@dataclass(frozen=True)
class Config:
    provider: str
    model: str
    cheap_provider: str
    cheap_model: str
    providers: dict[str, ProviderSpec]
    skill_paths: tuple[Path, ...]
    context_budget: int = 6000
    max_steps: int = 8
    timeout: float = 120
    budget_usd: float | None = None
    path: Path | None = None


def default_config() -> Config:
    ollama = ProviderSpec(
        name="ollama",
        kind="openai",
        model="llama3.2",
        base_url="http://127.0.0.1:11434/v1",
    )
    return Config(
        provider="ollama",
        model="llama3.2",
        cheap_provider="ollama",
        cheap_model="llama3.2",
        providers={"ollama": ollama},
        skill_paths=(),
    )


def resolve_config_path(path: Path | None = None) -> Path | None:
    if path is not None:
        return path
    env = os.environ.get("LST_KIT_CONFIG")
    if env:
        return Path(env).expanduser()
    cwd = Path.cwd() / "lst-kit.toml"
    if cwd.is_file():
        return cwd
    return None


def load_config(path: Path | None = None) -> Config:
    file = resolve_config_path(path)
    if file is None:
        return default_config()
    if not file.is_file():
        raise HarnessError(f"config not found: {file}")
    with file.open("rb") as handle:
        data = tomllib.load(handle)
    run = data.get("run") or {}
    providers = {
        name: _provider_spec(name, spec or {})
        for name, spec in (data.get("providers") or {}).items()
    }
    if "ollama" not in providers:
        providers["ollama"] = default_config().providers["ollama"]
    provider_name = str(run.get("provider") or "ollama")
    cheap_name = str(run.get("cheap_provider") or provider_name)
    if provider_name not in providers:
        raise HarnessError(f"run.provider {provider_name!r} is not defined")
    if cheap_name not in providers:
        raise HarnessError(f"run.cheap_provider {cheap_name!r} is not defined")
    model = str(run.get("model") or providers[provider_name].model)
    cheap_model = str(run.get("cheap_model") or providers[cheap_name].model)
    return Config(
        provider=provider_name,
        model=model,
        cheap_provider=cheap_name,
        cheap_model=cheap_model,
        providers=providers,
        skill_paths=_skill_paths(data, file.parent),
        context_budget=int(run.get("context_token_budget") or 6000),
        max_steps=int(run.get("max_steps") or 8),
        timeout=float(run.get("request_timeout") or 120),
        budget_usd=None if run.get("budget_usd") is None else float(run.get("budget_usd")),
        path=file,
    )


def build_provider(spec: ProviderSpec, *, timeout: float) -> Provider:
    key = os.environ.get(spec.api_key_env, "").strip() if spec.api_key_env else ""
    api_key = key or None
    if spec.kind == "openai":
        if not spec.base_url:
            raise HarnessError(f"{spec.name} needs base_url")
        return OpenAICompatProvider(
            spec.name,
            spec.base_url,
            api_key=api_key,
            api_key_env=spec.api_key_env,
            timeout=timeout,
        )
    if spec.kind == "anthropic":
        return AnthropicProvider(
            spec.name,
            api_key=api_key,
            api_key_env=spec.api_key_env or "ANTHROPIC_API_KEY",
            timeout=timeout,
        )
    if spec.kind == "gemini":
        return GeminiProvider(
            spec.name,
            api_key=api_key,
            api_key_env=spec.api_key_env or "GEMINI_API_KEY",
            timeout=timeout,
        )
    raise HarnessError(f"unknown provider kind {spec.kind!r} on {spec.name}")


def _provider_spec(name: str, spec: dict) -> ProviderSpec:
    kind = str(spec.get("kind") or "")
    if kind not in {"openai", "anthropic", "gemini"}:
        raise HarnessError(f"provider {name} kind must be openai, anthropic, or gemini")
    base_url = str(spec.get("base_url") or "")
    if name == "ollama":
        base_url = _ollama_base(base_url)
    return ProviderSpec(
        name=name,
        kind=kind,
        model=str(spec.get("model") or ""),
        base_url=base_url,
        api_key_env=str(spec.get("api_key_env") or ""),
    )


def _ollama_base(base_url: str) -> str:
    host = os.environ.get("OLLAMA_HOST", "").strip().rstrip("/")
    if not host:
        return base_url
    if host.endswith("/v1"):
        return host
    return host + "/v1"


def _skill_paths(data: dict, base: Path) -> tuple[Path, ...]:
    raw = (data.get("skills") or {}).get("paths") or []
    paths: list[Path] = []
    for item in raw:
        path = Path(os.path.expanduser(str(item)))
        if not path.is_absolute():
            path = base / path
        paths.append(path)
    return tuple(paths)
