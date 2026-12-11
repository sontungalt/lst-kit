"""Load lst-kit.toml. API keys stay in the environment."""

import os
import tomllib
from dataclasses import dataclass, replace
from pathlib import Path

from lst_kit.codex_provider import CodexProvider
from lst_kit.credentials import CredentialFilter
from lst_kit.provider import AnthropicProvider, GeminiProvider, OpenAICompatProvider, Provider
from lst_kit.types import HarnessError
from lst_kit.verification import VerificationSpec, load_verification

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

[providers.codex]
kind = "codex"
model = "default"
"""


@dataclass(frozen=True)
class ProviderSpec:
    name: str
    kind: str
    model: str
    base_url: str = ""
    api_key_env: str = ""

    @property
    def key_env(self) -> str:
        return self.api_key_env or {"anthropic": "ANTHROPIC_API_KEY", "gemini": "GEMINI_API_KEY"}.get(self.kind, "")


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
    implicit_ollama: bool = False
    verification: VerificationSpec | None = None

    def credential_filter(self) -> CredentialFilter:
        return CredentialFilter(names=(spec.key_env for spec in self.providers.values()))


def default_config() -> Config:
    ollama = ProviderSpec(
        name="ollama",
        kind="openai",
        model="llama3.2",
        base_url=_ollama_base("http://127.0.0.1:11434/v1"),
    )
    return Config(
        provider="ollama",
        model="llama3.2",
        cheap_provider="ollama",
        cheap_model="llama3.2",
        providers={"ollama": ollama, "codex": ProviderSpec("codex", "codex", "default")},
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
    try:
        data = tomllib.loads(file.read_text(encoding="utf-8-sig"))
    except (OSError, UnicodeError):
        raise HarnessError(f"Could not read {file}. Check access and save it as UTF-8.") from None
    except tomllib.TOMLDecodeError as exc:
        raise HarnessError(f"Invalid TOML in {file}. {exc}") from None
    for key in ("run", "providers", "skills"):
        if not isinstance(data.get(key, {}), dict):
            raise HarnessError(f"Expected a [{key}] table in {file}.")
    if any(not isinstance(spec, dict) for spec in data.get("providers", {}).values()):
        raise HarnessError(f"Use a [providers.NAME] table for each provider in {file}.")
    paths = data.get("skills", {}).get("paths", [])
    if not isinstance(paths, list) or not all(isinstance(item, str) for item in paths):
        raise HarnessError(f"skills.paths must be a list of paths in {file}.")
    run = data.get("run", {})
    providers = {
        name: _provider_spec(name, spec or {})
        for name, spec in (data.get("providers") or {}).items()
    }
    implicit_ollama = "ollama" not in providers
    if implicit_ollama:
        providers["ollama"] = default_config().providers["ollama"]
    providers.setdefault("codex", ProviderSpec("codex", "codex", "default"))
    provider_name = str(run.get("provider") or "ollama")
    cheap_name = str(run.get("cheap_provider") or provider_name)
    if provider_name not in providers:
        raise HarnessError(f"run.provider {provider_name!r} is not defined")
    if cheap_name not in providers:
        raise HarnessError(f"run.cheap_provider {cheap_name!r} is not defined")
    model = str(run.get("model") or providers[provider_name].model)
    cheap_model = str(run.get("cheap_model") or providers[cheap_name].model)
    try:
        context_budget = int(run.get("context_token_budget") or 6000)
        max_steps = int(run.get("max_steps") or 8)
        timeout = float(run.get("request_timeout") or 120)
        budget_usd = None if run.get("budget_usd") is None else float(run["budget_usd"])
    except (ValueError, TypeError, OverflowError):
        raise HarnessError(f"Check the numeric step, timeout and budget settings under [run] in {file}.") from None
    return Config(
        provider=provider_name,
        model=model,
        cheap_provider=cheap_name,
        cheap_model=cheap_model,
        providers=providers,
        skill_paths=_skill_paths(data, file.parent),
        context_budget=context_budget,
        max_steps=max_steps,
        timeout=timeout,
        budget_usd=budget_usd,
        path=file,
        implicit_ollama=implicit_ollama,
        verification=load_verification(data.get("verification")),
    )


def select_provider(config: Config, name: str | None) -> Config:
    if name is None:
        return config
    if name not in config.providers:
        raise HarnessError(f"provider {name!r} is not defined")
    model = config.model if name == config.provider else config.providers[name].model
    return replace(config, provider=name, model=model, cheap_provider=name, cheap_model=model)


def build_provider(spec: ProviderSpec, *, timeout: float) -> Provider:
    if spec.kind == "codex":
        return CodexProvider(spec.name, timeout=timeout)
    key_env = spec.key_env
    key = os.environ.get(key_env, "").strip() if key_env else ""
    api_key = key or None
    if spec.kind == "openai":
        if not spec.base_url:
            raise HarnessError(f"{spec.name} needs base_url")
        return OpenAICompatProvider(
            spec.name,
            spec.base_url,
            api_key=api_key,
            api_key_env=key_env,
            timeout=timeout,
        )
    if spec.kind == "anthropic":
        return AnthropicProvider(
            spec.name,
            api_key=api_key,
            api_key_env=key_env,
            timeout=timeout,
        )
    if spec.kind == "gemini":
        return GeminiProvider(
            spec.name,
            api_key=api_key,
            api_key_env=key_env,
            timeout=timeout,
        )
    raise HarnessError(f"unknown provider kind {spec.kind!r} on {spec.name}")


def _provider_spec(name: str, spec: dict) -> ProviderSpec:
    kind = str(spec.get("kind") or "")
    if kind not in {"openai", "anthropic", "gemini", "codex"}:
        raise HarnessError(f"provider {name} kind must be openai, anthropic, gemini, or codex")
    base_url = str(spec.get("base_url") or "")
    if kind == "codex" and (base_url or spec.get("api_key_env")):
        raise HarnessError(f"provider {name} uses Codex CLI authentication. Remove base_url and api_key_env.")
    if name == "ollama" and kind == "openai":
        base_url = _ollama_base(base_url)
    return ProviderSpec(
        name=name,
        kind=kind,
        model=str(spec.get("model") or ("default" if kind == "codex" else "")),
        base_url=base_url,
        api_key_env=str(spec.get("api_key_env") or ""),
    )


def _ollama_base(base_url: str) -> str:
    host = os.environ.get("OLLAMA_HOST", "").strip().rstrip("/")
    if not host:
        return base_url
    if "://" not in host:
        host = "http://" + host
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
