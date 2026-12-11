"""Live, read-only diagnostics for the configured provider endpoints."""

import os
from collections.abc import Iterator
from dataclasses import dataclass
from http.client import HTTPException
from urllib.parse import quote, urlsplit

from lst_kit.codex_provider import check_codex_login
from lst_kit.config import Config, ProviderSpec
from lst_kit.provider import ANTHROPIC_API_BASE, GEMINI_API_BASE, api_headers, get_json
from lst_kit.types import HarnessError, ProviderHTTPError

_KEY_REQUIRED_HOSTS = {"api.openai.com", "api.groq.com", "api.x.ai"}


@dataclass(frozen=True)
class Check:
    label: str
    ok: bool
    detail: str


def checks(config: Config) -> Iterator[Check]:
    ollama_host_set = bool(os.getenv("OLLAMA_HOST", "").strip())
    timeout = min(config.timeout, 5)
    for spec in config.providers.values():
        active = spec.name in (config.provider, config.cheap_provider)
        if spec.kind == "codex":
            if active:
                try:
                    check_codex_login(timeout)
                except HarnessError as exc:
                    yield Check(f"{spec.name} login", False, str(exc))
                else:
                    yield Check(f"{spec.name} login", True, "Codex CLI reports a ChatGPT sign-in")
            continue
        if spec.name == "ollama" and config.implicit_ollama and not (active or ollama_host_set):
            continue
        models = [spec.model] if spec.model else []
        if spec.name == config.provider:
            models.append(config.model)
        if spec.name == config.cheap_provider:
            models.append(config.cheap_model)
        yield from _provider_checks(spec, tuple(dict.fromkeys(models)), timeout)


def _provider_checks(spec: ProviderSpec, models: tuple[str, ...], timeout: float) -> Iterator[Check]:
    env = spec.key_env
    key = os.getenv(env, "").strip() if env else ""
    key_label = f"{spec.name} key {env}"
    key_fix = f"Set {env} to a key with access to {spec.name}, then retry."
    base = spec.base_url.rstrip("/")
    if spec.name == "ollama":
        yield _ollama_check(spec, base, key, timeout)
    if "" in models:
        yield Check(_model_label(spec, ""), False, "set a model in lst-kit.toml for this provider.")
        models = tuple(model for model in models if model)
    if env and not key:
        yield Check(key_label, False, f"missing. {key_fix}")
        for model in models:
            yield Check(_model_label(spec, model), False, f"could not verify. {key_fix}")
        return

    if spec.kind == "gemini":
        base, path, field, id_field = GEMINI_API_BASE, "/models?pageSize=1", "models", "name"
    elif spec.kind == "anthropic":
        base, path, field, id_field = ANTHROPIC_API_BASE, "/models?limit=1", "data", "id"
    else:
        path, field, id_field = "/models", "data", "id"
    url = base + path
    openrouter = base == "https://openrouter.ai/api/v1"
    if openrouter and key:
        try:
            data = _fetch(spec, base + "/key", key, timeout)
            info = data.get("data")
            if not isinstance(info, dict) or not isinstance(info.get("label"), str):
                raise HarnessError("unexpected key metadata")
        except HarnessError as exc:
            yield Check(key_label, False, f"{_reason(exc)}. {key_fix}")
        else:
            yield Check(key_label, True, "key endpoint accepted authentication")

    try:
        data = _fetch(spec, url, key, timeout)
        available = _model_ids(data, field, id_field)
    except HarnessError as exc:
        fix = _endpoint_fix(spec)
        if key and not openrouter:
            if isinstance(exc, ProviderHTTPError) and exc.status in {400, 401, 403}:
                fix = key_fix
            yield Check(key_label, False, f"{_reason(exc)}. {fix}")
        for model in models:
            yield Check(_model_label(spec, model), False, f"could not verify. {_reason(exc)}. {fix}")
        return

    if key and not openrouter:
        protected_catalog = spec.kind != "openai" or urlsplit(url).hostname in _KEY_REQUIRED_HOSTS
        if protected_catalog or _requires_key(spec, url, timeout):
            yield Check(key_label, True, "model endpoint accepted authentication")
        else:
            yield Check(key_label, False, "could not verify. Check that the model endpoint requires the key.")

    for model in models:
        label = _model_label(spec, model)
        if spec.kind != "openai":
            yield _model_detail(spec, base, model, key, timeout)
        elif _in_catalog(spec, model, available):
            yield Check(label, True, "listed by the provider")
        else:
            yield Check(label, False, f"missing from the model list. {_model_fix(spec, model)}")


def _fetch(spec: ProviderSpec, url: str, key: str, timeout: float) -> dict:
    try:
        return get_json(
            url, api_headers(spec.kind, key), timeout, provider=spec.name, api_key_env=spec.key_env if key else "",
        )
    except (OSError, ValueError, HTTPException):
        raise HarnessError("invalid endpoint URL or unreadable response") from None


def _requires_key(spec: ProviderSpec, url: str, timeout: float) -> bool:
    """A successful call with a header only proves authentication on a protected endpoint."""
    try:
        _fetch(spec, url, "", timeout)
    except ProviderHTTPError as exc:
        return exc.status in {401, 403}
    except HarnessError:
        pass
    return False


def _ollama_check(spec: ProviderSpec, base: str, key: str, timeout: float) -> Check:
    try:
        data = _fetch(spec, base.removesuffix("/v1") + "/api/version", key, timeout)
        if not isinstance(data.get("version"), str) or not data["version"]:
            raise HarnessError("unexpected Ollama version response")
    except HarnessError as exc:
        return Check("ollama reachability", False, f"{_reason(exc)}. {_endpoint_fix(spec)}")
    return Check("ollama reachability", True, "Ollama answered /api/version")


def _model_detail(spec: ProviderSpec, base: str, model: str, key: str, timeout: float) -> Check:
    gemini = spec.kind == "gemini"
    model_id = model.removeprefix("models/") if gemini else model
    try:
        data = _fetch(spec, f"{base}/models/{quote(model_id, safe='')}", key, timeout)
        if not isinstance(data.get("name" if gemini else "id"), str):
            raise HarnessError("unexpected model metadata")
        methods = data.get("supportedGenerationMethods")
        if gemini and (not isinstance(methods, list) or "generateContent" not in methods):
            raise HarnessError("model does not support generateContent")
    except HarnessError as exc:
        return Check(_model_label(spec, model), False, f"{_reason(exc)}. {_model_fix(spec, model)}")
    return Check(_model_label(spec, model), True, "found by the provider")


def _model_ids(data: dict, field: str, id_field: str) -> set[str]:
    rows = data.get(field)
    if not isinstance(rows, list) or any(
        not isinstance(row, dict) or not isinstance(row.get(id_field), str) for row in rows
    ):
        raise HarnessError("unexpected model list response")
    return {row[id_field] for row in rows}


def _in_catalog(spec: ProviderSpec, model: str, ids: set[str]) -> bool:
    if model in ids:
        return True
    return spec.name == "ollama" and ":" not in model.rsplit("/", 1)[-1] and f"{model}:latest" in ids


def _model_label(spec: ProviderSpec, model: str) -> str:
    return f"{spec.name} model {model or '(unset)'}"


def _model_fix(spec: ProviderSpec, model: str) -> str:
    if spec.name == "ollama":
        return f"Run `ollama pull {model}` on the Ollama host or select an installed model."
    return f"Check model access for {spec.name} and select an available chat model ID in lst-kit.toml."


def _endpoint_fix(spec: ProviderSpec) -> str:
    if spec.name == "ollama":
        return "Start `ollama serve` and verify OLLAMA_HOST or providers.ollama.base_url."
    if spec.kind == "openai":
        return f"Verify providers.{spec.name}.base_url and that the server is reachable."
    return f"Verify network access to {spec.name} and retry."


def _reason(exc: HarnessError) -> str:
    if isinstance(exc, ProviderHTTPError) and exc.status not in {401, 403}:
        return f"HTTP {exc.status}"
    if exc.retry:
        return "could not reach the endpoint"
    return str(exc).rstrip(".")
