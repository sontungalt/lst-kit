# Contributing

## Tests

Python 3.11 or newer. The runtime has no dependencies.

```bash
python -m pip install -e .
python -m unittest discover -s tests -v
python examples/orchestrator_ollama.py --mock
```

Use `MockProvider` or a local HTTP fixture for tests in the default suite. The [live Ollama smoke test](README.md#tests) runs only when enabled explicitly. It needs a running Ollama server and a model already pulled.

## Skills

A skill is a directory with `SKILL.md`. Frontmatter is `name` and `description`. The description is what sits in the prompt. The steps go in the body.

v0.1 does not load files next to `SKILL.md`. Keep the instructions in that one file so a dropped-in Claude Code or Codex skill still works if its steps are in `SKILL.md`.

Starter skills live in `src/lst_kit/pack/`.

## Providers

An OpenAI-compatible endpoint is a block in `lst-kit.toml`. It does not need an adapter.

Anything else implements `complete` and returns a `Completion`. Add one branch in `build_provider`. Copy token counts from the response. Keys come from the environment named by `api_key_env`, never from the config file and never from the command line.

## Out of scope for v0.1

Keep the program a CLI and a library. Skip a web UI, a vector store, MCP, streaming, and HTTP retries.

Prefer the standard library over a new dependency. Keep context trimming extractive, so a summary cannot spend a model call. `send`, `buy`, and `publish` stay recorded approvals. `rm`, `git push`, `npm publish`, and `rojo upload` stay behind the gate.
