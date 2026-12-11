# lst-kit

lst-kit: an open-source AI harness for any model, including local LLMs.

Skills load when they are needed, tool output is shortened before the model reads it, and an orchestrator can hand a task to named workers.

lst-kit requires Python 3.11 or newer and has zero third-party runtime dependencies. Run it as `lst-kit` or import it as `lst_kit`.

## Quickstart

```bash
python -m pip install -e .
lst-kit init
lst-kit skills
lst-kit run "Summarize what a Rojo project is" --mock
```

`lst-kit init` writes `lst-kit.toml` when you do not already have one, creates `skills/`, and says whether anything is listening on the Ollama URL. It does not overwrite a config you already edited. `lst-kit skills` prints names and descriptions. The body of a skill stays out of the prompt until the agent calls `load_skill`.

A live run streams tokens on stderr. The HTTP client can retry temporary connection errors before a response starts. `lst-kit run --mock` skips the server. The two-worker example is `python examples/orchestrator_ollama.py --mock`.

## Ollama

After the quickstart, install Ollama. Open the Ollama app or run `ollama serve` in a separate terminal and leave it running. [Ollama download](https://ollama.com/download) · [Ollama CLI reference](https://docs.ollama.com/cli)

Run these commands from your lst-kit directory.

```bash
ollama pull llama3.2
lst-kit check
lst-kit run "Reply with the single word PONG. Do not call any tools." --text-tools
lst-kit usage
```

The default config uses `llama3.2` at `http://127.0.0.1:11434/v1` with no API key. `lst-kit check` shows that configuration. The first request can take longer while Ollama loads the model. The CLI streams `PONG` on stderr, then prints the final reply and token totals on stdout. A terminal showing both streams can display `PONGPONG`. The run writes `.lst-kit/usage.jsonl`, which `lst-kit usage` summarizes. After the model download, a local run works offline.

`--text-tools` uses lst-kit's text tool protocol. Use it with Llama 3.2, whose Ollama template asks for a function call when native tool definitions are present. [Llama 3.2 prompt template](https://ollama.com/library/llama3.2/blobs/966de95ca8a6)

To use a smaller model, run `ollama pull llama3.2:1b` and set these keys in the corresponding sections of `lst-kit.toml`.

```toml
[run]
model = "llama3.2:1b"
cheap_model = "llama3.2:1b"

[providers.ollama]
model = "llama3.2:1b"
```

Keep the other keys in those sections. Use `ollama ls` to check the installed model tag. If the model is missing, pull the exact tag selected in `lst-kit.toml`.

If Ollama listens on a different address, set `OLLAMA_HOST` in the terminal where you run lst-kit. For example, `export OLLAMA_HOST=http://127.0.0.1:11435` changes the server for `lst-kit check` and `lst-kit run`. lst-kit adds `/v1` when needed. If a run reports a refused connection, check that Ollama is running at the address shown by `lst-kit check`.

### Two-worker example

The example runs an orchestrator and two workers, `designer` and `scripter`, against the running Ollama server.

```bash
python examples/orchestrator_ollama.py
```

All three roles default to `llama3.2`. Pull each model before using it in the example. Each role can use a different model.

```bash
ollama pull qwen2.5-coder:1.5b
DESIGNER_MODEL=llama3.2 SCRIPTER_MODEL=qwen2.5-coder:1.5b python examples/orchestrator_ollama.py
```

Set `PLANNER_MODEL` to choose the orchestrator's model.

A small model sometimes ignores the handoff format. The run then ends with the prose it wrote. Use `--mock` for scripted replies from the same orchestrator.

## Config

`lst-kit.toml` in the current directory, or the path in `LST_KIT_CONFIG`. `api_key_env` names the environment variable that holds the key. Put keys only in the environment.

`[run]` chooses the main provider and the cheap one. Easy tasks (summarize, classify, translate, and the other words in `route.py`) go to the cheap model. Anything else, including a task the router does not recognize, stays on the main model.

These are all `kind = "openai"`, and they only differ by `base_url`: Ollama, LM Studio, llama.cpp server, vLLM, OpenRouter, Groq, xAI, and OpenAI. Anthropic is `kind = "anthropic"`. Gemini is `kind = "gemini"`. The checked-in config has a block for each. `lst-kit check` prints them and whether each key is set. It does not print the key.

## Add a skill

Make a folder with one `SKILL.md`. The frontmatter matches Claude Code and Codex skills, so an existing skill can be copied in.

```markdown
---
name: my-skill
description: When the agent should load this.
---

# What to do

Steps live here. v0.1 reads SKILL.md only.
```

Put the folder in `./skills`, in `~/.lst-kit/skills`, or add its parent to `[skills] paths`. When two skills share a name, the earlier path wins. The starter pack (Rojo, Lune, Selene, VFX, models, shaders) is inside the package. A skill with the same name in your folder replaces it.

## Add a provider

An OpenAI-compatible server is a config block, not new code:

```toml
[providers.mybox]
kind = "openai"
base_url = "http://127.0.0.1:1234/v1"
model = "local-model"
```

Set `[run] provider = "mybox"`. Add `api_key_env` only when the server wants a bearer token. Leave it off for a local server.

A protocol that is not chat completions needs a class with `complete(messages, *, model, temperature, max_tokens, cache_prefix)` in `src/lst_kit/provider.py`, and one branch in `build_provider` in `config.py`. Return a `Completion` using the token counts the API sent.

## Workers

`Orchestrator` hands a task to a named `Worker`. Each worker has its own provider and model.

The opening handoff is not counted. After that, two peer messages on a step are delivered. The third is not. It returns to the orchestrator as an escalation. A step that fails twice stops the run. A different step id has its own counters.

`send`, `buy`, `delete`, and `publish` wait for a human to type `yes`. `y` does not count. The same check watches `rm`, `git push`, `npm publish`, `rojo upload`, and a few other commands like them. After `yes`, deleting one file inside the workspace really deletes it. Sending, buying, and publishing are recorded and not performed. The terminal is not a sandbox: a command outside that list runs.

## Tokens

ANSI codes are stripped, repeated lines collapse, and a long log keeps its head, its tail, and the error lines.

The sample Rojo log in `examples/fixtures/rojo-build.log` goes from **9,604 characters to 1,286**. At 4 characters per token, that is about **2,079 tokens** the model does not read. The error line (`attempt to index nil with 'Parent'`) stays. The `debug chunk` spam does not.

A long transcript replaces the middle turns with one line each. That note is cut from the old messages. It does not call a model.

Anthropic gets a cache breakpoint when the system prompt is long enough for their API (about 4,000 characters). Shorter prompts are sent plain, because a breakpoint on a short prefix is rejected. OpenAI-compatible servers and Gemini cache on their side. `cached_tokens` is stored when the response includes it.

Every run appends `.lst-kit/usage.jsonl` and prints a total. `lst-kit usage` prices that log from `prices.toml` (USD per million input, output, cache write, and cache read tokens). Local models cost $0. Live providers record the API's token counts. When an OpenAI-compatible stream omits usage, the client marks its character-based estimate in the log. The mock also estimates tokens from character counts.

`budget_usd` in `[run]` is a soft cap. When the estimate reaches it, the agent is told once to ask before more work. The run is not stopped.

Live providers receive native tool definitions by default. A worker can fall back to the text protocol when a provider rejects tool definitions, and it accepts replies in `TOOL` / `FINAL` format. The terminal tool runs an argument list, not a shell. `rm`, `git push`, `npm publish`, and `rojo upload` still wait for `yes`.

A `[quiet]` reply from the orchestrator posts nothing. Results and failures wake it; progress notes wait for that wake, and notes a few seconds apart share one.

The cost split, stable prompt prefix, soft budget, single retry policy, tool-error boundary, and NOW/NEXT attention follow ideas from [design-agent](https://github.com/langchain-ai/design-agent) (Apache-2.0). The code here is not copied from that project.

## Tests

```bash
python -m unittest discover -s tests -v
python examples/orchestrator_ollama.py --mock
```

The default suite skips the live Ollama smoke test. Complete the quickstart install, start Ollama, and pull `llama3.2`, then enable the test from the repository root.

```bash
LST_KIT_LIVE_OLLAMA=1 python -m unittest discover -s tests -p 'test_ollama_live.py' -v
```

The test checks `/api/version`, runs the installed CLI with `--text-tools` in a temporary workspace, and requires a one-word `PONG` reply (case-insensitive). The usage log must contain one completion for the selected model with positive input and output token counts reported by Ollama. Once enabled, an unavailable server or missing model fails the test. To use a different installed chat model, set `LST_KIT_OLLAMA_MODEL` to its tag (for example, `llama3.2:1b`). To use a different server, set `OLLAMA_HOST` to its URL.

## License

MIT. See [LICENSE](LICENSE).
