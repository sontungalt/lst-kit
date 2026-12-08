# lst-kit

lst-kit: an open-source AI harness for any model, including local LLMs.

Skills load when they are needed, tool output is shortened before the model reads it, and an orchestrator can hand a task to named workers.

It is written in Python. The command is `lst-kit`. Code imports it as `lst_kit`, because a Python module name cannot contain a hyphen. Python 3.11 already includes TOML, JSON, HTTP, and `unittest`, so a checkout runs after one `pip install` with nothing else to compile. The same source runs offline against Ollama.

## Quickstart

```bash
python -m pip install -e .
lst-kit init
lst-kit skills
lst-kit run "Summarize what a Rojo project is" --mock
```

`lst-kit init` writes `lst-kit.toml` when you do not already have one, creates `skills/`, and says whether anything is listening on the Ollama URL. It does not overwrite a config you already edited. `lst-kit skills` prints names and descriptions. The body of a skill stays out of the prompt until the agent calls `load_skill`.

A live run streams tokens on stderr and tries a dropped connection once. `lst-kit run --mock` skips the server. The two-worker example is `python examples/orchestrator_ollama.py --mock`.

## Ollama

The example runs one orchestrator and two workers, `designer` and `scripter`. The model is **llama3.2**.

```bash
ollama pull llama3.2
ollama serve
python examples/orchestrator_ollama.py
```

`ollama serve` is only needed when the server is not already running. The client uses `http://127.0.0.1:11434/v1`. Set `OLLAMA_HOST` if it listens somewhere else. If init says nothing is listening, start Ollama before a live run.

Each worker can use its own model. Both default to `llama3.2`:

```bash
DESIGNER_MODEL=llama3.2 SCRIPTER_MODEL=qwen2.5-coder:1.5b python examples/orchestrator_ollama.py
```

`PLANNER_MODEL` is the orchestrator, and it defaults to `llama3.2` too.

A small model sometimes ignores the handoff format. The run then ends with the prose it wrote. `--mock` is the deterministic path. It uses the same orchestrator with scripted replies, and it is what the tests run.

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

Every run appends `.lst-kit/usage.jsonl` and prints a total. `lst-kit usage` prices that log from `prices.toml` (USD per million tokens: input, output, cache write, cache read). Local models are 0. The mock estimates tokens as characters/4. Live providers store the API's numbers.

`budget_usd` in `[run]` is a soft cap. When the estimate reaches it, the agent is told once to ask before more work. The run is not stopped.

Live providers are sent real tool definitions. A local model that rejects them, or answers in the `TOOL` / `FINAL` text, still works. The terminal tool runs an argument list, not a shell. `rm`, `git push`, `npm publish`, and `rojo upload` still wait for `yes`.

A `[quiet]` reply from the orchestrator posts nothing. Results and failures wake it; progress notes wait for that wake, and notes a few seconds apart share one.

The cost split, stable prompt prefix, soft budget, single retry policy, tool-error boundary, and NOW/NEXT attention follow ideas from [design-agent](https://github.com/langchain-ai/design-agent) (Apache-2.0). The code here is not copied from that project.

## Tests

```bash
python -m unittest discover -s tests -v
python examples/orchestrator_ollama.py --mock
```

## License

MIT. See [LICENSE](LICENSE).
