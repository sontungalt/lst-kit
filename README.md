# lst-kit

lst-kit is a general-purpose, open-source AI harness for local and hosted models. Use it for coding, repository review, writing, or any task you can express as a prompt. The included game-development skills are optional workflows.

Skills load when they are needed, tool output is shortened before the model reads it, and an orchestrator can hand a task to named workers.

lst-kit requires Python 3.11 or newer and has zero third-party runtime dependencies. Run it as `lst-kit` or import it as `lst_kit`.

## Try workspace memory

Extract the whole ZIP. Open a terminal in the folder containing `try_memory.py`, `src` and `tests`. The offline test needs only Python 3.11 or newer.

| Platform | Offline test | Optional live Codex test |
| --- | --- | --- |
| Windows | `py try_memory.py` | `py try_memory.py --codex` |
| macOS or Linux | `python3 try_memory.py` | `python3 try_memory.py --codex` |

Expect **four PASS lines** offline. The harness uses simulated replies and disposable projects to check recall, private mode, credential filtering and recovery of older details. It ignores your normal project config and clears the test environment of personal keys.

The live test requires a signed-in Codex CLI and uses your allowance for three requests. A fresh session should recall a random label. A private session should answer `UNKNOWN`. Both tests remove their temporary projects when they finish.

If Python cannot find `try_memory.py`, open the inner extracted folder. If the launcher reports an older Python version, use a Python 3.11+ interpreter such as `py -3.12 try_memory.py` on Windows with Python 3.12 installed.

## Quickstart

```bash
python -m pip install -e .
lst-kit init
lst-kit skills
lst-kit run "Summarize this workspace" --mock
```

`lst-kit init` sets up `lst-kit.toml`, `skills/` and `.lst-kit/worktree.md`, keeps existing edits, and checks the Ollama URL. `lst-kit skills` prints names and descriptions. The body of a skill stays out of the prompt until the agent calls `load_skill`.

The HTTP client can retry temporary connection errors before a response starts. The console releases provider output after credential filtering, including output received in streamed chunks. `lst-kit run --mock` skips the server. The two-worker example is `python examples/orchestrator_ollama.py --mock`.

## Workspace memory

By default, the CLI saves each prompt to **`.lst-kit/worktree.md`** under the selected `--workspace`. Future runs use that file as context. This works across providers and leaves model weights unchanged.

For example, tell the harness “Our dashboard is called Juniper.” In a fresh session, ask “What is the dashboard called?” The harness looks for matching words in past prompts and can include the sentence about Juniper with your question. With `--private`, it skips the file in both directions.

```bash
lst-kit run "Use metres for distance labels in this project."
lst-kit run "Write a label for the short route."
lst-kit run --private "Try a one-off variation."
```

- **Notes** holds preferences you want to keep in view. Edit this section directly. Keep it short so it fits in the prompt.
- **Prompt history** records your filtered `run` and `audio` tasks, `workflow` goals, and `--focus` text for reviews and audits that reach the model. Each request gets one entry, including mock runs. Generated diffs, tool results, assistant replies, worker assignments and verification resumes add no entries.
- **Recall** starts with notes and the two most recent prompts. It skips repeats of the current request and ranks older prompts by shared words. For long messages it selects a matching passage that fits the remaining space. A workflow shares the same selection with the king and workers. Memory uses spare space after trimming, up to 3,000 characters and one eighth of a positive context budget. The current request takes priority.

Use **`--private`** with any of those commands to skip reading and updating memory. Private verified workflows save a placeholder for the goal in the checkpoint. The selected provider still receives the current task. Usage totals, requested traces, verification output, shell history and normal tool access are separate from memory.

The file is local, editable plaintext. A future run can send selected excerpts to any provider you choose, including a worker's provider. The harness filters configured credential values and common secret formats before saving and again on recall. Keep sensitive material out of prompts. Check Git ignore rules before sharing a project. To forget an entry, remove its heading and text. To start fresh, remove the file. The next regular prompt recreates it.

## Repository workflows

For local reviews, audits and debt searches, run inside a Git checkout or pass `--workspace PATH` to select one. The release ZIP has no Git history. The memory test works without Git.

Local Git commands inspect the selected project folder and its subfolders. Pull request reviews use the supplied PR diff. Both exclude files under `.lst-kit/` from review evidence, including tracked history, usage logs and verification checkpoints. Use `--private` to also skip the usual memory excerpts.

| Command | What it does |
| --- | --- |
| `lst-kit help [command]` | Lists commands or shows options for one command. |
| `lst-kit review [target]` | Reviews uncommitted changes, staged changes, a branch, or a GitHub pull request. |
| `lst-kit ultra review` | Requests a second review pass that challenges findings and checks edge cases. `lst-kit ultra-review` is a shorthand. |
| `lst-kit audit` | Maps the repository and reports its highest-priority findings. |
| `lst-kit debt [marker]` | Lists literal matches for `shortcut:` or your own marker, with file and line numbers. |
| `lst-kit gain` / `lst-kit band` | Shows measured spend, calls, and cache usage from the local usage log. |

```bash
lst-kit review staged
lst-kit review branch --base origin/main
lst-kit review https://github.com/org/repo/pull/123
lst-kit ultra review --focus "error recovery"
lst-kit audit --mode lite --workspace ./my-project
lst-kit debt TODO
```

`review` defaults to uncommitted changes, including untracked file names. Branch review defaults to the configured upstream. PR review requires GitHub CLI. `review` and `audit` use the configured model and give it read-only tools. With a hosted model, the diff, file names, and file contents read during the workflow can be sent to that provider. Use `--mode lite`, `full`, `ultra`, or `off` to select the amount of review guidance for the invocation. `full` is the default. The reports describe what they inspected and any coverage limits.

The command layout draws inspiration from Ponytail. `band` is a terminal usage summary in lst-kit. [Ponytail command reference](https://github.com/DietrichGebert/ponytail#commands)

## Coordinate agents

```bash
lst-kit workflow "Review a proposal and write a short recommendation" --mock --trace
lst-kit workflow "Summarize this research and check its assumptions" --worker researcher --worker reviewer --jobs 2 --trace
lst-kit workflow "Update the README and verify the examples" --worker editor --allow-writes --always-allow --trace
```

The king agent owns the goal and returns one answer. It sends focused assignments to named workers and can batch independent read-only tasks into one round of results. `--jobs` limits concurrent workers in a batch and defaults to four. Workers can ask their peers for evidence through the orchestrator. A reply returns with the worker's assignment and original question so it can finish its work. `--max-rounds` bounds king calls, `--max-exchanges` caps peer messages per step, and two failures stop a step.

The king uses the configured main model. Workers use that model by default, and `--worker NAME=PROVIDER/MODEL` pins a worker to another configured model.

Workers start with read-only tools. `--allow-writes` enables the regular tools for individual assignments from the king. Batch work and peer consultations use read-only tools. With `--always-allow`, the workflow automatically approves each `lst-kit` tool approval hook for that invocation. Host permissions govern execution.

### Codex with ChatGPT sign-in

```bash
lst-kit doctor --provider codex
lst-kit workflow "Review this proposal and cite the evidence" --provider codex --worker analyst --worker reviewer --verify --trace
```

The Codex provider uses the installed CLI's saved ChatGPT sign-in. The king and unpinned workers use that provider when selected with `--provider codex`. Set the model under `[providers.codex]` or use `default` to let Codex choose. To pin an individual worker, use `--worker NAME=codex/MODEL`.

The adapter passes filtered messages to an ephemeral Codex turn over stdin and collects the reply and token counts from JSON events. The child runs read-only in an empty temporary directory with shell tools, hooks, apps, web search, and delegation disabled. `lst-kit` handles tool calls and checks through its own workflow. [Codex non-interactive mode](https://learn.chatgpt.com/docs/non-interactive-mode)

Model-controlled subprocesses receive a limited runtime environment. The harness blocks direct model reads of common credential files and filters known credential values and common token formats from messages, tool output, errors, traces, and verification records. HTTP providers send their configured credentials in authentication headers and require HTTPS outside loopback. The host governs filesystem and network access for terminal commands.

### Verified completion

```bash
lst-kit workflow "Verify the repository" --mock --verify
lst-kit workflow "Fix the parser regression" --worker editor --allow-writes --verify
lst-kit workflow --resume RUN_ID
```

`--verify` runs the configured checks when the king signals completion. All checks must pass against the current verification inputs for the workflow to exit successfully. If a check fails, the most recent write-capable assignee gets the failure output and one repair attempt. With no prior write assignment, the last write-capable worker in the roster gets the repair. The harness takes a fresh snapshot and reruns the checks after the attempt.

Declare the source and fixtures the checks need in `[verification].inputs`. The repository config includes its unit suite. `{python}` resolves to the current interpreter for local checks and `python` inside a container.

```toml
[verification]
inputs = ["src", "tests"]
python_paths = ["src"]

[[verification.checks]]
name = "unit"
argv = ["{python}", "-m", "unittest", "discover", "-s", "tests"]
timeout = 120
```

Each check receives its own copy of the same inputs and an environment built from basic runtime variables. Local checks run with host process permissions. Set `docker_image` in `[verification]` to use a cached Linux Docker image with container filesystem isolation and networking disabled. The Docker runner mounts the input copy and uses `--pull=never`. [Docker run reference](https://docs.docker.com/reference/cli/docker/container/run/) · [Docker's none network driver](https://docs.docker.com/engine/network/drivers/none/)

The checkpoint at `.lst-kit/runs/RUN_ID.json` records the goal, check definitions, input fingerprints, exit codes, and short output excerpts for every attempt. `--resume RUN_ID` reruns the configured checks on the current files, reports whether the inputs changed, and records a linked checkpoint. A resume uses only the verification runner. Keep check output free of credentials since excerpts go into the checkpoint and failed checks go to the repair worker.

### Where tokens can be saved

- Use `lst-kit run --lean "Your task"` to send a shorter worker prompt. It asks the model to reuse existing work, read only what it needs, and stop when the task is complete while keeping validation and necessary tests.
- `workflow` uses the lean prompt by default. The king can answer directly when it has enough evidence. Batching independent reads returns several worker results to the king in one model turn.
- Repeated lines in tool output and worker messages are compressed. `--trace` prints the original routed messages and worker results. Use `--full-context` to compare against standard worker prompts and uncompressed relays.
- The workflow logs input, output, and cached tokens per agent. Inspect its run summary or use `lst-kit usage --path WORKSPACE/.lst-kit/usage.jsonl` to see spend. A cheaper model or cache hit can lower spend independently of the total number of tokens.

Ponytail asks the agent to understand affected code first, reuse existing solutions, and make the smallest complete change. Its authors reported 45% fewer **output** tokens and 22% fewer turns over 39 Claude Code tasks, with five repeats per task and test arm. [Ponytail instructions](https://github.com/DietrichGebert/ponytail/blob/main/skills/ponytail/SKILL.md) · [Benchmark methodology](https://github.com/DietrichGebert/ponytail/blob/main/benchmarks/results/2026-10-07-agentic.md)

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

If Ollama listens on a different address, set `OLLAMA_HOST` in the terminal where you run lst-kit. For example, `export OLLAMA_HOST=http://127.0.0.1:11435` changes the server for `lst-kit check`, `lst-kit doctor`, and `lst-kit run`. lst-kit adds `/v1` when needed. If a run reports a refused connection, check that Ollama is running at the address shown by `lst-kit check`.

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

If a provider rejects authentication, `lst-kit run` reports the provider and environment variable, for example `OPENAI_API_KEY was rejected by openai`. Check that the variable holds a valid key with access to that provider.

When an OpenAI model is absent from the bundled model table in `prices.toml`, lst-kit uses the Responses API, including native tool calls. This applies to the `openai` provider and aliases pointed at `api.openai.com`. Other OpenAI-compatible providers continue to use Chat Completions. [OpenAI function calling guide](https://developers.openai.com/api/docs/guides/function-calling)

### Check a live setup

```bash
lst-kit doctor
lst-kit doctor --config path/to/lst-kit.toml
```

`doctor` makes live metadata calls to validate each configured key and look up models, including the main and cheap model overrides. It also checks Ollama's `/api/version` when Ollama is configured. The command sends no prompts and uses no generation tokens. Each item prints `PASS` or `FAIL`, and each failure includes a fix. The exit code is `1` if any check fails. A key pass confirms access to the metadata endpoint. Generation, billing, and tool support can have separate requirements.

The example config declares several optional providers. A full `doctor` run reports failures for missing keys and unavailable servers. Use `lst-kit doctor --provider codex` to check only Codex or `lst-kit doctor --provider ollama` to check only Ollama. `lst-kit check` gives an offline configuration summary.

## Game audio

Use `lst-kit help` to list commands or `lst-kit help audio` for audio options. `lst-kit audio` opens the bundled game-audio playbook offline. Give it a task to run the worker with that playbook loaded for audio design guidance.

```bash
lst-kit audio
lst-kit audio "Design three pickup cues and explain how to test them"
```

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

A worker can wake the orchestrator immediately by putting `[urgent]` on the first line inside `FINAL`. Library callers can pass `urgent=True` to `Attention.add`. Each urgent notice gets its own wake, and the ordinary batch keeps its scheduled time.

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
