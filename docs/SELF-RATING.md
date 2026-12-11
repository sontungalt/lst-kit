# lst-kit self-rating

Date of the first pass: 2026-12-08. Scores are 1–10. The before column was written from the tree at `bcd9bf9` before any of the fixes below. The after column is filled only after those fixes and a fresh test run.

| # | Area | Before | After | Round 3 | Round 4 | Biggest gap now |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | Any model, including local | 4 | 6 | 7 | 8 | Native tool calls on Ollama need broader live coverage. |
| 2 | Token cutting | 5 | 5 | 7 | 7 | The default cheap model is still the same `llama3.2`. |
| 3 | Agent-to-agent control | 7 | 7 | 8 | 8 | Send, buy, and publish still do nothing after yes. The cap tests are still scripted. |
| 4 | Game-dev usefulness | 6 | 6 | 6 | 6 | Skills still do not scaffold a Rojo project. |
| 5 | First-run experience | 3 | 7 | 7 | 8 | Ollama setup and the model pull are manual. |
| 6 | Code quality | 7 | 7 | 8 | 8 | The provider file is still the largest module. |
| 7 | Tests and proof | 4 | 6 | 7 | 8 | Anthropic, Gemini, and orchestrator caps still rely on fixtures or scripted replies. |

Areas 5, 1, and 7 were the three lowest and are the ones that changed. Areas 2, 3, 4, and 6 were left alone. The after column was scored on 2026-12-08 after the test run below.

## Before

### 1. Any model, including local — 4

OpenAI-compatible `POST /chat/completions` is the Ollama, LM Studio, llama.cpp, vLLM, OpenRouter, Groq, and xAI path. A unit test hits a local HTTP server and checks the bearer header and `cached_tokens`. Timeouts exist (120s HTTP, 20s shell). HTTP errors become `HarnessError` with the status and a short body.

There is no streaming. A failed request is not retried. Tool use is a text protocol (`TOOL` / `ARGS` / `FINAL`), which local models can type, and native `tool_calls` are not sent or read. Ollama was not installed in the environment that built v0.1, so `llama3.2` never answered.

### 2. Token cutting — 5

`examples/fixtures/rojo-build.log` measures **9,604 characters to 1,286** (saved 8,318). At 4 characters per token that is about **2,079 tokens** not sent. The kept text still has the nil-index error and `build failed`. Repeated lines collapse. Long transcripts drop the middle and leave an extractive note. Both are unit-tested.

Anthropic gets `cache_control` only when the system text is at least 4,000 characters. The real system prompt is shorter, so the breakpoint is not attached. OpenAI and Gemini only record `cached_tokens` if the response already has them. The checked-in config sets the cheap model to the same `llama3.2`, so an "easy" task does not move to a smaller model unless the user edits the file.

### 3. Agent-to-agent control — 7

The orchestrator delivers two peer messages on a step and escalates the third. A second failure on the same step id stops the run. A different step id has its own counters. Tests cover that, plus the example script under `--mock`. The gate blocks `send`, `buy`, `delete`, `publish`, `rm`, `git push`, `npm publish`, and `rojo upload` unless the human types `yes`. A test deletes one file after yes, and a test shows `rm` does not run without yes. Send after yes returns "not sent".

No test uses two live models. Send, buy, and publish never perform the external action.

### 4. Game-dev usefulness — 6

The six `SKILL.md` files are not placeholders. Rojo 7 has a real `default.project.json` and the `.server.luau` / `init.luau` rules. Lune uses `process.exec` and `fs.writeFile`. Selene is `std = "roblox"`. VFX gives emitter numbers and `Emit(12)`. Models give triangle budgets and collision choices. Shaders say Roblox does not compile a fragment shader, then show a short non-Roblox tint.

The harness does not create a project from a skill. The body stays out of the prompt until `load_skill`.

### 5. First-run experience — 3

The README quickstart is `pip install -e .`, `lst-kit skills`, and `lst-kit run --mock`. That mock path is short. There is no `lst-kit init`. `lst-kit check` lists providers and whether a key is set. If Ollama is down, the user sees `could not reach http://127.0.0.1:11434/v1: ...` and is not told the next command.

### 6. Code quality — 7

Python, standard library only, no framework. Providers share one `complete()` protocol. Modules are small. The approval list and the compression passes are straight functions.

The terminal tool uses `shell=True`. That is the sharp edge.

### 7. Tests and proof — 4

`python -m unittest discover -s tests -v` reported **30 tests, OK**, in about 0.6s on 2026-12-08. Compression uses the fixture file. The orchestrator, router, skills, and approval gate use `MockProvider` or temp files. Anthropic and Gemini tests build payloads and parse sample JSON. They do not call those APIs. The only network is `127.0.0.1` in the OpenAI adapter test.

## After

Scored on 2026-12-08 after `python -m unittest discover -s tests -v`: **36 tests, OK**, about 2.5s. Ollama is not installed here, so nothing in this column is a live `llama3.2` answer.

### 1. Any model, including local — 6

OpenAI-compatible calls can stream. A local server test sent two SSE chunks, `FINAL\n` then `wire`, and the client kept the usage block from that stream: 4 input, 2 output, 1 cached. A server that answers the first POST with 503 gets one retry; the test counted 2 POSTs and then `FINAL\nretried`. A 400 on `stream: true` falls back to one JSON call. A worker ran against that streaming server and returned `wire`. That is the same `/v1/chat/completions` path Ollama and LM Studio use.

Tool use is still the text protocol. Native `tool_calls` are not requested. The `ollama` binary is not on this machine, so the recorded run is the local HTTP server, not Ollama.

### 2. Token cutting — 5

Unchanged. The fixture measurement is still 9,604 characters to 1,286 (saved 8,318, about 2,079 tokens at 4 characters each). When a stream omits usage, the log marks output tokens as estimated instead of inventing an API count.

### 3. Agent-to-agent control — 7

Unchanged. Caps, the failure stop, and the yes-gate are still covered by `MockProvider` and temp files. Send, buy, and publish still do not perform the external action after yes.

### 4. Game-dev usefulness — 6

Unchanged. The six skills are the same notes. `lst-kit init` creates an empty `skills/` directory. It does not generate a Rojo tree.

### 5. First-run experience — 7

`lst-kit init` in an empty directory on this machine printed:

```
wrote lst-kit.toml
created skills/
nothing is listening at http://127.0.0.1:11434/v1. Start Ollama with `ollama serve`, then `ollama pull llama3.2`. Or run `lst-kit run --mock`.
next:
  lst-kit check
  lst-kit skills
  lst-kit run "Summarize what a Rojo project is" --mock
```

A second init keeps a file you edited. The README quickstart is those four commands. A refused connection to a provider named `ollama` includes `ollama serve`. Init does not download a model.

### 6. Code quality — 7

Unchanged. The new HTTP code is still the standard library: one retry, then give up. `shell=True` is still the terminal tool.

### 7. Tests and proof — 6

36 tests passed. New ones that are not `MockProvider`: a 503 then a 200, an SSE stream with usage, a 400 stream fallback, a worker reading that stream, and a refused connection whose message names `ollama serve`. `lst-kit init` is tested in a temp directory.

Still mock-only or payload-only: the orchestrator and its caps, the approval gate's send/buy/publish no-ops, Anthropic, Gemini, and any real Ollama or LM Studio process.

## Round 3

Scored on 2026-12-08 after `python -m unittest discover -s tests -v`: **46 tests, OK**. Ollama is still not installed, so none of this is a `llama3.2` answer. The ideas (cost split, stable prefix, soft budget, one retry policy, tool errors that stay in the turn, NOW/NEXT wakes) are from langchain-ai/design-agent, Apache-2.0. The code is not copied from there.

### 1. Any model, including local — 7

A local server returned an OpenAI `tool_calls` list. The worker ran `list_dir` and then accepted `FINAL`. Anthropic payloads put `cache_control` on the system text and the last tool. Gemini payloads send `functionDeclarations`. A server that rejects tools with 400 still falls back to the text protocol. Streaming and the new retry layer are on the same OpenAI-compatible path Ollama and LM Studio use.

### 2. Token cutting — 7

One HTTP response reported 100 input, 40 cache-read, 10 cache-write, and 5 output tokens. With a test price of $1 per token, `lst-kit usage` printed **usd 105.000000**, **cache hit ratio 0.40**, and **cache write usd 10.000000**. `llama3.2` in `prices.toml` is 0. Two calls in that run sent the same system text. `Today is 2026-12-08.` was on the user turn, not in the system prompt. A changed system string is reported by `PrefixWatch`.

The checked-in cheap model is still `llama3.2`, same as the main model, so routing still does not move easy tasks unless you edit the config.

### 3. Agent-to-agent control — 8

NOW events at t=0 and t=1, plus a progress note, came out as one wake at t=5. A planner on a local HTTP server that replied `DONE` / `[quiet]` finished with an empty post and an empty transcript. Two `read_file` calls that escaped the workspace came back as `TOOL ERROR` and stopped the step at 2 failures. The model server was called twice, not a third time.

Send, buy, and publish are still recorded and not performed. The two-message cap is still covered by scripted replies.

### 4. Game-dev usefulness — 6

Unchanged.

### 5. First-run experience — 7

Unchanged from the previous round, plus `lst-kit usage` to read the log. Init still does not pull a model.

### 6. Code quality — 8

The terminal tool runs `subprocess` with an argument list and `shell=False`. Output is capped at 32,000 characters. The new modules are small and use only the standard library. `provider.py` is still the longest file.

### 7. Tests and proof — 7

46 tests passed. Provider behavior in this round was checked against a local HTTP server: priced usage, native tool calls, the budget note on the second request, five retries whose waits were 0.5+1+2+4+8 = 15.5 seconds (6 POSTs, then the error), and a stream that died after `hi` (1 POST, `retry` is false). `[quiet]` used that same kind of server as the planner.

Not on the network: Anthropic, Gemini, and the orchestrator cap tests. Not run: the `ollama` binary.

## Round 4

Scored on 2026-12-10. An editable install in a fresh Python 3.12.13 environment on macOS arm64 succeeded. The installed package declared zero runtime dependencies (`importlib.metadata.requires("lst-kit")` returned `None`).

### 1. Any model, including local — 8

The opt-in smoke test checks Ollama's `/api/version` endpoint and runs the installed CLI in a temporary workspace. It requires a one-word `PONG` reply and one usage record for the selected model with positive input and output token counts reported by Ollama. The CLI's `--text-tools` flag uses the worker's text protocol for models such as `llama3.2`. [Live smoke test](../tests/test_ollama_live.py)

### 5. First-run experience — 8

Running the README commands in a fresh workspace produced `PONG`. The CLI recorded 425 input tokens and 3 output tokens, and `lst-kit usage` showed one call at $0. The README also shows how to choose a smaller model and change the server URL. [Ollama setup](../README.md#ollama)

### 7. Tests and proof — 8

`python -m unittest discover -s tests -v` discovered 48 tests. All 47 default tests passed, and the opt-in Ollama test skipped. A loopback fixture checked both CLI modes by inspecting the HTTP requests. The default request included native tool definitions and the `--text-tools` request omitted them. The mock orchestrator example finished with `stop: done`.

With `LST_KIT_LIVE_OLLAMA=1`, the standalone smoke test passed against Ollama 0.40.21 on localhost in 2.8 seconds. The default `llama3.2` model returned `PONG` and supplied both token counts. Live coverage in this round was limited to a single worker using the text protocol. [Reproduce the smoke test](../README.md#tests)

## Round 5 before

Scored on 2026-12-11 at `f084e81` before editing the implementation. Scores are out of 10.

| Area | Before | Evidence |
| --- | ---: | --- |
| Any model, including local | 8 | Round 4 verified Ollama live. OpenAI uses Chat Completions even for models that require Responses for tool calls. |
| Token cutting | 7 | The budget, cache meter, and extractive trimming are in place. The default cheap route still selects the main model. |
| Agent-to-agent control | 8 | The exchange and failure caps are tested. The inbox batches NOW messages and has no urgent flag. |
| Game-dev usefulness | 6 | Six skills cover Roblox and game-dev workflows. Project scaffolding is still manual. |
| First-run experience | 8 | `init` probes the local endpoint and `check` reports whether a key is set. Rejected keys surface raw HTTP bodies and there is no live setup check for keys or models. |
| Code quality | 8 | The harness is standard-library-only. The provider module handles several wire formats and uses string matching for HTTP fallbacks. |
| Tests and proof | 7 | The clean Windows Python 3.12 test run discovered 48 tests: 45 passed, two failed, and the opt-in Ollama smoke test skipped. The failures assumed a refused localhost connection instead of a timeout and a `python3` executable. |

## Round 5 after

Scored on 2026-12-11 after the full Windows Python 3.12 suite discovered 60 tests. All 59 default tests passed, and the opt-in Ollama smoke test skipped because there was no local Ollama service. The mock orchestrator example finished with `stop: done`.

| Area | Before | After | Evidence |
| --- | ---: | ---: | --- |
| Any model, including local | 8 | 9 | An unregistered OpenAI model completed a two-tool Responses round trip against a loopback server. The fixture verified streamed output, cached tokens, reasoning replay, and both tool result IDs. The bundled model continued to use Chat Completions. [Provider tests](../tests/test_provider.py) |
| Token cutting | 7 | 7 | Context trimming keeps native calls and their results together. The mock example still reduced the sample log from 9,604 to 1,286 characters. |
| Agent-to-agent control | 8 | 9 | Two urgent notices each woke the agent at arrival while the ordinary batch kept its original deadline. A worker's urgent result reached the planner in its own wake. [Inbox tests](../tests/test_round3.py) · [Orchestrator tests](../tests/test_orchestrator.py) |
| Game-dev usefulness | 6 | 6 | The six skills cover the same workflows. Scaffolding remains manual. |
| First-run experience | 8 | 9 | Auth failures name the provider and key variable. `doctor` reports keys, models, and Ollama reachability individually with fixes. The live OpenAI endpoint rejected this environment's key and the model check reported that it could not verify access. [Doctor guide](../README.md#check-a-live-setup) |
| Code quality | 8 | 8 | HTTP fallback decisions use status codes. Responses and diagnostics have separate modules and use the standard library. The provider adapter is still the largest module. |
| Tests and proof | 7 | 8 | The two Windows-sensitive fixtures are portable. The suite includes loopback HTTP coverage for Responses and `doctor`, plus fixture coverage for Anthropic, Gemini, and OpenRouter metadata. Responses generation was verified on loopback. [Doctor tests](../tests/test_doctor.py) |
| **Total** | **52/70** | **56/70** | |
