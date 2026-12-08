"""Hand work to named workers. Cap peer chatter. Stop a step that fails twice."""

import re
from dataclasses import dataclass

from lst_kit.agent import Worker, WorkerResult
from lst_kit.attention import Attention, is_quiet, render_wake
from lst_kit.compress import trim_messages
from lst_kit.meter import Meter
from lst_kit.types import HarnessError, Message
from lst_kit.usage import UsageLog

MAX_EXCHANGES = 2
MAX_FAILURES = 2


class ProtocolError(HarnessError):
    pass


@dataclass
class StepRecord:
    step_id: str
    failures: int = 0
    exchanges: int = 0


@dataclass
class TranscriptEntry:
    sender: str
    recipient: str
    step_id: str
    kind: str
    body: str


@dataclass
class RunResult:
    ok: bool
    text: str
    stop_reason: str
    transcript: list[TranscriptEntry]
    usage: UsageLog


@dataclass
class Handoff:
    worker: str
    step_id: str
    task: str


@dataclass
class Done:
    text: str


@dataclass
class Ask:
    worker: str
    text: str


@dataclass
class Failure:
    text: str


@dataclass
class Result:
    text: str


@dataclass
class Stop:
    reason: str


class Quiet:
    """A `[quiet]` reply. Nothing is posted."""


class Policy:
    def __init__(self, max_exchanges: int = MAX_EXCHANGES, max_failures: int = MAX_FAILURES):
        self.max_exchanges = max_exchanges
        self.max_failures = max_failures

    def admit_exchange(self, step: StepRecord) -> str:
        """A peer message. The opening handoff from the orchestrator does not come through here."""
        if step.exchanges >= self.max_exchanges:
            return "escalate"
        step.exchanges += 1
        return "deliver"

    def note_failure(self, step: StepRecord) -> str:
        step.failures += 1
        if step.failures >= self.max_failures:
            return "stop"
        return "retry"


def classify_worker(text: str) -> Ask | Failure | Result:
    body = text.strip()
    if not body:
        return Result("")
    first, _, rest = body.partition("\n")
    if first.startswith("FAIL"):
        reason = first.split(":", 1)[1].strip() if ":" in first else ""
        return Failure(reason or rest.strip() or first)
    match = re.match(r"ASK\s+(\S+)\s*:\s*(.*)\Z", body, re.S)
    if match:
        return Ask(match.group(1), match.group(2).strip())
    return Result(body)


def parse_planner(text: str) -> Done | Handoff:
    """HANDOFF is strict. A reply with no marker is treated as DONE, so a chatty local model can finish."""
    stripped = text.strip()
    stripped = re.sub(r"^```[A-Za-z0-9_+-]*\n?", "", stripped).replace("```", "").strip()
    hand = re.search(r"(?m)^HANDOFF\s+(\S+)\s*$", stripped)
    done = re.search(r"(?m)^DONE\s*$", stripped)
    if hand and (done is None or hand.start() < done.start()):
        rest = stripped[hand.end() :]
        step = re.search(r"(?m)^STEP\s+(\S+)\s*$", rest)
        task = re.search(r"(?m)^TASK\s*$", rest)
        if step is None or task is None or task.start() < step.start():
            raise ProtocolError("HANDOFF needs a STEP line and a TASK line")
        return Handoff(hand.group(1), step.group(1), rest[task.end() :].strip())
    if done:
        return Done(stripped[done.end() :].strip())
    return Done(stripped)


def format_transcript(entries: list[TranscriptEntry]) -> str:
    blocks = []
    for entry in entries:
        blocks.append(f"{entry.sender} -> {entry.recipient} [{entry.kind}] {entry.step_id}\n{entry.body.rstrip()}")
    return "\n\n".join(blocks)


class Orchestrator:
    def __init__(
        self,
        planner: object,
        workers: dict[str, Worker],
        *,
        planner_model: str,
        usage: UsageLog | None = None,
        policy: Policy | None = None,
        max_rounds: int = 8,
        context_budget: int = 6000,
        temperature: float = 0,
        meter: Meter | None = None,
    ):
        self.meter = meter
        self.planner = planner
        self.workers = workers
        self.planner_model = planner_model
        self.usage = usage or UsageLog(None)
        self.policy = policy or Policy()
        self.max_rounds = max_rounds
        self.context_budget = context_budget
        self.temperature = temperature
        self.transcript: list[TranscriptEntry] = []
        self.steps: dict[str, StepRecord] = {}

    def run(self, goal: str) -> RunResult:
        names = ", ".join(self.workers)
        messages = [
            Message("system", _planner_prompt(names)),
            Message("user", goal),
        ]
        for _ in range(self.max_rounds):
            messages = trim_messages(messages, self.context_budget)
            try:
                completion = self.planner.complete(
                    messages,
                    model=self.planner_model,
                    temperature=self.temperature,
                    cache_prefix=True,
                )
            except HarnessError as exc:
                return self._finish(False, str(exc), "error")
            self.usage.record_completion("orchestrator", completion, "primary")
            if self.meter is not None:
                self.meter.add(
                    job=self.usage.run_id,
                    agent="orchestrator",
                    role="primary",
                    model=completion.model,
                    usage=completion.usage,
                )
            messages.append(Message("assistant", completion.text))
            try:
                action = parse_planner(completion.text)
            except ProtocolError as exc:
                note = self._planner_failure(str(exc))
                if isinstance(note, Stop):
                    return self._finish(False, note.reason, "two_failures")
                messages.append(Message("user", note))
                continue
            if isinstance(action, Done):
                if is_quiet(action.text):
                    return self._finish(True, "", "done")
                self._log("orchestrator", "human", "done", "done", action.text)
                return self._finish(True, action.text, "done")
            note = self._converse(self._step(action.step_id), action)
            if isinstance(note, Stop):
                return self._finish(False, note.reason, "two_failures")
            if isinstance(note, Quiet):
                continue
            messages.append(Message("user", note))
        return self._finish(False, "stopped: max rounds", "max_rounds")

    def _converse(self, step: StepRecord, handoff: Handoff) -> str | Stop:
        sender = "orchestrator"
        recipient = handoff.worker
        body = handoff.task
        purpose = "task"
        for _ in range(8):
            if recipient not in self.workers:
                return self._fail(step, f"unknown worker {recipient}", sender)
            if purpose == "task":
                self._log(sender, recipient, step.step_id, "handoff", body)
            elif self.policy.admit_exchange(step) == "escalate":
                note = (
                    f"ESCALATE step {step.step_id}: 2 back-and-forth messages already. "
                    f"Did not deliver {sender} -> {recipient}.\n{body}"
                )
                self._log(sender, "orchestrator", step.step_id, "escalate", body)
                return note
            else:
                self._log(sender, recipient, step.step_id, "message", body)
            outcome = self.workers[recipient].run(_worker_task(purpose, sender, body))
            if outcome.tool_failures:
                verdict = "retry"
                for _ignored in range(outcome.tool_failures):
                    verdict = self.policy.note_failure(step)
                if verdict == "stop":
                    self._log(recipient, "orchestrator", step.step_id, "failure", outcome.text)
                    return Stop(f"stopped after 2 failures on step {step.step_id}: {outcome.text}")
                if outcome.kind == "failure":
                    return (
                        f"FAILURE step {step.step_id} attempt {step.failures} "
                        f"of {self.policy.max_failures}: {outcome.text}\n"
                        "You may retry this same step id once."
                    )
            if is_quiet(outcome.text):
                return Quiet()
            failed = _as_failure(outcome)
            if failed is not None:
                return self._fail(step, failed, recipient)
            message = classify_worker(outcome.text)
            if isinstance(message, Failure):
                return self._fail(step, message.text, recipient)
            if isinstance(message, Result):
                if purpose in {"task", "finish"}:
                    self._log(recipient, "orchestrator", step.step_id, "result", message.text)
                    box = Attention()
                    box.add("progress", f"progress {recipient} on {step.step_id}", at=0)
                    box.add("result", f"RESULT {recipient} step {step.step_id}:\n{message.text}", at=1)
                    return render_wake(box.due(10) or [])
                body = (
                    f"Reply from {recipient}. Answer the orchestrator now. "
                    f"Do not ask another worker unless you are blocked.\n{message.text}"
                )
                sender, recipient = recipient, sender
                purpose = "finish"
                continue
            sender, recipient = recipient, message.worker
            body = message.text
            purpose = "answer"
        return self._fail(step, "too many messages on this step", sender)

    def _fail(self, step: StepRecord, reason: str, sender: str) -> str | Stop:
        verdict = self.policy.note_failure(step)
        self._log(sender, "orchestrator", step.step_id, "failure", reason)
        if verdict == "stop":
            return Stop(f"stopped after 2 failures on step {step.step_id}: {reason}")
        return (
            f"FAILURE step {step.step_id} attempt {step.failures} of {self.policy.max_failures}: {reason}\n"
            "You may retry this same step id once."
        )

    def _planner_failure(self, reason: str) -> str | Stop:
        return self._fail(self._step("planner"), reason, "orchestrator")

    def _step(self, step_id: str) -> StepRecord:
        return self.steps.setdefault(step_id, StepRecord(step_id))

    def _log(self, sender: str, recipient: str, step_id: str, kind: str, body: str) -> None:
        self.transcript.append(TranscriptEntry(sender, recipient, step_id, kind, body))

    def _finish(self, ok: bool, text: str, stop_reason: str) -> RunResult:
        return RunResult(ok, text, stop_reason, list(self.transcript), self.usage)


def _worker_task(purpose: str, sender: str, body: str) -> str:
    if purpose == "answer":
        return f"Message from {sender}:\n{body}"
    return body


def _as_failure(outcome: WorkerResult) -> str | None:
    if outcome.kind in {"max_steps", "error"}:
        return outcome.text
    return None


def _planner_prompt(worker_names: str) -> str:
    return f"""You are the orchestrator. Workers: {worker_names}.

Reply with exactly one of these shapes.

HANDOFF <worker>
STEP <step_id>
TASK
<what that worker should do>

or

DONE
<the answer for the human>

Rules:
- The opening handoff is not a back-and-forth. After that, workers may exchange 2 messages on a step. The next one comes back to you as ESCALATE. Decide it yourself.
- A step that fails twice stops the run. You may retry the same step id once.
- Do not tell a worker to send, buy, delete, or publish.
"""
