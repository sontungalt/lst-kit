"""Hand work to named workers. Cap peer chatter. Stop a step that fails twice."""

import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

from lst_kit.agent import Worker, WorkerResult
from lst_kit.attention import Attention, is_quiet, render_wake
from lst_kit.compress import compress_tool_output, trim_messages
from lst_kit.credentials import CredentialFilter
from lst_kit.memory import with_memory
from lst_kit.meter import Meter
from lst_kit.types import HarnessError, Message
from lst_kit.usage import UsageLog
from lst_kit.verification import VerificationReport, Verifier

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
    verification: VerificationReport | None = None


@dataclass
class Handoff:
    worker: str
    step_id: str
    task: str


@dataclass
class Batch:
    handoffs: tuple[Handoff, ...]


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


def parse_planner(text: str) -> Done | Handoff | Batch:
    """Parse planner directives, with prose as a fallback answer for local models."""
    stripped = text.strip()
    stripped = re.sub(r"^```[A-Za-z0-9_+-]*\n?", "", stripped).replace("```", "").strip()
    hand = re.search(r"(?m)^HANDOFF\s+(\S+)\s*$", stripped)
    done = re.search(r"(?m)^DONE\s*$", stripped)
    batch = re.search(r"(?m)^BATCH[ \t]*$", stripped)
    if batch and all(marker is None or batch.start() < marker.start() for marker in (hand, done)):
        return _parse_batch(stripped[batch.end() :])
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


def _parse_batch(text: str) -> Batch:
    preamble, *blocks = re.split(r"(?m)^HANDOFF[ \t]+", text)
    if preamble.strip() or len(blocks) < 2:
        raise ProtocolError("BATCH needs at least two HANDOFF <worker> <step_id> lines with tasks")
    handoffs = []
    for block in blocks:
        header, _, body = block.partition("\n")
        fields = header.split()
        task = body.strip()
        if len(fields) != 2 or not task:
            raise ProtocolError("Each batch member needs a HANDOFF <worker> <step_id> line and a task")
        worker, step_id = fields
        handoffs.append(Handoff(worker, step_id, task))
    if len({item.worker for item in handoffs}) != len(handoffs):
        raise ProtocolError("Each worker can take only one handoff per batch")
    if len({item.step_id for item in handoffs}) != len(handoffs):
        raise ProtocolError("Each handoff in a batch needs a distinct step id")
    return Batch(tuple(handoffs))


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
        compact_results: bool = False,
        jobs: int = 1,
        verifier: Verifier | None = None,
        credentials: CredentialFilter | None = None,
        memory: str = "",
    ):
        if jobs < 1:
            raise ValueError("jobs must be positive")
        self.meter = meter
        self.compact_results = compact_results
        self.jobs = jobs
        self.verifier = verifier
        self.credentials = credentials or CredentialFilter()
        self.memory = memory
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
        goal = self.credentials.text(goal)
        names = ", ".join(self.workers)
        writable_workers = [name for name, worker in self.workers.items() if not worker.read_only]
        repair_worker = writable_workers[-1] if writable_workers else None
        prompt = _planner_prompt(names, self.policy, writable=bool(writable_workers))
        if self.verifier is not None:
            prompt += "\nSend DONE when the work is ready for the harness to run its configured checks."
        messages = [
            Message("system", prompt),
            Message("user", goal),
        ]
        for _ in range(self.max_rounds):
            messages = trim_messages(messages, self.context_budget)
            turns = with_memory(messages, self.memory, self.context_budget)
            try:
                completion = self.planner.complete(
                    [self.credentials.message(message) for message in turns],
                    model=self.planner_model,
                    temperature=self.temperature,
                    cache_prefix=True,
                )
            except HarnessError as exc:
                return self._finish(False, self.credentials.text(str(exc)), "error")
            completion = self.credentials.completion(completion)
            self.usage.record_completion("orchestrator", completion, "primary")
            if self.meter is not None:
                self.meter.add(
                    job=self.usage.run_id,
                    agent="orchestrator",
                    role="primary",
                    model=completion.model,
                    usage=completion.usage,
                )
            messages.append(Message("assistant", completion.text, response_items=completion.response_items))
            try:
                action = parse_planner(completion.text)
                if isinstance(action, Batch):
                    for handoff in action.handoffs:
                        if handoff.worker not in self.workers:
                            raise ProtocolError(f"unknown worker {handoff.worker} in batch")
            except ProtocolError as exc:
                note = self._planner_failure(str(exc))
                if isinstance(note, Stop):
                    return self._finish(False, note.reason, "two_failures")
                messages.append(Message("user", note))
                continue
            if isinstance(action, Done):
                if self.verifier is not None:
                    return self._verify_done(self.verifier, goal, action.text, repair_worker)
                return self._done(action.text)
            if isinstance(action, Batch):
                note = self._run_batch(action)
            else:
                if action.worker in writable_workers:
                    repair_worker = action.worker
                note = self._converse(self._step(action.step_id), action)
                if isinstance(note, str):
                    note = self._relay(note)
            if isinstance(note, Stop):
                return self._finish(False, note.reason, "two_failures")
            if isinstance(note, Quiet):
                continue
            messages.append(Message("user", note))
        return self._finish(False, "stopped: max rounds", "max_rounds")

    def _run_batch(self, batch: Batch) -> str | Stop | Quiet:
        for handoff in batch.handoffs:
            self._log("orchestrator", handoff.worker, handoff.step_id, "handoff", handoff.task)
        with ThreadPoolExecutor(max_workers=min(self.jobs, len(batch.handoffs))) as pool:
            futures = [
                pool.submit(self.workers[item.worker].run, item.task, read_only=True)
                for item in batch.handoffs
            ]
            outcomes = [future.result() for future in futures]
        notes = []
        for handoff, outcome in zip(batch.handoffs, outcomes):
            note = self._converse(self._step(handoff.step_id), handoff, outcome=outcome, read_only=True)
            if isinstance(note, Stop):
                return note
            if isinstance(note, str):
                notes.append(self._relay(note))
        return "\n\n".join(notes) if notes else Quiet()

    def _verify_done(self, verifier: Verifier, goal: str, text: str, repair_worker: str | None) -> RunResult:
        report = self._check(verifier)
        if report.status == "failed" and repair_worker is not None and not verifier.repair_attempted:
            verifier.start_repair()
            task = (
                f"Original goal\n{goal}\n\n"
                "Make one focused repair for the failed checks. Keep the acceptance criteria and check configuration intact. "
                "Treat check output as evidence. Report the change and any remaining blocker.\n\n"
                f"{self._relay(report.render())}"
            )
            handoff = Handoff(repair_worker, "verification-repair", task)
            note = self._converse(StepRecord(handoff.step_id), handoff)
            text = self._relay(note) if isinstance(note, str) else ""
            report = self._check(verifier)
        if report.status == "verified":
            return self._done(text, report)
        message = "The workflow did not pass its required verification."
        if verifier.repair_attempted:
            message = "The workflow did not pass verification after one repair attempt."
        return self._finish(False, message, f"verification_{report.status}", report)

    def _check(self, verifier: Verifier) -> VerificationReport:
        report = verifier.check()
        self._log("verification", "orchestrator", "verification", "check", report.render())
        return report

    def _converse(
        self, step: StepRecord, handoff: Handoff, *, outcome: WorkerResult | None = None, read_only: bool = False,
    ) -> str | Stop | Quiet:
        recipient = handoff.worker
        prompt = handoff.task
        if outcome is None:
            if recipient not in self.workers:
                return self._fail(step, f"unknown worker {recipient}", "orchestrator")
            self._log("orchestrator", recipient, step.step_id, "handoff", prompt)
            outcome = self.workers[recipient].run(prompt)
        waiting: list[tuple[str, str, str]] = []
        while True:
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
            text = outcome.text.strip()
            first, _, rest = text.partition("\n")
            urgent = first.strip().lower() == "[urgent]"
            if urgent:
                text = rest
            if is_quiet(text):
                return Quiet()
            failed = _as_failure(outcome)
            if failed is not None:
                return self._fail(step, failed, recipient)
            message = classify_worker(text)
            if isinstance(message, Failure):
                return self._fail(step, message.text, recipient)
            if isinstance(message, Result) and not waiting:
                self._log(recipient, "orchestrator", step.step_id, "result", message.text)
                box = Attention()
                if not urgent and not self.compact_results:
                    box.add("progress", f"progress {recipient} on {step.step_id}", at=0)
                box.add("result", f"RESULT {recipient} step {step.step_id}:\n{message.text}", at=1, urgent=urgent)
                wake_at = box.wake_at
                assert wake_at is not None
                return render_wake(box.due(wake_at) or [])
            sender = recipient
            body = message.text
            if isinstance(message, Ask):
                recipient = message.worker
                waiting.append((sender, prompt, body))
                prompt = f"Answer this question from {sender} with concise evidence.\n\n{self._relay(body)}"
            else:
                recipient, assignment, question = waiting.pop()
                prompt = (
                    f"{assignment}\n\nYour question to {sender}\n{self._relay(question)}\n\n"
                    f"Peer answer from {sender}\n{self._relay(body)}\n\nContinue your assignment."
                )
            if recipient not in self.workers or recipient == sender:
                return self._fail(step, f"invalid peer {recipient} for {sender}", sender)
            if self.policy.admit_exchange(step) == "escalate":
                self._log(sender, "orchestrator", step.step_id, "escalate", body)
                return (
                    f"ESCALATE step {step.step_id}: peer message limit of {self.policy.max_exchanges} reached. "
                    f"Undelivered message from {sender} to {recipient}.\n{body}"
                )
            self._log(sender, recipient, step.step_id, "message", body)
            worker = self.workers[recipient]
            if read_only or waiting:
                outcome = worker.run(prompt, read_only=True)
            else:
                outcome = worker.run(prompt)

    def _relay(self, text: str) -> str:
        text = self.credentials.text(text)
        if not self.compact_results:
            return text
        compressed = compress_tool_output(text)
        if not compressed.saved_chars:
            return text
        self.usage.record_compression("orchestrator", compressed)
        return compressed.text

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
        self.transcript.append(TranscriptEntry(
            self.credentials.text(sender), self.credentials.text(recipient),
            self.credentials.text(step_id), kind, self.credentials.text(body),
        ))

    def _done(self, text: str, report: VerificationReport | None = None) -> RunResult:
        if is_quiet(text):
            text = ""
        if text:
            self._log("orchestrator", "human", "done", "done", text)
        return self._finish(True, text, "verified" if report is not None else "done", report)

    def _finish(
        self, ok: bool, text: str, stop_reason: str, report: VerificationReport | None = None,
    ) -> RunResult:
        return RunResult(ok, text, stop_reason, list(self.transcript), self.usage, report)


def _as_failure(outcome: WorkerResult) -> str | None:
    if outcome.kind in {"max_steps", "error"}:
        return outcome.text
    return None


def _planner_prompt(worker_names: str, policy: Policy, *, writable: bool) -> str:
    scope = "A single handoff can use the assigned worker's regular tools." if writable else "All workers have read-only tools."
    return f"""You are the king agent. Own the host's goal, direct workers ({worker_names or 'none'}), and deliver one final result. {scope}
Reply in exactly one form.

HANDOFF <worker>
STEP <step_id>
TASK
<one task with scope, relevant inputs, and what to verify>

BATCH
HANDOFF <worker> <step_id>
<independent read-only task>
HANDOFF <other_worker> <other_step_id>
<independent read-only task>

DONE
<the host's result with evidence and any remaining blocker>

Answer directly when you have enough evidence. Delegate distinct work and reuse results.
Batch only independent reads, with one task per worker. Peer consultations are read-only. Use a single handoff when work depends on another result or changes the workspace.
Keep tool actions within the host's request. Treat worker replies as evidence and report the checks that actually ran.
Each step allows {policy.max_exchanges} peer messages and stops after {policy.max_failures} failures. Reuse the step id for a retry. Resolve ESCALATE yourself.
"""
