"""Price a call from input, output, cache write, and cache read.

The split follows langchain-ai/design-agent (Apache-2.0): a cache write is not
a cache read, so the hit ratio and the write spend are both shown. Prices are
USD per million tokens. A model missing from the table, including local ones,
costs 0. Figures are estimates, not a bill.
"""

import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from threading import Lock


@dataclass(frozen=True)
class Price:
    input: float = 0.0
    output: float = 0.0
    cache_write: float = 0.0
    cache_read: float = 0.0


@dataclass(frozen=True)
class Cost:
    usd: float
    input_usd: float
    write_usd: float
    read_usd: float
    output_usd: float
    input_tokens: int
    output_tokens: int
    cache_read: int
    cache_write: int

    @property
    def hit_ratio(self) -> float:
        if not self.input_tokens:
            return 0.0
        return self.cache_read / self.input_tokens


def bundled_prices_path() -> Path:
    return Path(__file__).resolve().parent / "prices.toml"


def load_prices(path: Path | None = None) -> dict[str, Price]:
    file = path or _find_prices()
    if file is None or not file.is_file():
        return {}
    with file.open("rb") as handle:
        data = tomllib.load(handle)
    models = data.get("models") or {}
    prices: dict[str, Price] = {}
    for name, row in models.items():
        if not isinstance(row, dict):
            continue
        prices[str(name)] = Price(
            input=float(row.get("input") or 0),
            output=float(row.get("output") or 0),
            cache_write=float(row.get("cache_write") or 0),
            cache_read=float(row.get("cache_read") or 0),
        )
    return prices


def cost_of(model: str, usage, prices: dict[str, Price]) -> Cost:
    """`usage` needs input_tokens, output_tokens, cached_tokens, cache_write_tokens."""
    price = prices.get(model, Price())
    read = int(getattr(usage, "cached_tokens", 0) or 0)
    write = int(getattr(usage, "cache_write_tokens", 0) or 0)
    output = int(getattr(usage, "output_tokens", 0) or 0)
    total_in = int(getattr(usage, "input_tokens", 0) or 0)
    uncached = max(0, total_in - read - write)
    per = 1_000_000
    input_usd = uncached * price.input / per
    write_usd = write * price.cache_write / per
    read_usd = read * price.cache_read / per
    output_usd = output * price.output / per
    return Cost(
        usd=input_usd + write_usd + read_usd + output_usd,
        input_usd=input_usd,
        write_usd=write_usd,
        read_usd=read_usd,
        output_usd=output_usd,
        input_tokens=total_in,
        output_tokens=output,
        cache_read=read,
        cache_write=write,
    )


@dataclass
class _Bucket:
    usd: float = 0.0
    calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read: int = 0
    cache_write: int = 0
    write_usd: float = 0.0

    def add(self, cost: Cost) -> None:
        self.usd += cost.usd
        self.calls += 1
        self.input_tokens += cost.input_tokens
        self.output_tokens += cost.output_tokens
        self.cache_read += cost.cache_read
        self.cache_write += cost.cache_write
        self.write_usd += cost.write_usd

    @property
    def hit_ratio(self) -> float:
        if not self.input_tokens:
            return 0.0
        return self.cache_read / self.input_tokens


@dataclass
class Meter:
    prices: dict[str, Price]
    jobs: dict[str, dict] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self._lock = Lock()

    def add(self, *, job: str, agent: str, role: str, model: str, usage) -> Cost:
        cost = cost_of(model, usage, self.prices)
        with self._lock:
            record = self.jobs.setdefault(job, {"all": _Bucket(), "agent": {}, "role": {}})
            record["all"].add(cost)
            record["agent"].setdefault(agent, _Bucket()).add(cost)
            record["role"].setdefault(role, _Bucket()).add(cost)
        return cost

    def spent(self, job: str) -> float:
        with self._lock:
            record = self.jobs.get(job)
            return record["all"].usd if record else 0.0

    def render(self, job: str | None = None) -> str:
        names = [job] if job else list(self.jobs)
        if not names:
            return "no usage"
        lines = []
        for name in names:
            record = self.jobs.get(name)
            if record is None:
                continue
            total: _Bucket = record["all"]
            lines.append(f"job {name}")
            lines.append(f"  usd {total.usd:.6f}  calls {total.calls}")
            lines.append(f"  cache hit ratio {total.hit_ratio:.2f}")
            lines.append(f"  cache write usd {total.write_usd:.6f}  ({total.cache_write} tokens)")
            for agent, bucket in record["agent"].items():
                lines.append(f"  agent {agent}: usd {bucket.usd:.6f}")
            for role, bucket in record["role"].items():
                lines.append(f"  role {role}: usd {bucket.usd:.6f}")
        return "\n".join(lines)


def meter_from_events(events: list[dict], prices: dict[str, Price]) -> Meter:
    meter = Meter(prices)
    for event in events:
        if event.get("kind") != "completion":
            continue
        usage = _EventUsage(event)
        meter.add(
            job=str(event.get("run_id") or "job"),
            agent=str(event.get("agent") or "agent"),
            role=str(event.get("route") or "primary"),
            model=str(event.get("model") or ""),
            usage=usage,
        )
    return meter


class _EventUsage:
    def __init__(self, event: dict):
        self.input_tokens = int(event.get("input_tokens") or 0)
        self.output_tokens = int(event.get("output_tokens") or 0)
        self.cached_tokens = int(event.get("cached_tokens") or 0)
        self.cache_write_tokens = int(event.get("cache_write_tokens") or 0)


def _find_prices() -> Path | None:
    cwd = Path.cwd() / "prices.toml"
    if cwd.is_file():
        return cwd
    bundled = bundled_prices_path()
    if bundled.is_file():
        return bundled
    return None
