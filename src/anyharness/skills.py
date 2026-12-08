"""Load SKILL.md files. The model sees names and descriptions until it asks for one."""

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Skill:
    name: str
    description: str
    body: str
    path: str


@dataclass(frozen=True)
class SkillIndex:
    skills: tuple[Skill, ...]

    def catalog(self) -> str:
        lines = []
        for skill in self.skills:
            description = " ".join(skill.description.split())
            if len(description) > 240:
                description = description[:237] + "..."
            lines.append(f"- {skill.name}: {description}")
        return "\n".join(lines)

    def get(self, name: str) -> Skill | None:
        for skill in self.skills:
            if skill.name == name:
                return skill
        return None

    def names(self) -> list[str]:
        return [skill.name for skill in self.skills]


def bundled_skills_dir() -> Path:
    return Path(__file__).resolve().parent / "pack"


def load_skills(paths: list[Path] | None = None, *, include_bundled: bool = True) -> SkillIndex:
    """Earlier paths win when two skills share a name."""
    chosen = list(paths or [])
    if include_bundled:
        chosen.append(bundled_skills_dir())
    return SkillIndex(tuple(_discover(chosen)))


def parse_skill_file(path: Path) -> Skill:
    text = path.read_text(encoding="utf-8")
    meta, body = _split_frontmatter(text)
    name = meta.get("name") or path.parent.name
    description = meta.get("description") or "(no description)"
    return Skill(name=name, description=description, body=body, path=str(path))


def _discover(paths: list[Path]) -> list[Skill]:
    found: list[Skill] = []
    seen: set[str] = set()
    for root in paths:
        root = root.expanduser()
        if not root.exists():
            continue
        files = [root] if root.is_file() else sorted(root.glob("*/SKILL.md"))
        for path in files:
            skill = parse_skill_file(path)
            if skill.name in seen:
                continue
            seen.add(skill.name)
            found.append(skill)
    return found


def _split_frontmatter(text: str) -> tuple[dict[str, str], str]:
    lines = text.splitlines()
    if not lines or lines[0].strip() != "---":
        body = text.strip()
        return {}, (body + "\n") if body else ""
    meta: dict[str, str] = {}
    end = None
    for index in range(1, len(lines)):
        if lines[index].strip() == "---":
            end = index
            break
        line = lines[index]
        if not line.strip() or line.lstrip().startswith("#") or ":" not in line:
            continue
        key, value = line.split(":", 1)
        meta[key.strip()] = _unquote(value.strip())
    if end is None:
        body = text.strip()
        return {}, (body + "\n") if body else ""
    body = "\n".join(lines[end + 1 :]).strip()
    return meta, (body + "\n") if body else ""


def _unquote(value: str) -> str:
    if len(value) >= 2 and value[0] == value[-1] and value[0] in {'"', "'"}:
        return value[1:-1]
    return value
