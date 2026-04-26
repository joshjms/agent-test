from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import frontmatter

SkillsSpec = list[str] | Literal["all"] | None


class Agent(ABC):
    """Specification of an agent under test."""

    @abstractmethod
    def system_prompt(self) -> str: ...

    @abstractmethod
    def declared_tools(self) -> list[str]: ...

    @abstractmethod
    def model(self) -> str | None: ...

    def skills(self) -> SkillsSpec:
        """Skill allowlist. `None` = CLI default, `[]` = none, `"all"` = every discovered skill."""
        return None


@dataclass
class InlineAgent(Agent):
    """Agent defined directly in Python."""

    prompt: str
    tools: list[str] = field(default_factory=list)
    model_name: str | None = None
    skills_spec: SkillsSpec = None

    def system_prompt(self) -> str:
        return self.prompt

    def declared_tools(self) -> list[str]:
        return list(self.tools)

    def model(self) -> str | None:
        return self.model_name

    def skills(self) -> SkillsSpec:
        return self.skills_spec


class FileAgent(Agent):
    """Agent loaded from a `.claude/agents/<name>.md` file.

    The markdown body becomes the system prompt; the `tools`, `model`, and
    `skills` frontmatter keys populate the corresponding fields. `skills`
    may be a list, the string `"all"`, or omitted.
    """

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        post = frontmatter.load(self.path)
        self._prompt: str = post.content.strip()
        self._tools: list[str] = _parse_tools(post.metadata.get("tools"))
        self._model: str | None = post.metadata.get("model")
        self._skills: SkillsSpec = _parse_skills(post.metadata.get("skills"))
        self.name: str = self.path.stem

    def system_prompt(self) -> str:
        return self._prompt

    def declared_tools(self) -> list[str]:
        return list(self._tools)

    def model(self) -> str | None:
        return self._model

    def skills(self) -> SkillsSpec:
        return self._skills


def _parse_tools(raw: object) -> list[str]:
    if raw is None:
        return []
    if isinstance(raw, list):
        return [str(t).strip() for t in raw if str(t).strip()]
    if isinstance(raw, str):
        return [t.strip() for t in raw.split(",") if t.strip()]
    raise TypeError(f"Unsupported tools frontmatter type: {type(raw).__name__}")


def _parse_skills(raw: object) -> SkillsSpec:
    if raw is None:
        return None
    if isinstance(raw, str):
        s = raw.strip()
        if s == "all":
            return "all"
        return [t.strip() for t in s.split(",") if t.strip()]
    if isinstance(raw, list):
        return [str(t).strip() for t in raw if str(t).strip()]
    raise TypeError(f"Unsupported skills frontmatter type: {type(raw).__name__}")
