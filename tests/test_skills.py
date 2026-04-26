"""Tests for skill plumbing: Agent.skills() and TestCase passing it through."""
from __future__ import annotations

import asyncio
import tempfile
from pathlib import Path
from typing import Any

import framework.testcase as testcase_mod
from framework import (
    FileAgent,
    InlineAgent,
    NullEnvironment,
    TestCase,
)


def test_inline_agent_skills() -> None:
    assert InlineAgent(prompt="x").skills() is None
    assert InlineAgent(prompt="x", skills_spec=[]).skills() == []
    assert InlineAgent(prompt="x", skills_spec=["a", "b"]).skills() == ["a", "b"]
    assert InlineAgent(prompt="x", skills_spec="all").skills() == "all"


def test_file_agent_skills_frontmatter() -> None:
    cases = [
        # (frontmatter body, expected skills())
        ("", None),
        ("skills: all\n", "all"),
        ("skills:\n  - foo\n  - bar\n", ["foo", "bar"]),
        ("skills: foo, bar\n", ["foo", "bar"]),
        ("skills: []\n", []),
    ]
    with tempfile.TemporaryDirectory() as d:
        for i, (fm, expected) in enumerate(cases):
            p = Path(d) / f"agent_{i}.md"
            p.write_text(f"---\n{fm}---\nsystem prompt body\n")
            agent = FileAgent(p)
            assert agent.skills() == expected, (
                f"case {i}: frontmatter={fm!r} got {agent.skills()!r} "
                f"expected {expected!r}"
            )


def test_file_agent_skills_invalid_type() -> None:
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "bad.md"
        p.write_text("---\nskills: 42\n---\nbody\n")
        try:
            FileAgent(p)
        except TypeError as exc:
            assert "skills" in str(exc)
            return
        raise AssertionError("expected TypeError for non-list/str skills frontmatter")


async def _capture_options(agent: InlineAgent) -> dict[str, Any]:
    """Run a TestCase with `query` stubbed and return the ClaudeAgentOptions kwargs."""
    captured: dict[str, Any] = {}

    async def _empty_stream() -> Any:
        for _ in ():
            yield

    def fake_query(*, prompt: str, options: Any) -> Any:
        del prompt
        captured["options"] = options
        return _empty_stream()

    original_query = testcase_mod.query
    testcase_mod.query = fake_query  # type: ignore[assignment]
    try:
        case = TestCase(
            agent=agent,
            environment=NullEnvironment(),
            harnesses=[],
            prompt="hi",
            trials=1,
        )
        report = await case.run()
        assert report[0].error is None, f"unexpected error: {report[0].error}"
    finally:
        testcase_mod.query = original_query  # type: ignore[assignment]
    return captured["options"]


async def test_testcase_passes_skills_through() -> None:
    # list form
    opts = await _capture_options(InlineAgent(prompt="p", skills_spec=["foo"]))
    assert opts.skills == ["foo"], f"expected ['foo'], got {opts.skills!r}"

    # empty list (detach all)
    opts = await _capture_options(InlineAgent(prompt="p", skills_spec=[]))
    assert opts.skills == [], f"expected [], got {opts.skills!r}"

    # "all"
    opts = await _capture_options(InlineAgent(prompt="p", skills_spec="all"))
    assert opts.skills == "all", f"expected 'all', got {opts.skills!r}"

    # None → omitted (ClaudeAgentOptions default is None)
    opts = await _capture_options(InlineAgent(prompt="p"))
    assert opts.skills is None, f"expected None, got {opts.skills!r}"


async def run_all() -> None:
    test_inline_agent_skills()
    test_file_agent_skills_frontmatter()
    test_file_agent_skills_invalid_type()
    await test_testcase_passes_skills_through()
    print("OK — all skill tests passed")


if __name__ == "__main__":
    asyncio.run(run_all())
