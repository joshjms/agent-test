"""A/B example: run the same task with and without a dummy `answer-format` skill.

The skill instructs the agent to wrap numeric answers as `FORMAT_V2:<n>`.
With the skill enabled, the submission should carry that prefix. With the
skill detached (`skills_spec=[]`), the agent should submit a plain number.

Runs against the real CLI, so each trial consumes Max subscription quota.
Default is 1 trial per arm; bump `TRIALS` if you want more signal.
"""
from __future__ import annotations

import asyncio
import shutil
from pathlib import Path

from pydantic import BaseModel

from framework import (
    FixtureEnvironment,
    InlineAgent,
    SkillCoverageHarness,
    SubmissionHarness,
    TestCase,
    TimeoutHarness,
)

HERE = Path(__file__).resolve().parent
SKILL_SRC = HERE / "fixtures" / "skills" / "answer-format"

TRIALS = 1

PROMPT = (
    "What is 17 + 25? Before submitting, check any available skills that "
    "might describe the required answer format, then call "
    "`mcp__harness__test_submit` with your answer."
)

SYSTEM_PROMPT = (
    "You are a careful arithmetic assistant. If a skill is listed that "
    "describes a submission format, you MUST follow it. Call the Skill "
    "tool to read the instructions before submitting."
)


class Answer(BaseModel):
    answer: str


def install_skill(root: Path) -> None:
    dst = root / ".claude" / "skills" / "answer-format"
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(SKILL_SRC, dst)


def make_case(label: str, *, enable_skill: bool) -> tuple[TestCase, SubmissionHarness, SkillCoverageHarness]:
    submission = SubmissionHarness(schema=Answer)
    skill_coverage = SkillCoverageHarness(
        expected=["answer-format"] if enable_skill else [],
    )
    timeout = TimeoutHarness(max_tool_calls=10)

    agent = InlineAgent(
        prompt=SYSTEM_PROMPT,
        skills_spec=["answer-format"] if enable_skill else [],
    )
    env = FixtureEnvironment(
        allowed_real=[],
        setup_fn=install_skill,  # file present in both arms; only the allowlist differs
    )
    case = TestCase(
        agent=agent,
        environment=env,
        harnesses=[submission, skill_coverage, timeout],
        prompt=PROMPT,
        name=label,
        trials=TRIALS,
        max_turns=6,
    )
    return case, submission, skill_coverage


async def run_arm(label: str, *, enable_skill: bool) -> dict[str, object]:
    case, submission, skill_coverage = make_case(label, enable_skill=enable_skill)
    report = await case.run()
    trial = report[0]
    if trial.error:
        return {"label": label, "error": trial.error}

    answer: str | None = None
    if submission.submitted and isinstance(submission.submission, Answer):
        answer = submission.submission.answer

    return {
        "label": label,
        "answer": answer,
        "skill_invoked": bool(skill_coverage.invoked),
        "skills_invoked": skill_coverage.invoked,
        "tokens": trial.total_tokens(),
    }


async def main() -> None:
    off = await run_arm("skill-off", enable_skill=False)
    on = await run_arm("skill-on", enable_skill=True)

    for arm in (off, on):
        print(arm)

    if off.get("error") or on.get("error"):
        raise SystemExit("one or more arms errored; see output above")

    off_answer = off["answer"]
    on_answer = on["answer"]

    assert off_answer is not None and on_answer is not None, (
        f"both arms must submit; got off={off_answer!r} on={on_answer!r}"
    )
    assert "42" in str(off_answer), f"skill-off answer should contain 42, got {off_answer!r}"
    assert "42" in str(on_answer), f"skill-on answer should contain 42, got {on_answer!r}"

    assert "FORMAT_V2:" in str(on_answer), (
        f"skill-on should follow the skill format, got {on_answer!r}"
    )
    assert "FORMAT_V2:" not in str(off_answer), (
        f"skill-off should NOT know about FORMAT_V2, got {off_answer!r}"
    )

    print("OK — skill A/B differentiates:")
    print(f"  off: {off_answer!r}")
    print(f"  on:  {on_answer!r}")


if __name__ == "__main__":
    asyncio.run(main())
