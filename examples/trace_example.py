"""Trace example: watch each step the agent takes in real time.

The agent is given a small directory with two Python files and asked to
count the total number of function definitions (``def`` lines). It uses
Bash and/or Read to explore, then calls ``test_submit`` with its answer.

``LiveTracingHarness`` prints each tool call as it happens — tool name,
key arguments, elapsed time, and success/error — so you can follow the
agent's reasoning step by step without waiting for the run to finish.
"""
from __future__ import annotations

import asyncio

from pydantic import BaseModel

from framework import (
    FixtureEnvironment,
    InlineAgent,
    LiveTracingHarness,
    SubmissionHarness,
    TestCase,
    TimeoutHarness,
)

MATH_UTILS = """\
def add(a, b):
    return a + b


def subtract(a, b):
    return a - b


def multiply(a, b):
    return a * b
"""

STRING_UTILS = """\
def reverse(s):
    return s[::-1]


def upper(s):
    return s.upper()
"""

EXPECTED_COUNT = 5


class Answer(BaseModel):
    count: int


async def main() -> None:
    live = LiveTracingHarness()
    submission = SubmissionHarness(schema=Answer)
    timeout = TimeoutHarness(max_tool_calls=12)

    agent = InlineAgent(
        prompt=(
            "You are a precise code-analysis assistant. "
            "Count every Python function definition (lines that start with 'def ') "
            "across all .py files in the working directory. "
            "Use Bash or Read to inspect the files, then submit your total count."
        ),
        tools=["Bash", "Read"],
    )
    env = FixtureEnvironment(
        files={
            "math_utils.py": MATH_UTILS,
            "string_utils.py": STRING_UTILS,
        },
        allowed_real=["Bash", "Read"],
    )

    case = TestCase(
        agent=agent,
        environment=env,
        harnesses=[live, submission, timeout],
        prompt=(
            "Count the total number of Python function definitions "
            "(``def`` lines) across all .py files in this directory, "
            "then call mcp__harness__test_submit with {\"count\": <number>}."
        ),
        name="count-functions",
        trials=1,
        max_turns=8,
    )

    print("=" * 60)
    print("Agent trace: count Python function definitions")
    print("=" * 60)

    report = await case.run()
    trial = report[0]

    print("\n" + "=" * 60)

    if trial.error:
        print(f"ERROR: {trial.error}")
        raise SystemExit(1)

    if submission.submitted and isinstance(submission.submission, Answer):
        count = submission.submission.count
        correct = count == EXPECTED_COUNT
        mark = "✓" if correct else "✗"
        print(f"Submitted count : {count}  {mark}  (expected {EXPECTED_COUNT})")
    else:
        print("Agent did not submit an answer.")

    print(f"Total tool calls: {live._step}")
    print(f"Tokens used     : {trial.total_tokens()}")
    print("=" * 60)


if __name__ == "__main__":
    asyncio.run(main())
