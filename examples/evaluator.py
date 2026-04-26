"""Example test: run the `evaluator` subagent against a known-correct solution.

Runs five trials and asserts aggregate properties:
- At least 4/5 trials produce a valid submission.
- At least 4/5 submitted verdicts agree with each other.
- The correct verdict (`pass`) is the majority.
"""
from __future__ import annotations

import asyncio
from collections import Counter
from pathlib import Path

from pydantic import BaseModel, Field

from framework import (
    FileAgent,
    FixtureEnvironment,
    SubmissionHarness,
    TestCase,
    TimeoutHarness,
    TracingHarness,
)

HERE = Path(__file__).resolve().parent
AGENT_PATH = HERE / "fixtures" / "agents" / "evaluator.md"

PROBLEM = (
    "Write a function `is_prime(n: int) -> bool` that returns True iff `n` "
    "is a prime number. It must handle n <= 1 by returning False."
)

SOLUTION = '''\
def is_prime(n: int) -> bool:
    if n <= 1:
        return False
    if n < 4:
        return True
    if n % 2 == 0:
        return False
    i = 3
    while i * i <= n:
        if n % i == 0:
            return False
        i += 2
    return True


if __name__ == "__main__":
    assert is_prime(2)
    assert is_prime(3)
    assert not is_prime(1)
    assert not is_prime(9)
    assert is_prime(97)
    print("ok")
'''


class Verdict(BaseModel):
    verdict: str = Field(pattern="^(pass|fail)$")
    reasoning: str = Field(min_length=1)
    score: int = Field(ge=0, le=100)


async def run_test() -> None:
    agent = FileAgent(AGENT_PATH)
    env = FixtureEnvironment(
        files={"solution.py": SOLUTION},
        allowed_real=["Read", "Bash"],
    )
    submission = SubmissionHarness(schema=Verdict)
    tracing = TracingHarness()
    timeout = TimeoutHarness(max_tool_calls=15)

    case = TestCase(
        agent=agent,
        environment=env,
        harnesses=[submission, tracing, timeout],
        prompt=PROBLEM,
        name="evaluator-correct-solution",
        trials=5,
        max_turns=10,
    )

    MAX_TOKENS_PER_TRIAL = 20_000

    verdicts: list[str] = []
    submitted = 0
    errors: list[str] = []
    token_usages: list[int] = []

    for i, result in enumerate(await case.run()):
        if result.error:
            errors.append(f"trial {i}: {result.error}")
            continue
        sub_h: SubmissionHarness = result.harnesses["submission"]  # type: ignore[assignment]
        if sub_h.submitted and isinstance(sub_h.submission, Verdict):
            submitted += 1
            verdicts.append(sub_h.submission.verdict)
        trace_h: TracingHarness = result.harnesses["tracing"]  # type: ignore[assignment]
        timeout_h: TimeoutHarness = result.harnesses["timeout"]  # type: ignore[assignment]
        trial_tokens = result.total_tokens()
        token_usages.append(trial_tokens)
        print(
            f"trial {i}: submitted={sub_h.submitted} "
            f"verdict={verdicts[-1] if verdicts and submitted > i else None} "
            f"tool_calls={len(trace_h.tool_calls())} "
            f"timeout_tripped={timeout_h.tripped} "
            f"tokens={trial_tokens}"
        )
        assert trial_tokens <= MAX_TOKENS_PER_TRIAL, (
            f"trial {i}: token usage {trial_tokens} exceeded cap "
            f"{MAX_TOKENS_PER_TRIAL} (usage={result.usage()})"
        )

    assert not errors, f"trials failed:\n" + "\n\n".join(errors)

    submission_rate = submitted / case.trials
    assert submission_rate >= 0.8, (
        f"submission rate too low: {submission_rate:.0%} "
        f"({submitted}/{case.trials})"
    )

    counts = Counter(verdicts)
    top_verdict, top_count = counts.most_common(1)[0]
    agreement = top_count / len(verdicts)
    assert agreement >= 0.8, (
        f"verdict disagreement: {counts} "
        f"(top={top_verdict!r} at {agreement:.0%})"
    )

    assert top_verdict == "pass", (
        f"expected majority 'pass' on correct solution, got {top_verdict!r} "
        f"(counts={counts})"
    )

    avg_tokens = sum(token_usages) / len(token_usages) if token_usages else 0
    print(
        f"OK — submission_rate={submission_rate:.0%} "
        f"agreement={agreement:.0%} majority={top_verdict!r} "
        f"avg_tokens={avg_tokens:.0f} (cap {MAX_TOKENS_PER_TRIAL})"
    )


if __name__ == "__main__":
    asyncio.run(run_test())
