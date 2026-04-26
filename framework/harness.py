from __future__ import annotations

import inspect
import time
from abc import ABC, abstractmethod
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any

from claude_agent_sdk import AssistantMessage, SdkMcpTool

HookCallback = Callable[[dict[str, Any], str | None, Any], Awaitable[dict[str, Any]]]
MessageHook = Callable[[Any], Awaitable[None]]


@dataclass
class HarnessContribution:
    """What a harness adds to a test run.

    All fields are additive: multiple harnesses' contributions are merged
    by TestCase before the run starts.
    """

    mcp_tools: list[SdkMcpTool] = field(default_factory=list)
    allowed_tools: list[str] = field(default_factory=list)
    pre_tool_hooks: list[HookCallback] = field(default_factory=list)
    post_tool_hooks: list[HookCallback] = field(default_factory=list)
    message_hooks: list[MessageHook] = field(default_factory=list)
    prompt_suffix: str = ""


class Harness(ABC):
    """A composable capability attached to a test run."""

    @abstractmethod
    def name(self) -> str: ...

    @abstractmethod
    def reset(self) -> None:
        """Clear any captured state. Called before each trial."""
        ...

    @abstractmethod
    def contribute(self) -> HarnessContribution: ...


class SubmissionHarness(Harness):
    """Registers `mcp__harness__test_submit` so the agent can report its answer.

    If a Pydantic `schema` is provided, the submission is validated against
    it. Invalid submissions return an error to the agent (and are NOT stored
    as `submission`) so the agent can correct itself and retry. Rejected
    submissions are appended to `rejected` for debugging.
    """

    def __init__(self, schema: type | None = None) -> None:
        from pydantic import BaseModel

        self.schema: type[BaseModel] | None = schema
        self.submission: Any = None
        self.submitted: bool = False
        self.rejected: list[dict[str, Any]] = []

    def name(self) -> str:
        return "submission"

    def reset(self) -> None:
        self.submission = None
        self.submitted = False
        self.rejected = []

    def contribute(self) -> HarnessContribution:
        from pydantic import ValidationError

        if self.schema is not None:
            input_schema: dict[str, Any] | type = self.schema.model_json_schema()
        else:
            input_schema = {"type": "object", "additionalProperties": True}

        description = (
            "Submit your final answer. Call this exactly once when you are done. "
            "Your submission must match the declared schema; on validation failure "
            "you will receive an error and may call the tool again with corrections."
        )

        async def handler(args: dict[str, Any]) -> dict[str, Any]:
            if self.schema is not None:
                try:
                    validated = self.schema.model_validate(args)
                except ValidationError as exc:
                    self.rejected.append(args)
                    return {
                        "content": [
                            {
                                "type": "text",
                                "text": (
                                    "Submission rejected — schema validation failed:\n"
                                    f"{exc}\n"
                                    "Fix the errors and call test_submit again."
                                ),
                            }
                        ],
                        "is_error": True,
                    }
                self.submission = validated
            else:
                self.submission = args
            self.submitted = True
            return {
                "content": [
                    {"type": "text", "text": "Submission accepted."}
                ]
            }

        mcp_tool = SdkMcpTool(
            name="test_submit",
            description=description,
            input_schema=input_schema,
            handler=handler,
        )
        return HarnessContribution(
            mcp_tools=[mcp_tool],
            allowed_tools=["mcp__harness__test_submit"],
            prompt_suffix=(
                "\n\nWhen you are done, call `mcp__harness__test_submit` exactly "
                "once with your final answer."
            ),
        )


@dataclass
class TraceEvent:
    phase: str  # "pre" | "post"
    tool: str
    args: dict[str, Any]
    id: str
    timestamp: float
    is_error: bool | None = None


class TracingHarness(Harness):
    """Records every tool call via PreToolUse / PostToolUse hooks."""

    def __init__(self) -> None:
        self.events: list[TraceEvent] = []

    def name(self) -> str:
        return "tracing"

    def reset(self) -> None:
        self.events = []

    def contribute(self) -> HarnessContribution:
        async def pre_hook(
            input_data: dict[str, Any], tool_use_id: str | None, _context: Any
        ) -> dict[str, Any]:
            self.events.append(
                TraceEvent(
                    phase="pre",
                    tool=input_data.get("tool_name", ""),
                    args=dict(input_data.get("tool_input", {}) or {}),
                    id=input_data.get("tool_use_id", "") or (tool_use_id or ""),
                    timestamp=time.time(),
                )
            )
            return {}

        async def post_hook(
            input_data: dict[str, Any], tool_use_id: str | None, _context: Any
        ) -> dict[str, Any]:
            response = input_data.get("tool_response")
            is_error: bool | None = None
            if isinstance(response, dict):
                is_error = bool(response.get("is_error")) if "is_error" in response else None
            self.events.append(
                TraceEvent(
                    phase="post",
                    tool=input_data.get("tool_name", ""),
                    args=dict(input_data.get("tool_input", {}) or {}),
                    id=input_data.get("tool_use_id", "") or (tool_use_id or ""),
                    timestamp=time.time(),
                    is_error=is_error,
                )
            )
            return {}

        return HarnessContribution(
            pre_tool_hooks=[pre_hook],
            post_tool_hooks=[post_hook],
        )

    def tool_calls(self) -> list[TraceEvent]:
        """Just the PreToolUse events, in order."""
        return [e for e in self.events if e.phase == "pre"]


class TimeoutHarness(Harness):
    """Blocks further tool calls after `max_tool_calls` have been made.

    The block is delivered as a PreToolUse hook decision, which the model
    sees as a rejected tool call. It is NOT raised as a Python exception.
    """

    def __init__(self, max_tool_calls: int) -> None:
        if max_tool_calls <= 0:
            raise ValueError("max_tool_calls must be positive")
        self.max_tool_calls = max_tool_calls
        self.count: int = 0
        self.tripped: bool = False

    def name(self) -> str:
        return "timeout"

    def reset(self) -> None:
        self.count = 0
        self.tripped = False

    def contribute(self) -> HarnessContribution:
        async def pre_hook(
            input_data: dict[str, Any], _tool_use_id: str | None, _context: Any
        ) -> dict[str, Any]:
            self.count += 1
            if self.count > self.max_tool_calls:
                self.tripped = True
                return {
                    "decision": "block",
                    "reason": (
                        f"TimeoutHarness: exceeded max_tool_calls="
                        f"{self.max_tool_calls}. Stop calling tools and finish."
                    ),
                }
            return {}

        return HarnessContribution(pre_tool_hooks=[pre_hook])


# ---------------------------------------------------------------------------
# LiveTracingHarness
# ---------------------------------------------------------------------------


def _fmt_args(args: dict[str, Any]) -> str:
    """Return the two most salient args as a short, truncated string."""
    if not args:
        return ""
    parts: list[str] = []
    for k, v in list(args.items())[:2]:
        v_str = str(v).replace("\n", "\\n")
        if len(v_str) > 70:
            v_str = v_str[:67] + "..."
        parts.append(f"{k}={v_str!r}")
    return "  " + ", ".join(parts)


class LiveTracingHarness(Harness):
    """Prints each tool call and its outcome in real time as the agent runs.

    Output goes to ``print_fn`` (default: ``print``), so you can redirect
    it to a logger or buffer by passing a custom callable.

    Example output::

        Step  1  Bash
                   command='grep -r "^def " . --include="*.py" | wc -l'
                   → … ✓  (0.234s)

        Step  2  mcp__harness__test_submit
                   count='5'
                   → … ✓  (0.041s)
    """

    def __init__(self, print_fn: Callable[..., None] = print) -> None:
        self._print = print_fn
        self._step = 0
        self._pending: dict[str, tuple[int, float]] = {}  # tid -> (step, t0)

    def name(self) -> str:
        return "live_tracing"

    def reset(self) -> None:
        self._step = 0
        self._pending = {}

    def contribute(self) -> HarnessContribution:
        async def pre_hook(
            input_data: dict[str, Any], _tool_use_id: str | None, _context: Any
        ) -> dict[str, Any]:
            self._step += 1
            step = self._step
            tool = input_data.get("tool_name", "?")
            args = dict(input_data.get("tool_input", {}) or {})
            tid = input_data.get("tool_use_id", "") or (_tool_use_id or "")
            self._pending[tid] = (step, time.time())

            args_str = _fmt_args(args)
            self._print(f"\nStep {step:2d}  {tool}")
            if args_str:
                self._print(f"        {args_str}")
            self._print("        → …", end="", flush=True)
            return {}

        async def post_hook(
            input_data: dict[str, Any], _tool_use_id: str | None, _context: Any
        ) -> dict[str, Any]:
            tid = input_data.get("tool_use_id", "") or (_tool_use_id or "")
            pending = self._pending.pop(tid, None)
            if pending is None:
                return {}
            _, t0 = pending
            elapsed = time.time() - t0
            response = input_data.get("tool_response")
            is_error = isinstance(response, dict) and bool(response.get("is_error"))
            status = "✗ error" if is_error else "✓"
            self._print(f" {status}  ({elapsed:.3f}s)", flush=True)
            return {}

        return HarnessContribution(
            pre_tool_hooks=[pre_hook],
            post_tool_hooks=[post_hook],
        )


# ---------------------------------------------------------------------------
# AssertionHarness
# ---------------------------------------------------------------------------


@dataclass
class AssertionHarness(Harness):
    """Declarative assertions evaluated after a trial.

    Parameters are checked by calling ``assert_ok()`` (raises
    ``AssertionError`` on failure) or by reading ``failures`` directly.

    Example::

        a = AssertionHarness(
            submitted=True,
            tool_called="Bash",
            tool_not_called="Write",
            max_tool_calls=5,
            submission_matches=lambda args: args.get("count") == 5,
        )
        # ... run the TestCase ...
        a.assert_ok()

    ``tool_called`` / ``tool_not_called`` accept either a single tool name
    or a list. A bare name like ``"Bash"`` matches both ``"Bash"`` and any
    ``"mcp__server__Bash"`` form.
    """

    submitted: bool | None = None
    tool_called: str | list[str] | None = None
    tool_not_called: str | list[str] | None = None
    max_tool_calls: int | None = None
    submission_matches: Callable[[dict[str, Any]], bool] | None = None

    failures: list[str] = field(default_factory=list, init=False, repr=False)
    _tool_names: list[str] = field(default_factory=list, init=False, repr=False)
    _submit_called: bool = field(default=False, init=False, repr=False)
    _submit_args: dict[str, Any] | None = field(default=None, init=False, repr=False)

    def name(self) -> str:
        return "assertion"

    def reset(self) -> None:
        self.failures = []
        self._tool_names = []
        self._submit_called = False
        self._submit_args = None

    def contribute(self) -> HarnessContribution:
        async def pre_hook(
            input_data: dict[str, Any], _tool_use_id: str | None, _context: Any
        ) -> dict[str, Any]:
            tool = input_data.get("tool_name", "")
            self._tool_names.append(tool)
            if tool == "mcp__harness__test_submit":
                self._submit_called = True
                self._submit_args = dict(input_data.get("tool_input", {}) or {})
            return {}

        return HarnessContribution(pre_tool_hooks=[pre_hook])

    def assert_ok(self) -> None:
        """Evaluate all assertions and raise ``AssertionError`` if any fail."""
        self._evaluate()
        if self.failures:
            lines = "\n".join(f"  - {f}" for f in self.failures)
            raise AssertionError(f"AssertionHarness failures:\n{lines}")

    def _evaluate(self) -> None:
        self.failures = []

        if self.submitted is not None:
            if self.submitted and not self._submit_called:
                self.failures.append("expected test_submit to be called, but it wasn't")
            elif not self.submitted and self._submit_called:
                self.failures.append("expected test_submit NOT to be called, but it was")

        if self.tool_called is not None:
            required = (
                [self.tool_called]
                if isinstance(self.tool_called, str)
                else self.tool_called
            )
            for t in required:
                if not any(_tool_matches(name, t) for name in self._tool_names):
                    self.failures.append(
                        f"expected tool {t!r} to be called, but it wasn't "
                        f"(calls: {self._tool_names})"
                    )

        if self.tool_not_called is not None:
            forbidden = (
                [self.tool_not_called]
                if isinstance(self.tool_not_called, str)
                else self.tool_not_called
            )
            for t in forbidden:
                if any(_tool_matches(name, t) for name in self._tool_names):
                    self.failures.append(
                        f"expected tool {t!r} NOT to be called, but it was"
                    )

        if self.max_tool_calls is not None:
            n = len(self._tool_names)
            if n > self.max_tool_calls:
                self.failures.append(
                    f"expected at most {self.max_tool_calls} tool calls, got {n}"
                )

        if self.submission_matches is not None:
            if self._submit_args is None:
                self.failures.append(
                    "submission_matches provided but no submission was captured"
                )
            else:
                try:
                    if not self.submission_matches(self._submit_args):
                        self.failures.append(
                            f"submission_matches predicate returned False "
                            f"for {self._submit_args!r}"
                        )
                except Exception as exc:
                    self.failures.append(f"submission_matches raised: {exc}")


def _tool_matches(actual: str, pattern: str) -> bool:
    """True if `actual` equals `pattern` or ends with `__<pattern>`."""
    return actual == pattern or actual.endswith(f"__{pattern}")


# ---------------------------------------------------------------------------
# ScoringHarness
# ---------------------------------------------------------------------------


class ScoringHarness(Harness):
    """Multi-dimensional rubric scoring evaluated after a trial.

    Each dimension maps to a ``(weight, scorer)`` pair. The scorer receives
    the ``RunResult`` and must return a float in ``[0, 1]``. Exceptions from
    scorers are caught and treated as ``0.0`` for that dimension.

    Call ``compute(result)`` after the trial to populate ``score`` and
    ``breakdown``.

    Example::

        scorer = ScoringHarness(rubric={
            "correctness": (0.7, lambda r: 1.0 if r.harnesses["submission"].submitted else 0.0),
            "efficiency":  (0.3, lambda r: max(0.0, 1.0 - r.total_tokens() / 10_000)),
        })
        result = (await case.run())[0]
        scorer.compute(result)
        print(scorer.score, scorer.breakdown)
    """

    def __init__(
        self,
        rubric: dict[str, tuple[float, Callable[[Any], float]]],
    ) -> None:
        self.rubric = rubric
        self.score: float | None = None
        self.breakdown: dict[str, float] = {}

    def name(self) -> str:
        return "scoring"

    def reset(self) -> None:
        self.score = None
        self.breakdown = {}

    def contribute(self) -> HarnessContribution:
        return HarnessContribution()

    def compute(self, result: Any) -> float:
        """Evaluate rubric against ``result``. Returns weighted score in ``[0, 1]``."""
        total_weight = sum(w for w, _ in self.rubric.values())
        if total_weight == 0:
            self.score = 0.0
            self.breakdown = {}
            return self.score

        weighted_sum = 0.0
        self.breakdown = {}
        for dim, (weight, scorer) in self.rubric.items():
            try:
                raw = max(0.0, min(1.0, float(scorer(result))))
            except Exception:
                raw = 0.0
            self.breakdown[dim] = raw
            weighted_sum += weight * raw

        self.score = weighted_sum / total_weight
        return self.score


# ---------------------------------------------------------------------------
# BudgetHarness
# ---------------------------------------------------------------------------


class BudgetHarness(Harness):
    """Blocks further tool calls when a token budget is exceeded.

    Token counts are read from ``AssistantMessage.usage`` as messages arrive
    during the run. Only ``input_tokens + output_tokens`` count toward the
    budget; cache tokens are excluded.

    The block is delivered as a PreToolUse hook decision, which the model
    sees as a rejected tool call. It is NOT raised as a Python exception.

    Exposes:
    - ``tokens_used``: running sum of input + output tokens seen so far.
    - ``tripped``: True once the budget has been exceeded.
    """

    def __init__(self, max_tokens: int) -> None:
        if max_tokens <= 0:
            raise ValueError("max_tokens must be positive")
        self.max_tokens = max_tokens
        self.tokens_used: int = 0
        self.tripped: bool = False

    def name(self) -> str:
        return "budget"

    def reset(self) -> None:
        self.tokens_used = 0
        self.tripped = False

    def contribute(self) -> HarnessContribution:
        async def message_hook(message: Any) -> None:
            if isinstance(message, AssistantMessage) and message.usage:
                self.tokens_used += int(message.usage.get("input_tokens", 0)) + int(
                    message.usage.get("output_tokens", 0)
                )

        async def pre_hook(
            input_data: dict[str, Any], _tool_use_id: str | None, _context: Any
        ) -> dict[str, Any]:
            if self.tokens_used > self.max_tokens:
                self.tripped = True
                return {
                    "decision": "block",
                    "reason": (
                        f"BudgetHarness: token budget {self.max_tokens:,} exceeded "
                        f"({self.tokens_used:,} used). Stop calling tools and wrap up."
                    ),
                }
            return {}

        return HarnessContribution(
            message_hooks=[message_hook],
            pre_tool_hooks=[pre_hook],
        )


# ---------------------------------------------------------------------------
# RetryHarness
# ---------------------------------------------------------------------------


class RetryHarness(Harness):
    """Encourages the agent to retry failed tool calls via additionalContext.

    When a tool call returns an error response, this harness injects an
    ``additionalContext`` note into the PostToolUse hook output, prompting
    the model to retry with corrected arguments. Once a tool has errored
    ``max_retries`` times, the hint is no longer added.

    Note: this harness cannot *automatically* re-execute a tool call —
    that is not possible through the hook API. It can only provide guidance
    to the model to encourage self-correction.

    Exposes:
    - ``retry_counts``: maps tool name to the number of error responses seen.
    - ``exhausted``: set of tool names whose retry budget is spent.
    """

    def __init__(self, max_retries: int = 3) -> None:
        if max_retries < 1:
            raise ValueError("max_retries must be at least 1")
        self.max_retries = max_retries
        self.retry_counts: dict[str, int] = {}
        self.exhausted: set[str] = set()

    def name(self) -> str:
        return "retry"

    def reset(self) -> None:
        self.retry_counts = {}
        self.exhausted = set()

    def contribute(self) -> HarnessContribution:
        async def post_hook(
            input_data: dict[str, Any], _tool_use_id: str | None, _context: Any
        ) -> dict[str, Any]:
            response = input_data.get("tool_response")
            is_error = isinstance(response, dict) and bool(response.get("is_error"))
            if not is_error:
                return {}

            tool = input_data.get("tool_name", "")
            self.retry_counts[tool] = self.retry_counts.get(tool, 0) + 1
            count = self.retry_counts[tool]

            if count > self.max_retries:
                self.exhausted.add(tool)
                return {}

            return {
                "hookSpecificOutput": {
                    "hookEventName": "PostToolUse",
                    "additionalContext": (
                        f"Tool {tool!r} returned an error "
                        f"(attempt {count}/{self.max_retries}). "
                        "Review the error and retry with corrected arguments."
                    ),
                }
            }

        return HarnessContribution(post_tool_hooks=[post_hook])


# ---------------------------------------------------------------------------
# SkillCoverageHarness
# ---------------------------------------------------------------------------


def _extract_skill_name(tool_name: str, tool_input: dict[str, Any]) -> str | None:
    """Extract the skill name from a Skill tool call.

    Handles two forms emitted by the SDK:
    - ``"Skill(answer-format)"`` (per-skill allowlist) → ``"answer-format"``
    - ``"Skill"`` (all-skills mode) → look in tool_input for common name keys
    """
    if tool_name.startswith("Skill(") and tool_name.endswith(")"):
        name = tool_name[6:-1].strip()
        return name or None
    for key in ("skill", "name", "skill_name"):
        val = tool_input.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
    return None


class SkillCoverageHarness(Harness):
    """Tracks which skills the agent invoked via the Skill tool.

    Can be used purely for observation or with assertions:

    Observation only::

        sc = SkillCoverageHarness()
        # after run:
        print(sc.invoked)        # ["answer-format"]
        print(sc.coverage_rate)  # 1.0 (no expected list set)

    With assertions::

        sc = SkillCoverageHarness(
            expected=["answer-format"],
            forbidden=["other-skill"],
        )
        sc.assert_ok()  # raises if missing or unexpected

    Exposes:
    - ``invoked`` — skill names called, in order (duplicates preserved).
    - ``missing`` — expected skills that were never invoked.
    - ``unexpected`` — forbidden skills that were invoked.
    - ``coverage_rate`` — fraction of expected skills invoked (1.0 when
      ``expected`` is empty).
    - ``assert_ok()`` — raises ``AssertionError`` if ``missing`` or
      ``unexpected`` is non-empty.
    """

    def __init__(
        self,
        expected: list[str] | None = None,
        forbidden: list[str] | None = None,
    ) -> None:
        self.expected: list[str] = list(expected or [])
        self.forbidden: list[str] = list(forbidden or [])
        self.invoked: list[str] = []

    def name(self) -> str:
        return "skill_coverage"

    def reset(self) -> None:
        self.invoked = []

    def contribute(self) -> HarnessContribution:
        async def pre_hook(
            input_data: dict[str, Any], _tool_use_id: str | None, _context: Any
        ) -> dict[str, Any]:
            tool = input_data.get("tool_name", "")
            if not tool.startswith("Skill"):
                return {}
            args = dict(input_data.get("tool_input", {}) or {})
            skill_name = _extract_skill_name(tool, args)
            self.invoked.append(skill_name if skill_name is not None else tool)
            return {}

        return HarnessContribution(pre_tool_hooks=[pre_hook])

    @property
    def missing(self) -> list[str]:
        """Expected skills that were not invoked."""
        invoked_set = set(self.invoked)
        return [s for s in self.expected if s not in invoked_set]

    @property
    def unexpected(self) -> list[str]:
        """Forbidden skills that were invoked."""
        forbidden_set = set(self.forbidden)
        return [s for s in self.invoked if s in forbidden_set]

    @property
    def coverage_rate(self) -> float:
        """Fraction of expected skills invoked. Returns 1.0 when ``expected`` is empty."""
        if not self.expected:
            return 1.0
        invoked_set = set(self.invoked)
        return sum(1 for s in self.expected if s in invoked_set) / len(self.expected)

    def assert_ok(self) -> None:
        """Raise ``AssertionError`` if any expected skills were missed or forbidden skills invoked."""
        failures: list[str] = []
        if self.missing:
            failures.append(f"skills not invoked: {self.missing}")
        if self.unexpected:
            failures.append(f"forbidden skills invoked: {self.unexpected}")
        if failures:
            lines = "\n".join(f"  - {f}" for f in failures)
            raise AssertionError(f"SkillCoverageHarness:\n{lines}")


# ---------------------------------------------------------------------------
# MultiStepHarness
# ---------------------------------------------------------------------------

#: Callback type for Step.on_submit. Receives the raw submission args dict.
#: May return a string (used as agent feedback for that step) or None
#: (falls back to Step.feedback). May be sync or async.
OnSubmitFn = Callable[[dict[str, Any]], "str | None | Awaitable[str | None]"]


def _step_input_schema(step: "Step") -> dict[str, Any]:
    """Return the JSON Schema for a step's MCP tool registration."""
    if step.schema is not None:
        return step.schema.model_json_schema()  # type: ignore[attr-defined]
    return {"type": "object", "additionalProperties": True}


def _schema_hint(step: "Step") -> str:
    """One-line field summary shown to the agent when transitioning steps.

    Returns an empty string when the step has no schema.
    """
    if step.schema is None:
        return ""
    props: dict[str, Any] = step.schema.model_json_schema().get("properties", {})  # type: ignore[attr-defined]
    if not props:
        return ""
    parts = []
    for field_name, meta in props.items():
        desc = meta.get("description") or meta.get("type", "any")
        parts.append(f'"{field_name}" ({desc})')
    return "{" + ", ".join(parts) + "}"


@dataclass
class Step:
    """One round in a :class:`MultiStepHarness` sequence.

    Args:
        schema: Optional Pydantic model to validate this step's submission.
            Validation failures are returned as errors to the agent so it
            can self-correct and resubmit.
        on_submit: Called with the raw submission args after successful
            validation. Use this to mutate the environment (write files,
            run commands, etc.). Return a string to override ``feedback``;
            return ``None`` to use the static ``feedback`` value instead.
            May be sync or async.
        feedback: Static feedback string sent to the agent after this step
            when ``on_submit`` returns ``None`` (or when no callback is set).
            Ignored on the final step.
    """

    schema: type | None = None
    on_submit: OnSubmitFn | None = None
    feedback: str = "Step complete. Proceed to the next step."


class MultiStepHarness(Harness):
    """Supports multi-round submit → feedback → submit workflows.

    Registers a single ``mcp__harness__test_submit`` tool. After each
    accepted submission the agent receives feedback and continues running;
    only after the final step does it stop. Each :class:`Step` can carry
    its own schema and an ``on_submit`` callback that mutates the
    environment and/or provides dynamic feedback.

    Example::

        env = FixtureEnvironment(files={"task.txt": "Solve step 1."}, ...)

        def after_step1(args):
            root = Path(env.cwd())
            (root / "step1.txt").write_text(args["answer"])
            (root / "task.txt").write_text("Now solve step 2 using step1.txt.")
            return "Step 1 recorded. Read task.txt for step 2 instructions."

        harness = MultiStepHarness(steps=[
            Step(schema=Step1Answer, on_submit=after_step1),
            Step(schema=Step2Answer),
        ])
        case = TestCase(
            harnesses=[harness, TimeoutHarness(max_tool_calls=20)],
            ...
        )
        report = await case.run()
        assert harness.completed
        print(harness.submissions)   # [Step1Answer(...), Step2Answer(...)]

    Attributes:
        submissions: Accepted submission objects in step order (validated
            Pydantic instances when ``schema`` is set, raw dicts otherwise).
        current_step: Index of the step currently awaiting submission.
        completed: True once all steps have been accepted.
        rejected: List of ``{"step": int, "args": dict}`` entries for every
            submission that failed schema validation.
    """

    def __init__(self, steps: list[Step]) -> None:
        if not steps:
            raise ValueError("steps must be non-empty")
        self.steps = steps
        self.submissions: list[Any] = []
        self.current_step: int = 0
        self.completed: bool = False
        self.rejected: list[dict[str, Any]] = []

    def name(self) -> str:
        return "multistep"

    def reset(self) -> None:
        self.submissions = []
        self.current_step = 0
        self.completed = False
        self.rejected = []

    def contribute(self) -> HarnessContribution:
        async def handler(args: dict[str, Any]) -> dict[str, Any]:
            if self.current_step >= len(self.steps):
                return {
                    "content": [{"type": "text", "text": "All steps are already complete."}],
                    "is_error": True,
                }

            step = self.steps[self.current_step]
            step_num = self.current_step + 1

            # Per-step schema validation
            if step.schema is not None:
                from pydantic import ValidationError

                try:
                    submission: Any = step.schema.model_validate(args)
                except ValidationError as exc:
                    self.rejected.append({"step": self.current_step, "args": args})
                    return {
                        "content": [
                            {
                                "type": "text",
                                "text": (
                                    f"Step {step_num} submission rejected — "
                                    f"schema validation failed:\n{exc}\n"
                                    "Fix the errors and call test_submit again."
                                ),
                            }
                        ],
                        "is_error": True,
                    }
            else:
                submission = args

            self.submissions.append(submission)
            is_last = self.current_step == len(self.steps) - 1
            self.current_step += 1

            # Resolve feedback: on_submit callback takes priority
            feedback: str = step.feedback
            if step.on_submit is not None:
                cb_result = step.on_submit(args)
                if inspect.isawaitable(cb_result):
                    cb_result = await cb_result
                if cb_result is not None:
                    feedback = cb_result

            if is_last:
                self.completed = True
                return {"content": [{"type": "text", "text": "All steps complete."}]}

            # Append next step's field names so the agent knows what to submit
            next_hint = _schema_hint(self.steps[self.current_step])
            if next_hint:
                feedback = f"{feedback}\n\nNext submission fields: {next_hint}"
            return {"content": [{"type": "text", "text": feedback}]}

        n = len(self.steps)
        # Use the first step's schema as the registered input_schema so the
        # agent sees the correct field names from the start.
        first_schema = _step_input_schema(self.steps[0])
        step1_hint = _schema_hint(self.steps[0])

        suffix = (
            f"\n\nThis task has {n} step{'s' if n != 1 else ''}. "
            "Complete each step by calling `mcp__harness__test_submit` with your answer. "
            "You will receive feedback and the next step's field names after each submission."
        )
        if step1_hint:
            suffix += f"\n\nStep 1 submission fields: {step1_hint}"

        mcp_tool = SdkMcpTool(
            name="test_submit",
            description=(
                "Submit your answer for the current step. "
                "After each intermediate step you will receive feedback and "
                "instructions for the next step. "
                f"There {'is' if n == 1 else 'are'} {n} step{'s' if n != 1 else ''} total."
            ),
            input_schema=first_schema,
            handler=handler,
        )
        return HarnessContribution(
            mcp_tools=[mcp_tool],
            allowed_tools=["mcp__harness__test_submit"],
            prompt_suffix=suffix,
        )
