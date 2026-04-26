from __future__ import annotations

import traceback
from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Any

from claude_agent_sdk import (
    ClaudeAgentOptions,
    HookMatcher,
    ResultMessage,
    SdkMcpTool,
    create_sdk_mcp_server,
    query,
)

from .agent import Agent
from .environment import Environment, MockTool
from .harness import Harness, HarnessContribution


@dataclass
class RunResult:
    """Result of a single trial.

    `harnesses` maps each harness's `name()` to the harness instance after
    the run (so callers can read captured state like `submission` or
    `events`). The harness instance is shared across trials; snapshot any
    fields you care about before the next trial runs.
    """

    harnesses: dict[str, Harness]
    trajectory: list[Any] = field(default_factory=list)
    error: str | None = None

    def result_message(self) -> ResultMessage | None:
        """The terminal `ResultMessage` from the trajectory, if any."""
        for m in reversed(self.trajectory):
            if isinstance(m, ResultMessage):
                return m
        return None

    def usage(self) -> dict[str, Any]:
        """Token usage from the terminal `ResultMessage`, or `{}`."""
        rm = self.result_message()
        return dict(rm.usage or {}) if rm else {}

    def total_tokens(self) -> int:
        """`input_tokens + output_tokens` from the terminal usage dict.

        Cache-read and cache-creation tokens are NOT counted here — assert
        on `usage()` directly if you need to bound those separately.
        """
        u = self.usage()
        return int(u.get("input_tokens", 0)) + int(u.get("output_tokens", 0))


@dataclass
class Report:
    """Aggregate result of `TestCase.run()` across all trials.

    Iterable and indexable over its trials, so existing code that loops
    over the return value of `case.run()` keeps working.
    """

    case_name: str
    trials: list[RunResult]

    def __iter__(self) -> Iterator[RunResult]:
        return iter(self.trials)

    def __len__(self) -> int:
        return len(self.trials)

    def __getitem__(self, idx: int) -> RunResult:
        return self.trials[idx]

    def tokens_per_trial(self) -> list[int]:
        """`input_tokens + output_tokens` for each trial."""
        return [t.total_tokens() for t in self.trials]

    def total_tokens(self) -> int:
        """Sum of `input_tokens + output_tokens` across all trials."""
        return sum(self.tokens_per_trial())

    def token_usage(self) -> dict[str, int]:
        """Per-field usage summed across trials (input/output/cache tokens)."""
        total: dict[str, int] = {}
        for trial in self.trials:
            for key, value in trial.usage().items():
                if isinstance(value, bool) or not isinstance(value, (int, float)):
                    continue
                total[key] = total.get(key, 0) + int(value)
        return total


@dataclass
class TestCase:
    """A runnable recipe combining an agent, environment, harnesses, and prompt."""

    agent: Agent
    environment: Environment
    harnesses: list[Harness]
    prompt: str
    name: str = "test"
    trials: int = 1
    max_turns: int | None = None

    async def run(self) -> Report:
        """Run `_run_once` `trials` times and return a `Report`."""
        trials = [await self._run_once() for _ in range(self.trials)]
        return Report(case_name=self.name, trials=trials)

    async def _run_once(self) -> RunResult:
        for h in self.harnesses:
            h.reset()

        merged = _merge_contributions([h.contribute() for h in self.harnesses])

        mock_tools = [_mock_to_sdk_tool(m) for m in self.environment.mock_tools()]
        all_mcp_tools: list[SdkMcpTool] = list(merged.mcp_tools) + mock_tools

        mock_tool_names = [f"mcp__harness__{m.name}" for m in self.environment.mock_tools()]
        allowed = _dedupe(
            list(self.agent.declared_tools())
            + list(self.environment.allowed_real_tools())
            + list(merged.allowed_tools)
            + mock_tool_names
        )

        mcp_servers: dict[str, Any] = {}
        if all_mcp_tools:
            mcp_servers["harness"] = create_sdk_mcp_server(
                name="harness", tools=all_mcp_tools
            )

        hooks: dict[str, list[HookMatcher]] = {}
        if merged.pre_tool_hooks:
            hooks["PreToolUse"] = [HookMatcher(hooks=list(merged.pre_tool_hooks))]
        if merged.post_tool_hooks:
            hooks["PostToolUse"] = [HookMatcher(hooks=list(merged.post_tool_hooks))]

        system_prompt = self.agent.system_prompt() + merged.prompt_suffix

        options_kwargs: dict[str, Any] = {
            "system_prompt": system_prompt,
            "allowed_tools": allowed,
            "permission_mode": "bypassPermissions",
            "mcp_servers": mcp_servers,
        }
        if hooks:
            options_kwargs["hooks"] = hooks
        cwd = self.environment.cwd()
        if cwd is not None:
            options_kwargs["cwd"] = cwd
        model = self.agent.model()
        if model:
            options_kwargs["model"] = model
        if self.max_turns is not None:
            options_kwargs["max_turns"] = self.max_turns
        skills = self.agent.skills()
        if skills is not None:
            options_kwargs["skills"] = skills

        harnesses_by_name = {h.name(): h for h in self.harnesses}
        result = RunResult(harnesses=harnesses_by_name)

        try:
            await self.environment.setup()
            # `cwd` may have been unset at construction but created during setup
            # (e.g., FixtureEnvironment creates its tempdir in setup).
            cwd_after = self.environment.cwd()
            if cwd_after is not None:
                options_kwargs["cwd"] = cwd_after

            options = ClaudeAgentOptions(**options_kwargs)

            async for message in query(prompt=self.prompt, options=options):
                result.trajectory.append(message)
                for mhook in merged.message_hooks:
                    await mhook(message)
        except Exception:
            result.error = traceback.format_exc()
        finally:
            try:
                await self.environment.teardown()
            except Exception as teardown_exc:  # pragma: no cover - best effort
                if result.error is None:
                    result.error = f"teardown failed: {teardown_exc}"

        return result


def _merge_contributions(contribs: list[HarnessContribution]) -> HarnessContribution:
    merged = HarnessContribution()
    for c in contribs:
        merged.mcp_tools.extend(c.mcp_tools)
        merged.allowed_tools.extend(c.allowed_tools)
        merged.pre_tool_hooks.extend(c.pre_tool_hooks)
        merged.post_tool_hooks.extend(c.post_tool_hooks)
        merged.message_hooks.extend(c.message_hooks)
        if c.prompt_suffix:
            merged.prompt_suffix += c.prompt_suffix
    merged.allowed_tools = _dedupe(merged.allowed_tools)
    return merged


def _dedupe(items: list[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for item in items:
        if item not in seen:
            seen.add(item)
            out.append(item)
    return out


def _mock_to_sdk_tool(m: MockTool) -> SdkMcpTool:
    return SdkMcpTool(
        name=m.name,
        description=m.description,
        input_schema=m.input_schema,
        handler=m.handler,
    )
