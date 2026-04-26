from __future__ import annotations

import asyncio
import inspect
import os
import shutil
import tempfile
from abc import ABC, abstractmethod
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Union

SetupFn = Callable[[Path], Union[Awaitable[None], None]]


@dataclass
class MockTool:
    """A fake tool registered on the shared `harness` MCP server.

    The handler is an async callable that receives the tool input dict and
    returns an MCP-style response dict (e.g. `{"content": [...]}`).
    """

    name: str
    description: str
    input_schema: dict[str, Any] | type
    handler: Callable[[dict[str, Any]], Awaitable[dict[str, Any]]]


class Environment(ABC):
    """The world the agent runs in: filesystem, mocks, and allowed real tools."""

    @abstractmethod
    async def setup(self) -> None: ...

    @abstractmethod
    async def teardown(self) -> None: ...

    @abstractmethod
    def mock_tools(self) -> list[MockTool]: ...

    @abstractmethod
    def allowed_real_tools(self) -> list[str]: ...

    @abstractmethod
    def cwd(self) -> str | None: ...


class NullEnvironment(Environment):
    """No-op environment: no files, no mocks, no real tools."""

    async def setup(self) -> None:
        return None

    async def teardown(self) -> None:
        return None

    def mock_tools(self) -> list[MockTool]:
        return []

    def allowed_real_tools(self) -> list[str]:
        return []

    def cwd(self) -> str | None:
        return None


class EnvironmentSetupError(RuntimeError):
    """Raised when a fixture setup step (shell command or Python fn) fails."""


@dataclass
class FixtureEnvironment(Environment):
    """Tempdir environment built in four ordered phases on `setup()`:

    1. A fresh tempdir is created.
    2. Each entry in `files` is written relative to the tempdir (parents
       created as needed).
    3. `setup_commands` (shell strings) and `setup_fn` (Python callable)
       run inside the tempdir. Use either, both, or neither.
    4. `setup_script` (a `.py` or `.sh` file path) runs inside the tempdir.

    `setup_commands` are run sequentially with `shell=True` and `cwd` set
    to the tempdir. A non-zero exit code aborts setup with
    `EnvironmentSetupError`; stdout/stderr are attached to the exception.

    `setup_fn` receives the tempdir path as a `Path`. It may be sync or
    async; if it raises, setup is aborted and the tempdir is cleaned up.
    `setup_commands` run before `setup_fn`.

    `setup_script` is a path to a `.py` or `.sh` file. It is executed
    after `setup_fn` with the tempdir as the working directory. The
    tempdir path is also passed as the first positional argument
    (``sys.argv[1]`` / ``$1``) and as the ``AGENT_TEST_DIR`` environment
    variable. A non-zero exit code raises `EnvironmentSetupError`.

    The tempdir is always removed on `teardown()`, even if setup failed.
    """

    files: dict[str, str] = field(default_factory=dict)
    mocks: list[MockTool] = field(default_factory=list)
    allowed_real: list[str] = field(default_factory=list)
    setup_commands: list[str] = field(default_factory=list)
    setup_fn: SetupFn | None = None
    setup_script: str | Path | None = None
    _tmpdir: str | None = field(default=None, init=False, repr=False)

    async def setup(self) -> None:
        self._tmpdir = tempfile.mkdtemp(prefix="agent-test-")
        root = Path(self._tmpdir)
        try:
            for rel, content in self.files.items():
                target = root / rel
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text(content)

            for cmd in self.setup_commands:
                await _run_shell(cmd, cwd=root)

            if self.setup_fn is not None:
                result = self.setup_fn(root)
                if inspect.isawaitable(result):
                    await result

            if self.setup_script is not None:
                await _run_script(Path(self.setup_script), cwd=root)
        except Exception:
            await self.teardown()
            raise

    async def teardown(self) -> None:
        if self._tmpdir is not None:
            shutil.rmtree(self._tmpdir, ignore_errors=True)
            self._tmpdir = None

    def mock_tools(self) -> list[MockTool]:
        return list(self.mocks)

    def allowed_real_tools(self) -> list[str]:
        return list(self.allowed_real)

    def cwd(self) -> str | None:
        return self._tmpdir


async def _run_shell(cmd: str, cwd: Path) -> None:
    proc = await asyncio.create_subprocess_shell(
        cmd,
        cwd=str(cwd),
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    stdout_b, stderr_b = await proc.communicate()
    if proc.returncode != 0:
        raise EnvironmentSetupError(
            f"setup command failed (exit {proc.returncode}): {cmd!r}\n"
            f"--- stdout ---\n{stdout_b.decode(errors='replace')}\n"
            f"--- stderr ---\n{stderr_b.decode(errors='replace')}"
        )


async def _run_script(script: Path, cwd: Path) -> None:
    """Run a .py or .sh setup script inside cwd.

    Dispatches to ``python3`` for ``.py`` files and ``bash`` for everything
    else. The tempdir path is passed as the first positional argument and
    as ``AGENT_TEST_DIR`` in the child's environment.
    """
    if not script.exists():
        raise EnvironmentSetupError(f"setup_script not found: {script}")

    interpreter = "python3" if script.suffix.lower() == ".py" else "bash"
    env = {**os.environ, "AGENT_TEST_DIR": str(cwd)}

    proc = await asyncio.create_subprocess_exec(
        interpreter, str(script), str(cwd),
        cwd=str(cwd),
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
        env=env,
    )
    stdout_b, stderr_b = await proc.communicate()
    if proc.returncode != 0:
        raise EnvironmentSetupError(
            f"setup_script failed (exit {proc.returncode}): {script}\n"
            f"--- stdout ---\n{stdout_b.decode(errors='replace')}\n"
            f"--- stderr ---\n{stderr_b.decode(errors='replace')}"
        )
