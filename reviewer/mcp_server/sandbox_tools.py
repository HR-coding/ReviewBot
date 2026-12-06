"""The run_check tool: verify one suspected bug by running a test against the PR's code.

Who handles which failure:
- the test is broken before it runs (empty, too big, doesn't compile): ToolError,
  because the model wrote it and can send a fixed one;
- the sandbox can't produce a verdict (the commit can't be prepared, Docker is
  down, GitHub fails): a normal result with status "error", because rewriting
  the test won't help. The finding is reported as unverified.
"""

import logging
from collections.abc import Awaitable, Callable
from pathlib import Path

from mcp.server import MCPServer
from mcp.server.mcpserver import Context
from mcp.server.mcpserver.exceptions import ToolError
from reviewer.github import GitHubAPIError
from reviewer.mcp_server.arguments import Repo, Sha, TestCode
from reviewer.mcp_server.context import AppContext
from reviewer.sandbox.data_models import CheckResult, SandboxError
from reviewer.sandbox.run_check import Workspace, error_result, run_test_in
from reviewer.sandbox.run_repro_test import InvalidTestError, validate_test_code

logger = logging.getLogger(__name__)

# run_test(workspace, test_code, tmp_root) -> CheckResult. Tests pass a fake
# instead of starting containers.
RunTestFn = Callable[[Workspace, str, Path], Awaitable[CheckResult]]


async def run_test_in_container(workspace: Workspace, test_code: str, tmp_root: Path) -> CheckResult:
    return await run_test_in(workspace, test_code, tmp_root=tmp_root)


def register_sandbox_tools(mcp: MCPServer[AppContext], run_test: RunTestFn = run_test_in_container) -> None:
    @mcp.tool()
    async def run_check(repo: Repo, head_sha: Sha, test_code: TestCode, ctx: Context[AppContext]) -> CheckResult:
        """Run a pytest test against the PR's code at head_sha to confirm or reject a suspected bug.

        Write the test so that it FAILS if the bug is real: assert the correct behaviour.
        - status "failed": the bug is confirmed; `failures` holds the evidence.
        - status "passed": the bug is not confirmed.
        - status "error" or "timeout": no verdict (the test crashed, or the sandbox
          couldn't run it); `output_tail` says why.

        The file runs as test_repro.py with the repository root on the import path
        (e.g. `from stats import mean`). No network; 120 s and 512 MB per run.
        Only an assert, pytest.fail or pytest.raises in the test file counts as
        "failed". An exception escaping from the PR's code counts as "error", so to
        confirm that something crashes, catch the exception and call pytest.fail().
        The first check on a commit also installs its dependencies, which can take minutes.
        """
        try:
            validate_test_code(test_code)
        except InvalidTestError as err:
            raise ToolError(str(err)) from err

        app = ctx.request_context.lifespan_context
        try:
            # The lease keeps the workspace on disk while the test runs; the slot
            # limits how many test containers run at once.
            async with app.workspaces.lease(repo, head_sha) as workspace:
                async with app.container_slots:
                    return await run_test(workspace, test_code, app.work_dir)
        except (SandboxError, GitHubAPIError) as err:
            logger.warning("run_check %s@%s: %s", repo, head_sha[:7], err)
            return error_result(f"sandbox unavailable: {err}")
