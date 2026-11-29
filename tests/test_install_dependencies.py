"""
Installing a PR's dependencies (reviewer/sandbox/install_dependencies.py).

Tests marked `docker` need the docker daemon, the sandbox image and network
access to PyPI; they are skipped by default. Run them with:
    uv run pytest -m docker tests/test_install_dependencies.py
"""

import os
from pathlib import Path

import docker
import pytest

from reviewer.sandbox.docker_helpers import SANDBOX_IMAGE
from reviewer.sandbox.install_dependencies import (
    MAX_REQUIREMENTS_BYTES,
    UnsafeRequirementsError,
    _read_requirements,
    check_requirements,
    install_deps,
)
from reviewer.sandbox.data_models import Limits, SandboxError


class TestCheckRequirements:
    def test_plain_requirements_pass(self):
        text = (
            "# a comment\n"
            "\n"
            "requests\n"
            "httpx[http2]==0.28.1  # pinned\n"
            'tomli>=2 ; python_version < "3.11"\n'
        )
        assert check_requirements(text) == [
            "requests",
            "httpx[http2]==0.28.1",
            'tomli>=2; python_version < "3.11"',
        ]

    def test_hashes_are_dropped(self):
        text = "idna==3.10 --hash=sha256:aaaa --hash=sha256:bbbb\n"
        assert check_requirements(text) == ["idna==3.10"]

    def test_empty_file(self):
        assert check_requirements("# nothing\n\n") == []

    @pytest.mark.parametrize(
        "line",
        [
            "--index-url http://169.254.169.254/latest/",  # pip fetches from any host we let it
            "-i http://evil.example/simple",
            "--extra-index-url http://evil.example/simple",
            "--no-binary :all:",  # would turn sdist builds (setup.py) back on
            "--find-links http://evil.example/",
            "--trusted-host evil.example",
            "-r other.txt",
            "-c constraints.txt",
            "-e .",
            "-e git+https://evil.example/repo.git#egg=x",
        ],
    )
    def test_pip_options_refused(self, line):
        with pytest.raises(UnsafeRequirementsError, match="options are not allowed"):
            check_requirements(f"requests\n{line}\n")

    @pytest.mark.parametrize(
        "line",
        [
            "evil @ https://evil.example/evil-1.0-py3-none-any.whl",
            "evil @ file:///etc/passwd",
            "evil @ git+https://evil.example/repo.git",
        ],
    )
    def test_direct_references_refused(self, line):
        with pytest.raises(UnsafeRequirementsError, match="direct URL"):
            check_requirements(line)

    @pytest.mark.parametrize(
        "line",
        ["https://evil.example/evil-1.0-py3-none-any.whl", "./vendor/pkg", ".", "/abs/path", "not a package!"],
    )
    def test_urls_and_paths_refused(self, line):
        with pytest.raises(UnsafeRequirementsError, match="not a plain requirement"):
            check_requirements(line)

    def test_option_after_requirement_refused(self):
        with pytest.raises(UnsafeRequirementsError, match="only --hash"):
            check_requirements("requests --index-url http://evil.example/\n")

    def test_line_continuation_refused(self):
        with pytest.raises(UnsafeRequirementsError, match="continuation"):
            check_requirements("requests \\\n--index-url http://evil.example/\n")

    def test_too_many_requirements(self):
        with pytest.raises(UnsafeRequirementsError, match="more than"):
            check_requirements("".join(f"pkg{i}\n" for i in range(500)))


class TestReadRequirements:
    def test_missing_file(self, tmp_path: Path):
        assert _read_requirements(tmp_path) is None

    def test_regular_file(self, tmp_path: Path):
        (tmp_path / "requirements.txt").write_text("requests\n")
        assert _read_requirements(tmp_path) == "requests\n"

    def test_symlink_refused(self, tmp_path: Path):
        (tmp_path / "secret").write_text("x")
        (tmp_path / "requirements.txt").symlink_to(tmp_path / "secret")
        with pytest.raises(UnsafeRequirementsError, match="not a regular file"):
            _read_requirements(tmp_path)

    def test_directory_refused(self, tmp_path: Path):
        (tmp_path / "requirements.txt").mkdir()
        with pytest.raises(UnsafeRequirementsError, match="not a regular file"):
            _read_requirements(tmp_path)

    def test_too_large(self, tmp_path: Path):
        (tmp_path / "requirements.txt").write_text("x" * (MAX_REQUIREMENTS_BYTES + 1))
        with pytest.raises(UnsafeRequirementsError, match="over"):
            _read_requirements(tmp_path)


class TestInstallDepsOffline:
    @pytest.mark.anyio
    async def test_no_requirements_file_skips_docker(self, tmp_path: Path):
        src, deps = tmp_path / "src", tmp_path / "deps"
        src.mkdir()
        deps.mkdir()
        assert await install_deps(src, deps, image="no-such-image:never") == []

    @pytest.mark.anyio
    async def test_comment_only_file_skips_docker(self, tmp_path: Path):
        src, deps = tmp_path / "src", tmp_path / "deps"
        src.mkdir()
        deps.mkdir()
        (src / "requirements.txt").write_text("# none yet\n")
        assert await install_deps(src, deps, image="no-such-image:never") == []

    @pytest.mark.anyio
    async def test_deps_must_be_empty(self, tmp_path: Path):
        src, deps = tmp_path / "src", tmp_path / "deps"
        src.mkdir()
        deps.mkdir()
        (deps / "leftover").write_text("x")
        (src / "requirements.txt").write_text("iniconfig\n")
        with pytest.raises(ValueError, match="empty"):
            await install_deps(src, deps)


def _docker_ready() -> bool:
    try:
        client = docker.from_env()
        try:
            client.images.get(SANDBOX_IMAGE)
            return True
        finally:
            client.close()
    except Exception:
        return False


@pytest.mark.docker
@pytest.mark.skipif(not _docker_ready(), reason=f"needs docker and the {SANDBOX_IMAGE} image")
class TestInstallDepsDocker:
    @pytest.fixture
    def dirs(self, tmp_path: Path) -> tuple[Path, Path]:
        os.chmod(tmp_path, 0o700)  # like run_check's TemporaryDirectory
        src, deps = tmp_path / "src", tmp_path / "deps"
        src.mkdir()
        deps.mkdir()
        return src, deps

    @pytest.mark.anyio
    async def test_installs_a_wheel(self, dirs):
        src, deps = dirs
        (src / "requirements.txt").write_text("iniconfig==2.0.0\n")
        assert await install_deps(src, deps) == ["iniconfig==2.0.0"]
        assert (deps / "iniconfig" / "__init__.py").is_file()

    @pytest.mark.anyio
    async def test_host_can_delete_what_the_container_wrote(self, dirs):
        src, deps = dirs
        (src / "requirements.txt").write_text("iniconfig==2.0.0\n")
        await install_deps(src, deps)
        import shutil

        shutil.rmtree(deps)  # would raise PermissionError without umask 000
        assert not deps.exists()

    @pytest.mark.anyio
    async def test_unknown_package_is_a_sandbox_error(self, dirs):
        src, deps = dirs
        (src / "requirements.txt").write_text("this-package-does-not-exist-pr-reviewer==1.0\n")
        with pytest.raises(SandboxError, match="pip install failed"):
            await install_deps(src, deps)

    @pytest.mark.anyio
    async def test_missing_image(self, dirs):
        src, deps = dirs
        (src / "requirements.txt").write_text("iniconfig\n")
        with pytest.raises(SandboxError, match="not found"):
            await install_deps(src, deps, image="pr-reviewer-runner:does-not-exist")

    @pytest.mark.anyio
    async def test_deps_size_cap(self, dirs):
        src, deps = dirs
        (src / "requirements.txt").write_text("iniconfig==2.0.0\n")
        with pytest.raises(SandboxError, match="byte cap"):
            await install_deps(src, deps, limits=Limits(max_deps_bytes=100))

    @pytest.mark.anyio
    async def test_timeout_kills_the_container(self, dirs):
        src, deps = dirs
        (src / "requirements.txt").write_text("iniconfig==2.0.0\n")
        with pytest.raises(SandboxError, match="timed out"):
            await install_deps(src, deps, limits=Limits(install_timeout=1))
