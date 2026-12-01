"""Fetching and safely extracting a PR's source (reviewer/sandbox/download_source.py). No Docker needed.

The tarball is attacker-controlled, so most tests build a MALICIOUS archive in
memory and check two things: extract_safely raises UnsafeArchiveError, and
nothing was written anywhere (not outside `dest`, and not inside it either:
extraction is all or nothing). One test uses a real `git archive` tarball, which has
the same layout as GitHub's (one `owner-repo-<sha7>/` top directory plus a pax
global header holding the commit id).
"""

import io
import shutil
import stat
import subprocess
import tarfile
from pathlib import Path

import httpx
import pytest

from reviewer.ingest.github_client import GitHubClient
from reviewer.sandbox.data_models import Limits
from reviewer.sandbox.download_source import UnsafeArchiveError, extract_safely, fetch_source

TOP = "HR-coding-pr-reviewer-sandbox-90b0cdc"
SHA = "90b0cdc93e002cd655d651df9133e1e4c1773e4f"


def make_tar(*entries: tuple, gzip: bool = True) -> bytes:
    """Build a tarball in memory. Each entry is (kind, name, extra):

        ("file", name, b"content")      ("dir", name, None)
        ("sym", name, "target")         ("hard", name, "archive/path/of/target")
        ("fifo", name, None)            ("file", name, b"...", 0o4755)  # 4th item = mode
    """
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz" if gzip else "w") as tar:
        for entry in entries:
            kind, name, extra = entry[:3]
            info = tarfile.TarInfo(name)
            info.mode = entry[3] if len(entry) > 3 else (0o755 if kind == "dir" else 0o644)
            if kind == "file":
                info.size = len(extra)
                tar.addfile(info, io.BytesIO(extra))
                continue
            info.type = {
                "dir": tarfile.DIRTYPE,
                "sym": tarfile.SYMTYPE,
                "hard": tarfile.LNKTYPE,
                "fifo": tarfile.FIFOTYPE,
            }[kind]
            if kind in ("sym", "hard"):
                info.linkname = extra
            tar.addfile(info)
    return buf.getvalue()


def tree(root: Path) -> set[str]:
    """Every path under `root`, relative, for exact before/after comparisons."""
    return {str(p.relative_to(root)) for p in root.rglob("*")}


@pytest.fixture
def dest(tmp_path) -> Path:
    """An empty extraction directory INSIDE tmp_path, so escapes land in tmp_path where we can see them."""
    d = tmp_path / "dest"
    d.mkdir()
    return d


def assert_rejected(archive: bytes, dest: Path, match: str, **kwargs) -> None:
    """The archive is refused, and nothing was written inside or next to `dest`."""
    with pytest.raises(UnsafeArchiveError, match=match):
        extract_safely(archive, dest, **kwargs)
    assert tree(dest) == set()
    assert tree(dest.parent) == {"dest"}


class TestPathEscapes:
    """Every way an entry can try to land outside `dest`."""

    @pytest.mark.parametrize(
        "name",
        ["../evil.py", f"{TOP}/../../evil.py", f"{TOP}/a/../../../evil.py"],
    )
    def test_dotdot_paths(self, dest, name):
        # Outside the top directory, or climbing out of it.
        assert_rejected(make_tar(("dir", f"{TOP}/", None), ("file", name, b"x")), dest, "outside|'\\.\\.'")

    @pytest.mark.parametrize("name", ["/etc/evil", f"/{TOP}/evil"])
    def test_absolute_paths(self, dest, name):
        assert_rejected(make_tar(("dir", f"{TOP}/", None), ("file", name, b"x")), dest, "outside|unsafe")

    @pytest.mark.parametrize("target", ["/etc/passwd", "../../outside", "../.."])
    def test_symlink_pointing_outside(self, dest, target):
        # From the top level, ".." already leaves dest. Either layer may refuse it
        # first (our check, or tarfile's data filter): both must, and one is enough.
        assert_rejected(
            make_tar(("dir", f"{TOP}/", None), ("sym", f"{TOP}/link", target)), dest, "symlink|outside the destination"
        )

    @pytest.mark.parametrize("order", ["chain_link_first", "chain_link_last"])
    def test_symlink_chain_escape_in_either_order(self, dest, order):
        # "q -> a/b/.." looks like it stays inside ("a"), but "a/b -> .." makes it
        # resolve to dest/.. . Only resolving through ALL links catches this.
        dirs = [("dir", f"{TOP}/", None), ("dir", f"{TOP}/a/", None)]
        bridge = ("sym", f"{TOP}/a/b", "..")
        q = ("sym", f"{TOP}/q", "a/b/../..")
        entries = [*dirs, bridge, q] if order == "chain_link_first" else [*dirs, q, bridge]
        assert_rejected(make_tar(*entries), dest, "resolves outside")

    def test_writing_through_a_symlink(self, dest):
        # Even an inside-pointing link must not be used as a directory to write into.
        archive = make_tar(
            ("dir", f"{TOP}/", None),
            ("dir", f"{TOP}/sub/", None),
            ("sym", f"{TOP}/l", "sub"),
            ("file", f"{TOP}/l/x.py", b"x"),
        )
        assert_rejected(archive, dest, "through the symlink")

    def test_duplicate_name_cannot_overwrite_a_symlink(self, dest):
        # A file written onto an existing symlink follows the link.
        archive = make_tar(
            ("dir", f"{TOP}/", None),
            ("sym", f"{TOP}/f", "g"),
            ("file", f"{TOP}/f", b"x"),
        )
        assert_rejected(archive, dest, "twice")

    def test_symlink_loop(self, dest):
        archive = make_tar(("dir", f"{TOP}/", None), ("sym", f"{TOP}/a", "b"), ("sym", f"{TOP}/b", "a"))
        assert_rejected(archive, dest, "resolves outside")

    def test_hard_link_outside_the_archive(self, dest):
        archive = make_tar(("dir", f"{TOP}/", None), ("hard", f"{TOP}/h", "/etc/passwd"))
        assert_rejected(archive, dest, "hard link")

    def test_very_long_path(self, dest):
        archive = make_tar(("dir", f"{TOP}/", None), ("file", f"{TOP}/" + "a/" * 600 + "x", b"x"))
        assert_rejected(archive, dest, "longer than")


class TestArchiveShape:
    def test_two_top_level_directories(self, dest):
        archive = make_tar(("dir", f"{TOP}/", None), ("dir", "other/", None), ("file", "other/x", b"x"))
        assert_rejected(archive, dest, "outside")

    def test_top_level_entry_must_be_a_directory(self, dest):
        assert_rejected(make_tar(("file", "just-a-file", b"x")), dest, "not a directory")

    def test_empty_archive(self, dest):
        assert_rejected(make_tar(), dest, "empty")

    def test_not_a_tarball(self, dest):
        assert_rejected(b"<html>rate limited</html>", dest, "cannot extract")

    def test_device_or_fifo_is_refused(self, dest):
        # tarfile's data filter refuses special files.
        assert_rejected(make_tar(("dir", f"{TOP}/", None), ("fifo", f"{TOP}/pipe", None)), dest, "special|pipe")

    def test_destination_must_be_empty(self, dest):
        (dest / "leftover").write_text("x")
        with pytest.raises(ValueError, match="not empty"):
            extract_safely(make_tar(("dir", f"{TOP}/", None)), dest)


class TestLimits:
    """Caps checked while reading, before anything is written."""

    def test_too_many_entries(self, dest):
        files = [("file", f"{TOP}/f{i}", b"x") for i in range(10)]
        assert_rejected(make_tar(("dir", f"{TOP}/", None), *files), dest, "more than 5 entries", limits=Limits(max_files=5))

    def test_unpacks_too_big(self, dest):
        # A gzip bomb in miniature: 2 KB of zeros compresses to a few bytes.
        archive = make_tar(("dir", f"{TOP}/", None), ("file", f"{TOP}/zeros", b"\0" * 2048))
        assert len(archive) < 1024
        assert_rejected(archive, dest, "more than 1000 bytes", limits=Limits(max_unpacked_bytes=1000))

    def test_all_or_nothing(self, dest):
        # Good entries BEFORE the bad one must not be left behind.
        archive = make_tar(
            ("dir", f"{TOP}/", None),
            ("file", f"{TOP}/good.py", b"ok"),
            ("file", f"{TOP}/../evil.py", b"x"),
        )
        assert_rejected(archive, dest, "'\\.\\.'")


class TestGoodArchives:
    def test_inside_links_and_modes(self, dest):
        archive = make_tar(
            ("dir", f"{TOP}/", None),
            ("dir", f"{TOP}/docs/", None),
            ("file", f"{TOP}/README.md", b"hello"),
            ("sym", f"{TOP}/docs/README.md", "../README.md"),  # common in real repos
            ("hard", f"{TOP}/copy.md", f"{TOP}/README.md"),
            ("file", f"{TOP}/run.sh", b"echo", 0o755),
            ("file", f"{TOP}/suid", b"x", 0o4755),
        )

        extract_safely(archive, dest)

        assert tree(dest) == {"docs", "README.md", "docs/README.md", "copy.md", "run.sh", "suid"}
        assert (dest / "docs" / "README.md").is_symlink()
        assert (dest / "docs" / "README.md").read_text() == "hello"
        assert (dest / "copy.md").read_text() == "hello"
        assert (dest / "run.sh").stat().st_mode & stat.S_IXUSR  # exec bit kept
        assert not (dest / "suid").stat().st_mode & stat.S_ISUID  # setuid stripped

    @pytest.mark.skipif(shutil.which("git") is None, reason="needs git")
    def test_real_git_archive(self, dest, tmp_path):
        # Same layout as GitHub's tarball (prefix dir + pax global header).
        repo = tmp_path / "repo"
        repo.mkdir()
        (repo / "pkg").mkdir()
        (repo / "pkg" / "stats.py").write_text("def mean(xs):\n    return sum(xs) / len(xs)\n")
        (repo / "README.md").write_text("# demo\n")
        (repo / "pkg" / "README.md").symlink_to("../README.md")
        env = {"GIT_CONFIG_GLOBAL": "/dev/null", "GIT_CONFIG_NOSYSTEM": "1", "PATH": "/usr/bin:/bin",
               "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@t", "GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@t"}
        git = ["git", "-C", str(repo)]
        subprocess.run([*git, "init", "-q"], check=True, env=env)
        subprocess.run([*git, "add", "-A"], check=True, env=env)
        subprocess.run([*git, "commit", "-qm", "init"], check=True, env=env)
        archive = subprocess.run(
            [*git, "archive", "--format=tar.gz", f"--prefix={TOP}/", "HEAD"], check=True, env=env, capture_output=True
        ).stdout

        extract_safely(archive, dest)

        assert tree(dest) == {"README.md", "pkg", "pkg/stats.py", "pkg/README.md"}
        assert (dest / "pkg" / "stats.py").read_text().startswith("def mean")
        assert (dest / "pkg" / "README.md").is_symlink()

    def test_uncompressed_tar_also_works(self, dest):
        extract_safely(make_tar(("dir", f"{TOP}/", None), ("file", f"{TOP}/a.py", b"x"), gzip=False), dest)
        assert tree(dest) == {"a.py"}


class TestFetchSource:
    @pytest.mark.anyio
    @pytest.mark.parametrize(
        ("repo", "sha", "match"),
        [
            ("HR-coding/pr-reviewer-sandbox", "90b0cdc", "40-character"),  # short sha
            ("HR-coding/pr-reviewer-sandbox", "../../user", "40-character"),  # path injection
            ("HR-coding/pr-reviewer-sandbox/../x", SHA, "owner/name"),
            ("../x", SHA, "owner/name"),  # one slash, but ".." would leave /repos/
            ("owner/..", SHA, "owner/name"),
        ],
    )
    async def test_bad_repo_or_sha_never_reaches_github(self, dest, repo, sha, match):
        def handler(request: httpx.Request) -> httpx.Response:
            raise AssertionError(f"no request should be made, got {request.url}")

        async with GitHubClient("t", transport=httpx.MockTransport(handler)) as gh:
            with pytest.raises(ValueError, match=match):
                await fetch_source(repo, sha, dest, gh=gh)

    @pytest.mark.anyio
    async def test_downloads_and_extracts(self, dest):
        archive = make_tar(("dir", f"{TOP}/", None), ("file", f"{TOP}/stats.py", b"def f(): pass\n"))

        def handler(request: httpx.Request) -> httpx.Response:
            if request.url.host == "api.github.com":
                return httpx.Response(302, headers={"location": f"https://codeload.github.com/x/tar.gz/{SHA}"})
            return httpx.Response(200, content=archive)

        async with GitHubClient("t", transport=httpx.MockTransport(handler)) as gh:
            await fetch_source("HR-coding/pr-reviewer-sandbox", SHA, dest, gh=gh)

        assert (dest / "stats.py").read_text() == "def f(): pass\n"
