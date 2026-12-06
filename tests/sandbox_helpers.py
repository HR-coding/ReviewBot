"""Checks shared by the tests that need Docker or the real GitHub token (marked `docker`)."""

import os
from pathlib import Path

import docker

from reviewer.sandbox.docker_helpers import SANDBOX_IMAGE

def docker_ready() -> bool:
    """True if the Docker daemon answers and the sandbox image is built."""
    try:
        client = docker.from_env()
        try:
            client.images.get(SANDBOX_IMAGE)
            return True
        finally:
            client.close()
    except Exception:
        return False


def _from_env_file(name: str) -> str | None:
    from dotenv import dotenv_values

    env_file = Path(__file__).resolve().parent.parent / ".env"
    return dotenv_values(env_file).get(name) if env_file.is_file() else None


def real_github_token() -> str | None:
    """The real token from .env. conftest.py puts a fake one in os.environ for every other test."""
    token = _from_env_file("GITHUB_TOKEN")
    return token if token and token != os.environ.get("GITHUB_TOKEN") else None


def e2e_target() -> tuple[str, str] | None:
    """(repo, head_sha) for the live end-to-end tests, from E2E_REPO and E2E_HEAD_SHA in .env.

    Which repository to test against is configuration, not code. The commit is
    pinned (a commit never changes), and the tests expect it to contain the
    sandbox's stats.py: moving_average with an off-by-one bug, and a correct median.
    Returns None (the tests skip) if either is missing.
    """
    repo = os.environ.get("E2E_REPO") or _from_env_file("E2E_REPO")
    sha = os.environ.get("E2E_HEAD_SHA") or _from_env_file("E2E_HEAD_SHA")
    return (repo, sha) if repo and sha else None


def e2e_ready() -> bool:
    """True if the live end-to-end tests can run: Docker, the image, a real token and a target."""
    return docker_ready() and real_github_token() is not None and e2e_target() is not None


E2E_REPO, E2E_HEAD_SHA = e2e_target() or ("", "")
E2E_SKIP_REASON = "needs docker, the sandbox image, GITHUB_TOKEN and E2E_REPO / E2E_HEAD_SHA in .env"
