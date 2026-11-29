# Image for run_check. It runs one repro test against a PR's code.
#
#   docker build -t pr-reviewer-runner:py3.12 reviewer/sandbox/
#
# The image contains only Python and pytest. The PR's files are mounted at run time:
#   /work                 PR source, read-only
#   /deps                 PR dependencies; written by the install container, read-only in the test container
#   /check/test_repro.py  the test, read-only, kept outside /work
#   /out                  pytest's junit.xml; the only writable mount in the test container
#
# Network, read-only root, cap_drop, no-new-privileges and resource limits are
# set by the Python code when it starts each container. A Dockerfile cannot set them.

FROM python:3.12-slim

# PYTHONDONTWRITEBYTECODE: /work is read-only, so skip writing __pycache__.
# PYTHONUNBUFFERED: output is flushed immediately, so the logs are complete after a kill.
# PIP_*: no prompts, no version check, no cache.
# HOME=/tmp: the root filesystem is read-only; /tmp is a writable tmpfs.
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_INPUT=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_NO_CACHE_DIR=1 \
    HOME=/tmp

# Same pytest version as the dev environment. It is installed in the image's
# site-packages, which the PR cannot write to.
RUN pip install "pytest==9.2.0"

# Add /deps to sys.path after site-packages, using a .pth file.
# PYTHONPATH would put /deps first, so a pytest or pluggy installed from the
# PR's requirements.txt would replace ours.
RUN echo /deps > "$(python -c 'import sysconfig; print(sysconfig.get_path("purelib"))')/sandbox-deps.pth"

# Unprivileged user: no login shell, no home directory.
# The Python code also passes user="10001", in case a different image is used.
RUN useradd --uid 10001 --user-group --no-create-home --shell /usr/sbin/nologin sandbox \
    && mkdir -p /work /deps /check /out \
    && chown 10001:10001 /deps /out

USER 10001
WORKDIR /work

# No CMD or ENTRYPOINT: the Python code passes the command for each container.
