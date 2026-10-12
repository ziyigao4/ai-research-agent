"""Where experiment code actually runs.

LocalExecutor   - separate OS process, scrubbed environment (no host credentials), rlimits,
                  own process group, timeout + cancellation. NOT a security boundary against
                  hostile code: it shares your filesystem and network. Use it for code you reviewed.
DockerExecutor  - same contract inside a container with no network, read-only project mount,
                  CPU/memory/pid limits. This is the isolation to use for agent-generated code.
InProcessExecutor - no isolation at all; for tests and benchmarks of trusted adapters.

A remote GPU worker is another subclass: ship the job directory, run the same worker module, fetch it back.
"""

from __future__ import annotations

import os
import resource
import shutil
import signal
import subprocess
import sys
import time
from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from ..models import ResourceLimits

PLATFORM_SRC = Path(__file__).resolve().parents[2]  # .../src
SAFE_ENV_KEYS = ("PATH", "LANG", "LC_ALL", "TMPDIR", "SYSTEMROOT")


@dataclass
class WorkerJob:
    project_dir: Path
    run_dir: Path  # contains job.json; worker writes result.json and artifacts here
    limits: ResourceLimits


@dataclass
class ExecResult:
    returncode: int
    timed_out: bool = False
    cancelled: bool = False
    wall_s: float = 0.0
    cpu_s: float = 0.0
    max_rss_mb: float = 0.0


class Executor(ABC):
    name: str

    @abstractmethod
    def run(self, job: WorkerJob, should_cancel: Callable[[], bool] = lambda: False) -> ExecResult: ...


def scrubbed_env(run_dir: Path) -> dict[str, str]:
    """Minimum environment: nothing named *KEY*, *TOKEN*, *SECRET* (or anything else) is inherited."""
    env = {k: os.environ[k] for k in SAFE_ENV_KEYS if k in os.environ}
    env.update(
        HOME=str(run_dir), PYTHONPATH=str(PLATFORM_SRC), PYTHONDONTWRITEBYTECODE="1", PYTHONHASHSEED="0",
        OMP_NUM_THREADS="2", MPLBACKEND="Agg",
    )  # fmt: skip
    return env


def _supervise(argv: list[str], cwd: Path, log_path: Path, env: dict[str, str], limits: ResourceLimits,
               should_cancel: Callable[[], bool], on_kill: Callable[[], None] | None = None) -> ExecResult:  # fmt: skip
    def set_limits() -> None:
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
        if limits.cpu_s:
            resource.setrlimit(resource.RLIMIT_CPU, (limits.cpu_s, limits.cpu_s + 5))
        if sys.platform.startswith("linux"):  # RLIMIT_AS is not enforceable on macOS
            cap = limits.memory_mb * 1024 * 1024
            resource.setrlimit(resource.RLIMIT_AS, (cap, cap))

    start = time.monotonic()
    timed_out = cancelled = False
    with open(log_path, "wb") as log:
        proc = subprocess.Popen(argv, cwd=cwd, env=env, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                start_new_session=True, preexec_fn=set_limits)  # noqa: PLW1509  # fmt: skip
        rusage = None
        while True:
            pid, status, ru = os.wait4(proc.pid, os.WNOHANG)
            if pid:
                rusage, code = ru, os.waitstatus_to_exitcode(status)
                break
            if time.monotonic() - start > limits.timeout_s:
                timed_out = True
            elif should_cancel():
                cancelled = True
            if timed_out or cancelled:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                if on_kill:
                    on_kill()
                _, status, rusage = os.wait4(proc.pid, 0)
                code = -9
                break
            time.sleep(0.05)
        proc.returncode = code
    rss_div = 1e6 if sys.platform == "darwin" else 1e3  # ru_maxrss: bytes on macOS, kilobytes on Linux
    return ExecResult(
        returncode=code, timed_out=timed_out, cancelled=cancelled, wall_s=time.monotonic() - start,
        cpu_s=(rusage.ru_utime + rusage.ru_stime) if rusage else 0.0, max_rss_mb=(rusage.ru_maxrss / rss_div) if rusage else 0.0,
    )  # fmt: skip


class LocalExecutor(Executor):
    name = "local"

    def __init__(self, python: str = sys.executable):
        self.python = python

    def run(self, job: WorkerJob, should_cancel=lambda: False) -> ExecResult:
        argv = [
            self.python,
            "-m",
            "research_agent.execution.worker",
            "--project",
            str(job.project_dir),
            "--run",
            str(job.run_dir),
        ]
        return _supervise(
            argv, job.run_dir, job.run_dir / "stdout.log", scrubbed_env(job.run_dir), job.limits, should_cancel
        )


class DockerExecutor(Executor):
    """Requires Docker and an image containing the project's Python dependencies (see docker/Dockerfile).

    Status: command construction is unit-tested; a live container run was NOT tested on the
    development machine (Docker was not installed).
    """

    name = "docker"

    def __init__(self, image: str, docker_bin: str = "docker"):
        self.image, self.docker_bin = image, docker_bin

    def available(self) -> bool:
        return shutil.which(self.docker_bin) is not None

    def build_command(self, job: WorkerJob, container_name: str) -> list[str]:
        cmd = [
            self.docker_bin, "run", "--rm", "--name", container_name,
            "--network", "none",  # generated code gets no network
            "--memory", f"{job.limits.memory_mb}m", "--cpus", "2", "--pids-limit", "512",
            "--read-only", "--tmpfs", "/tmp:rw,size=512m",
            "--cap-drop", "ALL", "--security-opt", "no-new-privileges",
            "-v", f"{job.project_dir}:/workspace/project:ro",  # code + data are read-only
            "-v", f"{job.run_dir}:/workspace/run:rw",  # the only writable location
            "-v", f"{PLATFORM_SRC}:/opt/research_agent:ro",
            "-e", "PYTHONPATH=/opt/research_agent", "-e", "HOME=/tmp", "-e", "PYTHONDONTWRITEBYTECODE=1", "-e", "PYTHONHASHSEED=0",
            "-w", "/workspace/run",
        ]  # fmt: skip
        if job.limits.gpu:
            cmd += ["--gpus", "all"]
        return cmd + [
            self.image,
            "python",
            "-m",
            "research_agent.execution.worker",
            "--project",
            "/workspace/project",
            "--run",
            "/workspace/run",
        ]

    def run(self, job: WorkerJob, should_cancel=lambda: False) -> ExecResult:
        if not self.available():
            raise RuntimeError(
                "Docker executor selected but the `docker` binary was not found. Install Docker or set execution.executor: local"
            )
        name = f"ra-{job.run_dir.parent.name}-{job.run_dir.name}-{os.getpid()}"
        env = {k: os.environ[k] for k in ("PATH", "HOME", "DOCKER_HOST") if k in os.environ}
        kill = lambda: subprocess.run([self.docker_bin, "kill", name], capture_output=True)  # noqa: E731
        return _supervise(
            self.build_command(job, name),
            job.run_dir,
            job.run_dir / "stdout.log",
            env,
            ResourceLimits(timeout_s=job.limits.timeout_s),
            should_cancel,
            kill,
        )


class InProcessExecutor(Executor):
    name = "inprocess"

    def run(self, job: WorkerJob, should_cancel=lambda: False) -> ExecResult:
        from . import worker

        if should_cancel():
            return ExecResult(returncode=-9, cancelled=True)
        start, cpu0 = time.monotonic(), time.process_time()
        code = worker.run(job.project_dir, job.run_dir)
        (job.run_dir / "stdout.log").touch()
        return ExecResult(returncode=code, wall_s=time.monotonic() - start, cpu_s=time.process_time() - cpu0)


def build_executor(kind: str, docker_image: str, python: str = "") -> Executor:
    if kind == "docker":
        return DockerExecutor(docker_image)
    if kind == "inprocess":
        return InProcessExecutor()
    return LocalExecutor(python or sys.executable)
