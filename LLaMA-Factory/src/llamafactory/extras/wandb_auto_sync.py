# Copyright 2025 the LlamaFactory team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

import argparse
import datetime as _dt
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path


DEFAULT_WANDB_DIR = Path("/workspace/users/luozihuan/data/ms/wandb")
DEFAULT_PROJECT = "MINT-CoT"
DEFAULT_PROXY = "http://127.0.0.1:17890"
DEFAULT_INTERVAL_SECONDS = 300
DEFAULT_CONNECT_TIMEOUT_SECONDS = 10
DEFAULT_SYNC_TIMEOUT_SECONDS = 1800


def _wandb_dir() -> Path:
    return Path(os.getenv("WANDB_DIR", str(DEFAULT_WANDB_DIR))).expanduser().resolve()


def _project() -> str:
    return os.getenv("WANDB_PROJECT", DEFAULT_PROJECT)


def _log_path() -> Path:
    return _wandb_dir() / "auto_sync.log"


def _log(message: str) -> None:
    path = _log_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    timestamp = _dt.datetime.utcnow().strftime("%Y-%m-%dT%H:%M:%SZ")
    with path.open("a", encoding="utf-8") as f:
        f.write(f"[{timestamp}] {message}\n")


def _pid_is_running(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def _acquire_singleton_lock() -> bool:
    pid_path = _wandb_dir() / "auto_sync.pid"
    pid_path.parent.mkdir(parents=True, exist_ok=True)
    if pid_path.exists():
        try:
            old_pid = int(pid_path.read_text(encoding="utf-8").strip())
        except ValueError:
            old_pid = -1
        if old_pid > 0 and _pid_is_running(old_pid):
            _log(f"auto sync daemon already running with pid={old_pid}")
            return False

    pid_path.write_text(str(os.getpid()), encoding="utf-8")
    return True


def _configure_network_env() -> dict:
    env = os.environ.copy()
    env.setdefault("WANDB_PROJECT", DEFAULT_PROJECT)
    env.setdefault("WANDB_DIR", str(DEFAULT_WANDB_DIR))
    env.setdefault("HTTP_PROXY", DEFAULT_PROXY)
    env.setdefault("HTTPS_PROXY", DEFAULT_PROXY)
    env.setdefault("http_proxy", DEFAULT_PROXY)
    env.setdefault("https_proxy", DEFAULT_PROXY)
    env.setdefault("NO_PROXY", "localhost,127.0.0.1,::1")
    env.setdefault("no_proxy", "localhost,127.0.0.1,::1")
    env.pop("WANDB_MODE", None)
    env.pop("WANDB_DISABLED", None)
    return env


def _has_wandb_credentials(env: dict) -> bool:
    if env.get("WANDB_API_KEY"):
        return True

    netrc_path = Path.home() / ".netrc"
    if not netrc_path.exists():
        return False

    try:
        netrc_text = netrc_path.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return False

    return "api.wandb.ai" in netrc_text or "wandb.ai" in netrc_text


def _api_is_reachable(env: dict) -> bool:
    opener = urllib.request.build_opener(urllib.request.ProxyHandler())
    request = urllib.request.Request("https://api.wandb.ai", method="HEAD")
    old_env = os.environ.copy()
    try:
        os.environ.clear()
        os.environ.update(env)
        try:
            opener.open(request, timeout=DEFAULT_CONNECT_TIMEOUT_SECONDS).close()
            return True
        except urllib.error.HTTPError:
            # HTTP 404/401/403 still proves the proxy and TLS path reached W&B.
            return True
        except Exception as exc:
            _log(f"wandb api unreachable: {exc}")
            return False
    finally:
        os.environ.clear()
        os.environ.update(old_env)


def _wandb_cli() -> str:
    candidate = Path(sys.executable).with_name("wandb")
    if candidate.exists():
        return str(candidate)
    return "wandb"


def _sync_once() -> int:
    wandb_dir = _wandb_dir()
    wandb_dir.mkdir(parents=True, exist_ok=True)
    env = _configure_network_env()

    if not _has_wandb_credentials(env):
        _log("wandb credentials missing; run `wandb login` or set WANDB_API_KEY, waiting")
        return 0

    if not _api_is_reachable(env):
        return 0

    cmd = [
        _wandb_cli(),
        "sync",
        "--sync-all",
        "--include-offline",
        "--include-online",
        "--project",
        _project(),
    ]
    cwd = wandb_dir
    _log("running: " + " ".join(cmd) + f" cwd={cwd}")

    try:
        completed = subprocess.run(
            cmd,
            cwd=str(cwd),
            env=env,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            timeout=DEFAULT_SYNC_TIMEOUT_SECONDS,
        )
    except subprocess.TimeoutExpired:
        _log("wandb sync timed out; will retry")
        return 124
    except Exception as exc:
        _log(f"failed to run wandb sync: {exc}")
        return 1

    output = (completed.stdout or "").strip()
    if output:
        _log(output[-4000:])
    _log(f"wandb sync exited with code {completed.returncode}")
    return completed.returncode


def main() -> int:
    parser = argparse.ArgumentParser(description="Periodically sync local W&B runs when network is available.")
    parser.add_argument("--once", action="store_true", help="Run one sync attempt and exit.")
    parser.add_argument(
        "--interval-seconds",
        type=int,
        default=int(os.getenv("WANDB_SYNC_INTERVAL_SECONDS", DEFAULT_INTERVAL_SECONDS)),
    )
    args = parser.parse_args()

    if not args.once and not _acquire_singleton_lock():
        return 0

    _log(
        "wandb auto sync started "
        f"pid={os.getpid()} project={_project()} wandb_dir={_wandb_dir()} interval={args.interval_seconds}s"
    )

    while True:
        _sync_once()
        if args.once:
            return 0
        time.sleep(max(args.interval_seconds, 30))


if __name__ == "__main__":
    raise SystemExit(main())
