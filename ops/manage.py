"""Local Windows launch adapter; Docker Compose runs services, Uvicorn/Celery run Python.

Uses subprocess and psutil without changing Windows PowerShell signing policy.
"""

import json
import os
import subprocess
import sys
import time
from contextlib import suppress

import httpx
import psutil
from dotenv import dotenv_values

from goavisa.settings import ROOT

COMPOSE = [
    "docker",
    "compose",
    "-f",
    "compose.yaml",
    "-f",
    "compose.observability.yaml",
    "-f",
    "compose.gateway.yaml",
]

if os.environ.get("GOAVISA_GATEWAY_LAN_IP", dotenv_values(ROOT / ".env").get("GOAVISA_GATEWAY_LAN_IP")):
    COMPOSE.extend(["-f", "compose.gateway.lan.yaml"])


def processes():
    result = []
    for process in psutil.process_iter(["pid", "cmdline"]):
        args = process.info["cmdline"] or []
        line = " ".join(args).lower()
        if str(ROOT).lower() in line and (
            "goavisa.jobs:celery_app" in args or ("-m" in args and "goavisa" in args)
        ):
            result.append(process)
    return result


def main():
    command = sys.argv[1] if len(sys.argv) > 1 else "status"
    if command == "restart-api":
        owned = [process for process in processes() if "goavisa" in process.cmdline()]
        for process in owned:
            with suppress(psutil.NoSuchProcess):
                process.terminate()
        psutil.wait_procs(owned, timeout=10)
        command = "start"
    if command == "stop":
        owned = processes()
        for process in owned:
            with suppress(psutil.NoSuchProcess):
                process.terminate()
        psutil.wait_procs(owned, timeout=10)
        print("Project API and worker stopped. Containers and previous backend preserved.")
        return
    if command == "start":
        subprocess.run([*COMPOSE, "up", "-d", "--wait"], cwd=ROOT, check=True)
        subprocess.run([sys.executable, "-m", "alembic", "upgrade", "head"], cwd=ROOT, check=True)
        commands = {
            "api": ["-m", "goavisa"],
            "worker": [
                "-X",
                "faulthandler",
                "-m",
                "celery",
                "-A",
                "goavisa.jobs:celery_app",
                "worker",
                "--pool=solo",
                "--concurrency=1",
                "--loglevel=INFO",
                "--statedb=storage/worker.state",
            ],
        }
        existing = [p.cmdline() for p in processes()]
        for name, args in commands.items():
            marker = "goavisa" if name == "api" else "goavisa.jobs:celery_app"
            if any(marker in command for command in existing):
                continue
            with (
                (ROOT / f"storage/{name}.stdout.log").open("ab") as out,
                (ROOT / f"storage/{name}.stderr.log").open("ab") as error,
            ):
                subprocess.Popen(
                    [str(ROOT / ".venv/Scripts/python.exe"), *args],
                    cwd=ROOT,
                    stdout=out,
                    stderr=error,
                    stdin=subprocess.DEVNULL,
                    creationflags=subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0,
                )
        for _ in range(45):
            try:
                response = httpx.get("http://127.0.0.1:8004/health", timeout=2)
                response.raise_for_status()
                break
            except httpx.HTTPError:
                time.sleep(1)
        else:
            raise RuntimeError("API startup failed: inspect storage/api.stderr.log")
    elif command != "status":
        raise SystemExit("Usage: uv run --no-sync python ops/manage.py start|stop|status")
    response = httpx.get("http://127.0.0.1:8004/health", timeout=5)
    print(json.dumps({"api": response.json(), "processes": [p.pid for p in processes()]}))


if __name__ == "__main__":
    main()
