"""Local server lifecycle, crash logging and automatic recovery.

The launcher is deliberately standard-library-only. A failed application import,
native-library crash or silent server exit is therefore recorded by its parent.
"""
import argparse
from collections import deque
import json
import logging
from logging.handlers import RotatingFileHandler
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
from threading import Event, Thread
import time
from urllib.request import build_opener, ProxyHandler

ROOT = Path(__file__).resolve().parents[1]
LOG_PATH = ROOT / "logs" / "server.log"


def make_logger(path=LOG_PATH):
    path.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("tmdb.launcher")
    logger.setLevel(logging.INFO)
    logger.propagate = False
    for handler in logger.handlers[:]:
        logger.removeHandler(handler)
        handler.close()
    formatter = logging.Formatter("%(asctime)s | %(message)s", "%Y-%m-%d %H:%M:%S")
    for handler in (logging.StreamHandler(sys.stdout),
                    RotatingFileHandler(path, maxBytes=2_000_000, backupCount=3, encoding="utf-8")):
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    return logger


def port_is_busy(port):
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.settimeout(.5)
        return probe.connect_ex(("127.0.0.1", port)) == 0


def alive(port, pid):
    """Probe this exact child, not some other application on the same port."""
    try:
        opener = build_opener(ProxyHandler({}))
        with opener.open(f"http://127.0.0.1:{port}/api/ping", timeout=3) as response:
            data = json.load(response)
        return isinstance(data, dict) and data.get("status") == "ok" and data.get("pid") == pid
    except (OSError, ValueError, TimeoutError):
        return False


def worker_environment():
    env = os.environ.copy()
    # Bound native-library parallelism inside the worker on small laptops.
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        env[name] = "2"
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    return env


def start_worker(port):
    kwargs = {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP} if os.name == "nt" else {"start_new_session": True}
    return subprocess.Popen(
        [sys.executable, "-u", "-X", "faulthandler", "-m", "tmdb.web", "--port", str(port)],
        cwd=ROOT, env=worker_environment(), stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
        encoding="utf-8", errors="replace", bufsize=1, **kwargs)


def forward_output(process, logger):
    try:
        for line in process.stdout:
            logger.info("[server] %s", line.rstrip())
    except (ValueError, OSError):
        pass


def stop_worker(process):
    if process is None or process.poll() is not None:
        return
    try:
        if os.name == "nt":
            # The worker has its own process group, so an intentional Ctrl+C
            # reaches the launcher, which can stop the worker without a restart.
            process.send_signal(signal.CTRL_BREAK_EVENT)
        else:
            os.killpg(process.pid, signal.SIGTERM)
        process.wait(timeout=4)
        return
    except (OSError, subprocess.TimeoutExpired):
        pass
    if process.poll() is None:
        try:
            process.terminate()
        except OSError:
            pass
    try:
        process.wait(timeout=4)
    except subprocess.TimeoutExpired:
        try:
            process.kill()
        except OSError:
            pass
        process.wait()


def supervise(port, stop, logger, *, restart=True, startup_timeout=75, failure_timeout=60,
              restart_delay=2, probe_interval=5, worker_factory=start_worker, check_alive=alive):
    """Run one worker at a time; restart unexpected exits, including status 0.

    Five failures in two minutes trigger a circuit breaker rather than endless
    restart loops. A user-requested shutdown never restarts the server.
    """
    failures = deque()
    process = None
    reader = None
    try:
        while not stop.is_set():
            try:
                process = worker_factory(port)
            except OSError:
                logger.exception("Unable to start the server process.")
                return 1
            started = time.monotonic()
            last_alive = started
            next_probe = started
            ready = False
            logger.info("Server started (PID %s).", process.pid)
            reader = Thread(target=forward_output, args=(process, logger), daemon=True)
            reader.start()
            reason = "exited"
            while not stop.wait(.35):
                if process.poll() is not None:
                    break
                now = time.monotonic()
                if now < next_probe:
                    continue
                next_probe = now + probe_interval
                healthy = check_alive(port, process.pid)
                now = time.monotonic()
                if healthy:
                    last_alive = now
                    if not ready:
                        ready = True
                        logger.info("Dashboard ready: http://127.0.0.1:%d", port)
                elif (not ready and now - started > startup_timeout) or (ready and now - last_alive > failure_timeout):
                    reason = "not responding to the liveness check"
                    logger.warning("Server is %s; restarting it.", reason)
                    stop_worker(process)
                    break
            if stop.is_set():
                logger.info("Shutdown requested by user.")
                stop_worker(process)
                return 0
            code = process.wait()
            reader.join(timeout=2)
            if process.stdout:
                process.stdout.close()
            logger.warning("Server PID %d %s; exit code %d (0x%08X).", process.pid, reason, code, code & 0xffffffff)
            process = None
            reader = None
            if not restart:
                return code if code != 0 else 1
            now = time.monotonic()
            failures.append(now)
            while failures and now - failures[0] > 120:
                failures.popleft()
            if len(failures) >= 5:
                logger.error("Five unexpected exits within two minutes. Restart paused. Inspect logs/server.log before retrying.")
                return 1
            delay = min(15, restart_delay * 2 ** (len(failures)-1))
            logger.info("Reconnecting in %.1f seconds. Keep this window open.", delay)
            if stop.wait(delay):
                return 0
        return 0
    finally:
        stop_worker(process)
        if reader:
            reader.join(timeout=2)
        if process is not None and process.stdout:
            process.stdout.close()


def main(argv=None):
    parser = argparse.ArgumentParser(description="Launch TMDB Movie Intelligence with automatic server recovery.")
    parser.add_argument("--port", type=int, default=8502)
    parser.add_argument("--no-restart", action="store_true", help="Run once and report the exit status for debugging.")
    args = parser.parse_args(argv)
    if not 1 <= args.port <= 65535:
        parser.error("Port must be between 1 and 65535.")
    logger = make_logger()
    logger.info("TMDB Movie Intelligence | Python %s | %s", sys.version.split()[0], sys.executable)
    logger.info("Launcher PID %d | Log file: %s", os.getpid(), LOG_PATH)
    if port_is_busy(args.port):
        logger.error("Port %d is already in use. Stop the other local server or run python app.py --port 8503.", args.port)
        return 1
    stop = Event()
    def request_stop(_signum, _frame):
        stop.set()
    for signame in ("SIGINT", "SIGTERM", "SIGBREAK"):
        sig = getattr(signal, signame, None)
        if sig is not None:
            signal.signal(sig, request_stop)
    logger.info("Automatic recovery %s. Press Ctrl+C to stop intentionally.", "enabled" if not args.no_restart else "disabled")
    return supervise(args.port, stop, logger, restart=not args.no_restart)


if __name__ == "__main__":
    raise SystemExit(main())
