"""Capture genuine screenshots of the TMDB web app for its GitHub README."""
import argparse
import json
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "screenshots"


def find_port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def wait_server(url, process, timeout=75):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError("The temporary server exited. Check the log below.")
        try:
            with urllib.request.urlopen(url + "/api/ping", timeout=2) as response:
                if json.load(response).get("status") == "ok":
                    return
        except (OSError, ValueError):
            time.sleep(.5)
    raise RuntimeError("The web server did not become ready.")


def check_health(url):
    try:
        with urllib.request.urlopen(url + "/api/health", timeout=90) as response:
            health = json.load(response)
        if health.get("status") != "ready":
            raise RuntimeError(str(health))
    except Exception as exc:
        raise RuntimeError(
            "The model or language data is unavailable. Install requirements.txt "
            "and run python -m tmdb.preprocessing before capturing."
        ) from exc


def capture(url, destination, channel):
    from playwright.sync_api import sync_playwright
    with sync_playwright() as playwright:
        args = {"headless": True}
        if channel:
            args["channel"] = channel
        browser = playwright.chromium.launch(**args)
        try:
            page = browser.new_page(
                viewport={"width": 1440, "height": 1080},
                device_scale_factor=1,
                reduced_motion="reduce",
            )
            page.goto(url, wait_until="domcontentloaded")
            page.wait_for_function(
                "document.querySelector('#stat-movies').textContent.includes('4,803')",
                timeout=90_000,
            )
            page.wait_for_function(
                "document.querySelector('#status-text').textContent === 'Model ready'",
                timeout=90_000,
            )
            page.screenshot(path=str(destination / "overview.png"), animations="disabled",
                            full_page=True)
            print("1/4 Overview captured.", flush=True)

            page.locator("[data-page=predict]").click()
            page.locator("[data-example=sci-fi]").click()
            page.locator("#predict-btn").click()
            page.locator("#predict-result").wait_for(state="visible", timeout=90_000)
            page.screenshot(path=str(destination / "genre-prediction.png"),
                            animations="disabled")
            print("2/4 Genre prediction captured.", flush=True)

            page.locator("[data-page=discover]").click()
            page.locator("#movie-search").fill("Interstellar")
            page.locator("#search-results .search-option").filter(
                has_text="Interstellar"
            ).first.click(timeout=90_000)
            page.locator("#result-count").select_option("5")
            page.locator("#recommend-btn").click()
            print("Computing recommendations (first request can take a moment)...", flush=True)
            page.wait_for_function(
                "document.querySelectorAll('#recommend-results .recommend-card').length === 5",
                timeout=300_000,
            )
            page.screenshot(path=str(destination / "movie-discovery.png"),
                            animations="disabled", full_page=True)
            print("3/4 Movie discovery captured.", flush=True)

            page.locator("[data-page=evaluate]").click()
            page.wait_for_function(
                "document.querySelectorAll('#evaluation-metrics .metric').length === 6"
                " && document.querySelectorAll('#evaluation-table tbody tr').length === 20",
                timeout=90_000,
            )
            page.screenshot(path=str(destination / "model-evaluation.png"),
                            animations="disabled")
            print("4/4 Model evaluation captured.", flush=True)
        finally:
            browser.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--channel", choices=["chrome", "msedge"],
                        help="Use installed Chrome or Edge instead of bundled Chromium.")
    args = parser.parse_args()
    if not (ROOT / "tmdb" / "web.py").is_file():
        parser.error("Copy this script into the docs folder of the extracted TMDB project.")
    try:
        import playwright.sync_api  # noqa: F401
    except ImportError:
        parser.error("Run python -m pip install playwright first.")
    with tempfile.TemporaryDirectory(prefix="tmdb-readme-") as workdir:
        tmp = Path(workdir)
        port = find_port()
        url = f"http://127.0.0.1:{port}"
        log_path = tmp / "server.log"
        with log_path.open("wb") as log:
            process = subprocess.Popen(
                [sys.executable, "-m", "tmdb.web", "--port", str(port)],
                cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
            )
            try:
                wait_server(url, process)
                check_health(url)
                capture(url, tmp, args.channel)
                OUT.mkdir(parents=True, exist_ok=True)
                for name in ("overview", "genre-prediction", "movie-discovery", "model-evaluation"):
                    shutil.copyfile(tmp / f"{name}.png", OUT / f"{name}.png")
            except Exception:
                log.flush()
                print(log_path.read_text(encoding="utf-8", errors="replace")[-4000:], file=sys.stderr)
                raise
            finally:
                if process.poll() is None:
                    process.terminate()
                    try:
                        process.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        process.wait()
    print(f"All four README screenshots saved to {OUT}")


if __name__ == "__main__":
    main()
