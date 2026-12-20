"""Capture the actual TMDB Movie Intelligence interface for the GitHub README."""
import argparse
import json
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "screenshots"
LOGS = ROOT / "logs" / "readme_capture"
NAMES = ("overview", "genre-prediction", "movie-discovery", "model-evaluation")
# Only talk to the local application, even on machines with system proxies.
OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def free_port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def get_json(base, path, timeout=45):
    try:
        with OPENER.open(base + path, timeout=timeout) as response:
            return json.load(response)
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")[:600]
        raise RuntimeError(f"{path} returned HTTP {exc.code}: {body}") from exc
    except (OSError, ValueError) as exc:
        raise RuntimeError(f"Unable to read {path}: {exc}") from exc


def wait_server(base, process=None, timeout=90):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if process is not None and process.poll() is not None:
            raise RuntimeError(f"Server exited with code {process.returncode}.")
        try:
            if get_json(base, "/api/ping", timeout=2).get("status") == "ok":
                return
        except RuntimeError:
            time.sleep(.5)
    raise RuntimeError("The server did not become ready.")


def check_backend(base):
    health = get_json(base, "/api/health", timeout=90)
    if health.get("status") != "ready":
        raise RuntimeError(f"Model not ready: {health}. Run python -m tmdb.preprocessing.")
    data = get_json(base, "/api/dashboard", timeout=90)
    count = data.get("movie_count")
    if not isinstance(count, int) or count <= 0:
        raise RuntimeError(f"Dashboard returned an invalid movie count: {count!r}")
    print(f"Backend ready: {count:,} movies, {health.get('genres')} genres.", flush=True)
    return data


def capture(base, args):
    from playwright.sync_api import sync_playwright

    OUT.mkdir(parents=True, exist_ok=True)
    LOGS.mkdir(parents=True, exist_ok=True)
    messages = []
    done = []
    stage = "browser startup"

    def log(message):
        messages.append(str(message))
        print(message, flush=True)

    def save(page, name, full_page=False):
        target = OUT / (name + ".png")
        page.evaluate("window.scrollTo(0, 0)")
        page.screenshot(path=str(target), full_page=full_page, animations="disabled",
                        timeout=90_000)
        done.append(name)
        log(f"{len(done)}/4 Saved {target.name}")

    def matches(response, endpoint, method="GET", query=None):
        parsed = urlsplit(response.url)
        return (parsed.path == endpoint and response.request.method == method
                and (query is None or all(parse_qs(parsed.query).get(k) == [v]
                                          for k, v in query.items())))

    def require_response(response):
        if not response.ok:
            raise RuntimeError(
                f"{response.request.method} {response.url} returned "
                f"HTTP {response.status}: {response.text()[:600]}"
            )
        return response.json()

    with sync_playwright() as p:
        options = {
            "headless": not (args.headed or args.manual),
            "args": ["--no-proxy-server"],
        }
        if args.channel:
            options["channel"] = args.channel
        browser = p.chromium.launch(**options)
        page = None
        try:
            page = browser.new_page(viewport={"width": 1440, "height": 1080},
                                    device_scale_factor=1, reduced_motion="reduce")
            page.set_default_timeout(60_000)
            page.on("pageerror", lambda error: log(f"JavaScript error: {error}"))
            page.on("console", lambda msg: log(f"Browser console: {msg.text}")
                    if msg.type == "error" else None)
            page.on("requestfailed", lambda req: log(f"Failed request: {req.url}: {req.failure}"))
            page.on("response", lambda res: log(f"HTTP {res.status}: {res.url}")
                    if res.status >= 400 else None)

            stage = "loading overview"
            result = page.goto(base + "/#overview", wait_until="load", timeout=90_000)
            if result is None or not result.ok:
                raise RuntimeError("The dashboard page could not be loaded.")
            log(f"Page opened: {page.title()}")

            if args.manual:
                for name, label in zip(NAMES, (
                    "Overview", "Genre prediction (run a sample prediction)",
                    "Movie discovery (search and recommend Interstellar)",
                    "Model evaluation",
                )):
                    stage = label
                    input(f"Open {label} in the browser. Press Enter here to capture: ")
                    save(page, name, full_page=name in ("overview", "movie-discovery"))
                return

            # Wait for rendered data, not an exact count, translated text, or comma format.
            page.locator("#stat-movies").wait_for(state="visible", timeout=30_000)
            page.wait_for_function(
                """() => {
                    const count = document.querySelector('#stat-movies');
                    const chart = document.querySelector('#genre-chart');
                    return count && chart &&
                        /[0-9]/.test(count.textContent || '') &&
                        !!chart.querySelector('.bar-row');
                }""", timeout=45_000,
            )
            page.locator("#popular-grid .movie-card").first.wait_for(
                state="visible", timeout=30_000)
            save(page, "overview", full_page=True)

            stage = "genre prediction"
            page.locator("[data-page=predict]").click()
            page.locator("[data-example=sci-fi]").click()
            with page.expect_response(lambda r: matches(r, "/api/predict", "POST"),
                                      timeout=90_000) as pending:
                page.locator("#predict-btn").click()
            require_response(pending.value)
            page.locator("#predict-result").wait_for(state="visible", timeout=20_000)
            page.locator("#prediction-table tbody tr").first.wait_for(
                state="attached", timeout=20_000)
            save(page, "genre-prediction")

            stage = "movie search"
            page.locator("[data-page=discover]").click()
            with page.expect_response(
                lambda r: matches(r, "/api/search", query={"q": "Interstellar"}),
                timeout=60_000,
            ) as pending:
                page.locator("#movie-search").fill("Interstellar")
            search = require_response(pending.value)
            if not search:
                raise RuntimeError("Interstellar was not found in the movie catalog.")
            page.locator("#search-results .search-option").filter(
                has_text="Interstellar").first.click(timeout=30_000)
            page.locator("#result-count").select_option("5")

            stage = "movie recommendation"
            log("Computing recommendations. The first request can take several minutes.")
            with page.expect_response(lambda r: matches(r, "/api/recommend", "POST"),
                                      timeout=300_000) as pending:
                page.locator("#recommend-btn").click()
            recommendations = require_response(pending.value)
            if not recommendations.get("results"):
                raise RuntimeError("The recommender returned no results.")
            page.locator("#recommend-results .recommend-card").first.wait_for(
                state="visible", timeout=30_000)
            save(page, "movie-discovery", full_page=True)

            stage = "model evaluation"
            with page.expect_response(lambda r: matches(r, "/api/evaluation"),
                                      timeout=60_000) as pending:
                page.locator("[data-page=evaluate]").click()
            require_response(pending.value)
            page.locator("#evaluation-metrics .metric").first.wait_for(
                state="visible", timeout=30_000)
            page.locator("#evaluation-table tbody tr").first.wait_for(
                state="attached", timeout=30_000)
            save(page, "model-evaluation")

        except Exception as exc:
            log(f"Capture stopped during {stage}: {exc}")
            if page is not None and not page.is_closed():
                try:
                    log(f"Current page: {page.url}")
                    for selector in ("#stat-movies", "#status-text", "#genre-chart",
                                     "#predict-error", "#recommend-error", "#evaluation-chart"):
                        locator = page.locator(selector)
                        if locator.count():
                            log(f"{selector}: {locator.inner_text(timeout=1000)[:350]}")
                    page.screenshot(path=str(LOGS / "failure.png"), timeout=10_000)
                    (LOGS / "failure.html").write_text(page.content(), encoding="utf-8")
                except Exception as diagnostic_error:
                    log(f"Could not save browser diagnostics: {diagnostic_error}")
            (LOGS / "browser.log").write_text("\n".join(messages), encoding="utf-8")
            raise RuntimeError(
                f"{len(done)}/4 captures completed. See {LOGS / 'browser.log'}. "
                "You can retry with --channel chrome --headed or use --manual."
            ) from exc
        finally:
            browser.close()
            (LOGS / "browser.log").write_text("\n".join(messages), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--channel", choices=("chrome", "msedge"),
                        help="Use installed Chrome/Edge instead of Playwright Chromium.")
    parser.add_argument("--headed", action="store_true", help="Show browser window.")
    parser.add_argument("--manual", action="store_true",
                        help="Navigate the real app yourself and press Enter for each capture.")
    parser.add_argument("--url", help="Use an already running localhost app, e.g. http://127.0.0.1:8502.")
    args = parser.parse_args()
    if not (ROOT / "tmdb" / "web.py").is_file():
        parser.error("Place this script in the docs folder of the TMDB project.")
    try:
        import playwright.sync_api  # noqa: F401
    except ImportError:
        parser.error("Install Playwright: python -m pip install playwright")
    LOGS.mkdir(parents=True, exist_ok=True)
    process = None
    with (LOGS / "server.log").open("wb") as log_file:
        try:
            if args.url:
                parsed = urlsplit(args.url)
                if parsed.scheme != "http" or parsed.hostname not in ("localhost", "127.0.0.1"):
                    parser.error("--url must be an HTTP localhost address.")
                base = f"{parsed.scheme}://{parsed.netloc}"
            else:
                port = free_port()
                base = f"http://127.0.0.1:{port}"
                process = subprocess.Popen(
                    [sys.executable, "-m", "tmdb.web", "--port", str(port)],
                    cwd=ROOT, stdout=log_file, stderr=subprocess.STDOUT,
                )
            print(f"Checking app at {base}", flush=True)
            wait_server(base, process)
            check_backend(base)
            capture(base, args)
        except Exception as exc:
            log_file.flush()
            print(f"\n{exc}\nServer log: {LOGS / 'server.log'}", file=sys.stderr)
            sys.exit(1)
        finally:
            if process is not None and process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
    print(f"All four README screenshots saved in {OUT}")


if __name__ == "__main__":
    main()
