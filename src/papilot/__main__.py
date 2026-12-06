"""Start everything with one command.

    python -m papilot                     # API + chat page + API page + Streamlit UI
    python -m papilot --no-browser        # do not open the chat page in the browser
    python -m papilot --host 0.0.0.0      # reachable from the LAN (see TLS_HOSTS)

What comes up (all HTTPS, one certificate):

    https://localhost:8000/          chat page: sign in, ask, My files, Users
    https://localhost:8000/openapi   the API, interactive
    https://localhost:8501           Streamlit UI: the flow behind every answer

`python -m papilot.serve` starts the API alone; `python scripts/run_ui.py` the Streamlit
UI alone. Docker Compose starts all of it too (`docker compose up -d`).
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import threading
import webbrowser

from papilot import serve, tls
from papilot.config import PROJECT_ROOT


def main() -> int:
    parser = argparse.ArgumentParser(prog="papilot", description=__doc__.splitlines()[0])
    parser.add_argument("--host", default="127.0.0.1", help="0.0.0.0 to accept LAN clients")
    parser.add_argument("--port", type=int, default=8000, help="API and chat page")
    parser.add_argument("--ui-port", type=int, default=8501, help="Streamlit UI")
    parser.add_argument("--no-ui", action="store_true", help="do not start the Streamlit UI")
    parser.add_argument("--no-browser", action="store_true", help="do not open the chat page")
    args = parser.parse_args()

    tls.ensure_cert()  # before the UI starts: it serves with the same certificate
    ui = None
    if not args.no_ui:
        command = [sys.executable, str(PROJECT_ROOT / "scripts" / "run_ui.py")]
        # the UI is a client of the API started below - also when --port is not the default
        env = {"API_BASE_URL": f"https://localhost:{args.port}", **os.environ}
        ui = subprocess.Popen([*command, "--host", args.host, "--port", str(args.ui_port)], env=env)

    print(
        f"\nStarting PersonalAgentPilot - everything with one command:\n"
        f"  chat page     https://localhost:{args.port}/\n"
        f"  API page      https://localhost:{args.port}/openapi\n"
        + ("" if args.no_ui else f"  Streamlit UI  https://localhost:{args.ui_port}\n")
        + "Stop everything: Ctrl+C in this window.\n",
        flush=True,
    )
    if not args.no_browser and args.host in ("127.0.0.1", "localhost"):
        # a few seconds later, so the server is listening when the page loads
        timer = threading.Timer(6, webbrowser.open, [f"https://localhost:{args.port}/"])
        timer.daemon = True
        timer.start()
    try:
        serve.run_https(args.host, args.port)  # blocks until Ctrl+C
    finally:
        if ui is not None and ui.poll() is None:
            ui.terminate()
            try:
                ui.wait(timeout=10)
            except subprocess.TimeoutExpired:
                ui.kill()
    return 0


if __name__ == "__main__":
    sys.exit(main())
