"""Start the chat UI over HTTPS, with the certificate the API created.

    python scripts/run_ui.py                  # https://localhost:8501
    python scripts/run_ui.py --host 0.0.0.0   # reachable from the LAN
    python scripts/run_ui.py --http           # plain HTTP: local debugging only

Start the API first (``python -m papilot.serve``): it creates the certificate.
As for the API, plain ``http://`` on the port only shows the "use HTTPS" page.
"""

from __future__ import annotations

import argparse
import asyncio
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

from papilot import gateway

ROOT = Path(os.environ.get("PAPILOT_HOME") or Path(__file__).resolve().parents[1])
CERTS = Path(os.environ.get("CERTS_DIR") or ROOT / "storage" / "certs")
NAME = "PersonalAgentPilot UI"


def streamlit_command(host: str, port: int, *tls_args: str) -> list[str]:
    return [
        sys.executable, "-m", "streamlit", "run", str(ROOT / "ui" / "app.py"),
        f"--server.address={host}", f"--server.port={port}",
        "--server.headless=true", "--browser.gatherUsageStats=false", *tls_args,
    ]  # fmt: skip


async def _front(host: str, port: int, backend_port: int, ca: Path, ui: subprocess.Popen) -> int:
    try:
        front = await gateway.start(host, port, backend_port, ca, NAME)
    except OSError as exc:
        ui.terminate()
        raise SystemExit(gateway.port_busy_message(port, exc)) from None
    print(gateway.banner(NAME, port, ca, ca_scheme="http"), flush=True)
    try:
        while ui.poll() is None:  # until streamlit exits
            await asyncio.sleep(0.5)
    finally:
        front.close()
    return ui.returncode


def _raise_interrupt(*_: object) -> None:
    raise KeyboardInterrupt


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--host", default="127.0.0.1", help="0.0.0.0 to accept LAN clients")
    parser.add_argument("--port", type=int, default=8501)
    parser.add_argument("--http", action="store_true", help="no TLS (local debugging only)")
    parser.add_argument("--wait", type=int, default=0, help="seconds to wait for the certificate")
    args = parser.parse_args()

    if args.http:
        return subprocess.call(streamlit_command(args.host, args.port))

    cert, key, ca = CERTS / "cert.pem", CERTS / "key.pem", CERTS / "ca.pem"
    deadline = time.monotonic() + args.wait
    while not ca.exists():  # ca.pem is written last
        if time.monotonic() >= deadline:
            print(
                f"No certificate in {CERTS}.\n"
                "Start the API first, in another window:  python -m papilot.serve"
            )
            return 1
        time.sleep(2)

    backend_port = gateway.free_port()
    ui = subprocess.Popen(
        streamlit_command(
            "127.0.0.1",  # only the gateway talks to it
            backend_port,
            f"--server.sslCertFile={cert}",
            f"--server.sslKeyFile={key}",
        ),
        stdout=subprocess.DEVNULL,  # its "open http://...:<internal port>" lines would mislead
    )
    signal.signal(signal.SIGTERM, _raise_interrupt)  # `docker stop`
    try:
        return asyncio.run(_front(args.host, args.port, backend_port, ca, ui))
    except KeyboardInterrupt:
        return 0
    finally:
        if ui.poll() is None:
            ui.terminate()
            try:
                ui.wait(timeout=10)
            except subprocess.TimeoutExpired:
                ui.kill()


if __name__ == "__main__":
    sys.exit(main())
