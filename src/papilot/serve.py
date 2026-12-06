"""Start the API over HTTPS.

    python -m papilot.serve                    # https://localhost:8000  (API + chat page only;
                                               #  `python -m papilot` also starts the Streamlit UI)
    python -m papilot.serve --host 0.0.0.0     # reachable from the LAN (see TLS_HOSTS)
    python -m papilot.serve --http             # plain HTTP: local debugging only

Creates the local certificate on first start (see ``papilot.tls``). The public
port is held by ``papilot.gateway``: TLS is relayed to the application, plain
``http://`` gets a page with the CA download and a link to HTTPS - never the
application.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib

import uvicorn

from papilot import gateway, tls

NAME = "PersonalAgentPilot API"


async def _serve_https(host: str, port: int) -> None:
    files = tls.ensure_cert()
    backend_port = gateway.free_port()
    server = uvicorn.Server(
        uvicorn.Config(
            "papilot.api:app",
            host="127.0.0.1",  # only the gateway talks to it
            port=backend_port,
            ssl_certfile=str(files.cert),
            ssl_keyfile=str(files.key),
            log_level="warning",  # its "running on <internal port>" line would mislead
        )
    )
    try:
        front = await gateway.start(host, port, backend_port, files.ca, NAME)
    except OSError as exc:
        raise SystemExit(gateway.port_busy_message(port, exc)) from None
    print(gateway.banner(NAME, port, files.ca), flush=True)
    try:
        await server.serve()  # returns on Ctrl+C / SIGTERM
    finally:
        front.close()


def run_https(host: str, port: int) -> None:
    """Serve the API over HTTPS until Ctrl+C / SIGTERM."""
    with contextlib.suppress(KeyboardInterrupt):
        asyncio.run(_serve_https(host, port))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--host", default="127.0.0.1", help="0.0.0.0 to accept LAN clients")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--http", action="store_true", help="no TLS (local debugging only)")
    args = parser.parse_args()

    if args.http:
        uvicorn.run("papilot.api:app", host=args.host, port=args.port)
        return
    run_https(args.host, args.port)


if __name__ == "__main__":
    main()
