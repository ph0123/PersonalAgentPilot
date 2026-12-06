"""One public port that refuses plain HTTP politely.

A TLS server cannot answer a browser that typed ``http://``: the browser just
shows "invalid response". This small front listens on the public port and
looks at the first byte of every connection:

* ``0x16`` - a TLS handshake: the bytes are relayed untouched to the real
  HTTPS server on a loopback-only port. The gateway never sees plaintext and
  holds no key.
* anything else - plain HTTP: it is **not** forwarded. The visitor gets a
  small page that says why, with two buttons: download the local certificate
  authority (``/ca.crt``) and continue over HTTPS. Nothing else is served
  over HTTP, so no password or token can travel unencrypted.

Trade-off: the real server sees every client as 127.0.0.1, so login
throttling works per username rather than per address + username.
"""

from __future__ import annotations

import asyncio
import contextlib
import html
import re
import socket
from collections.abc import Awaitable, Callable
from pathlib import Path

from cryptography import x509
from cryptography.hazmat.primitives import hashes

TLS_HANDSHAKE = 0x16
CA_PATH = "/ca.crt"
CA_FILENAME = "papilot-local-ca.crt"
_SAFE_HOST = re.compile(r"^[A-Za-z0-9.\-:\[\]]{1,255}$")

PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>HTTPS required - {name}</title>
<style>
 body{{font-family:system-ui,Segoe UI,sans-serif;background:#f4f6f9;color:#1c2430;margin:0;
      padding:24px 16px}}
 main{{max-width:620px;margin:6vh auto;background:#fff;border:1px solid #d9dee6;border-radius:12px;
      padding:28px}}
 h1{{font-size:1.35rem;margin:0 0 12px}} p,li{{line-height:1.55}} ol{{padding-left:20px}}
 .row{{display:flex;flex-wrap:wrap;gap:12px;margin:20px 0 8px}}
 a.btn{{display:inline-block;padding:11px 18px;border-radius:8px;text-decoration:none;
       font-weight:600;border:1px solid #1f5fbf}}
 a.go{{background:#1f5fbf;color:#fff}} a.ca{{background:#fff;color:#1f5fbf}}
 code{{background:#eef1f5;padding:1px 5px;border-radius:4px;word-break:break-all}}
 small{{color:#566070}}
 @media (prefers-color-scheme:dark){{body{{background:#12161c;color:#e6e9ee}}
  main{{background:#1b212a;border-color:#2e3743}} code{{background:#2a323d}}
  a.ca{{background:#1b212a;color:#8db8ff;border-color:#8db8ff}} small{{color:#a3adba}}}}
</style></head><body><main>
<h1>This service only answers over HTTPS</h1>
<p>You opened <code>http://</code>. Plain HTTP is blocked here, because passwords and answers
would cross the network unencrypted. Nothing was sent to {name}.</p>
<div class="row">
 <a class="btn go" id="go" href="{https_url}">Continue with HTTPS</a>
 <a class="btn ca" href="{ca_path}" download="{ca_file}">Download the CA certificate</a>
</div>
<p><b>Why the certificate?</b> The HTTPS certificate of this service is signed by a certificate
authority created on the server itself, so a browser warns about it until that authority is
trusted. To remove the warning (once per computer):</p>
<ol>
 <li>Click <i>Download the CA certificate</i> and open the file <code>{ca_file}</code>.</li>
 <li>Windows: <i>Install Certificate</i> &rarr; <i>Current User</i> &rarr; <i>Place all
  certificates in the following store</i> &rarr; <i>Trusted Root Certification Authorities</i>
  &rarr; finish, answer <i>Yes</i>. Chrome and Edge use this store.</li>
 <li>Restart the browser, then click <i>Continue with HTTPS</i>.</li>
</ol>
<p><small>Before trusting it, compare its SHA-256 fingerprint with the one the server printed
when it started:<br><code>{fingerprint}</code><br>
Without the certificate you can still continue: the browser shows a warning, the connection is
encrypted either way.</small></p>
</main>
<script>document.getElementById("go").href=location.href.replace(/^http:/,"https:");</script>
</body></html>
"""


def fingerprint(ca: Path) -> str:
    """SHA-256 fingerprint of the CA, in the AA:BB:... form certificate viewers show."""
    digest = x509.load_pem_x509_certificate(ca.read_bytes()).fingerprint(hashes.SHA256())
    return ":".join(f"{b:02X}" for b in digest)


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _response(status: str, content_type: str, body: bytes, extra: str = "") -> bytes:
    head = (
        f"HTTP/1.1 {status}\r\nContent-Type: {content_type}\r\n"
        f"Content-Length: {len(body)}\r\nConnection: close\r\n"
        "Cache-Control: no-store\r\nX-Content-Type-Options: nosniff\r\n"
        f"{extra}\r\n"
    )
    return head.encode("latin-1") + body


def plain_http_response(request: bytes, ca: Path, name: str, public_port: int) -> bytes:
    """What a visitor who used http:// gets. Never forwards anything to the application."""
    lines = request.split(b"\r\n")
    parts = lines[0].decode("latin-1", "replace").split(" ")
    path = parts[1] if len(parts) >= 2 else "/"
    host = f"localhost:{public_port}"
    for line in lines[1:]:
        key, _, value = line.decode("latin-1", "replace").partition(":")
        if key.strip().lower() == "host" and _SAFE_HOST.match(value.strip()):
            host = value.strip()
            break

    if path.split("?")[0] == CA_PATH:
        disposition = f'Content-Disposition: attachment; filename="{CA_FILENAME}"\r\n'
        return _response("200 OK", "application/x-x509-ca-cert", ca.read_bytes(), disposition)

    page = PAGE.format(
        name=html.escape(name),
        https_url=html.escape(f"https://{host}{path}", quote=True),
        ca_path=CA_PATH,
        ca_file=CA_FILENAME,
        fingerprint=fingerprint(ca),
    )
    # 426 Upgrade Required: the request was understood and refused because of the protocol.
    return _response(
        "426 Upgrade Required",
        "text/html; charset=utf-8",
        page.encode(),
        "Upgrade: TLS/1.2, HTTP/1.1\r\nConnection: Upgrade\r\n",
    )


async def _pipe(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
    try:
        while data := await reader.read(65536):
            writer.write(data)
            await writer.drain()
    except (ConnectionError, OSError):
        pass
    finally:
        with contextlib.suppress(ConnectionError, OSError):
            writer.close()


def handler(
    backend_port: int, ca: Path, name: str, public_port: int
) -> Callable[[asyncio.StreamReader, asyncio.StreamWriter], Awaitable[None]]:
    async def handle(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            first = await asyncio.wait_for(reader.read(8192), timeout=15)
            if not first:
                return
            if first[0] != TLS_HANDSHAKE:
                writer.write(plain_http_response(first, ca, name, public_port))
                await writer.drain()
                return
            up_reader, up_writer = await asyncio.open_connection("127.0.0.1", backend_port)
            up_writer.write(first)
            await asyncio.gather(_pipe(reader, up_writer), _pipe(up_reader, writer))
        except (TimeoutError, ConnectionError, OSError):
            pass
        finally:
            with contextlib.suppress(ConnectionError, OSError):
                writer.close()

    return handle


def _ignore_connection_resets(loop: asyncio.AbstractEventLoop, context: dict) -> None:
    """Keep the log free of a harmless Windows message.

    When a browser drops a connection abruptly, Windows' asyncio reports
    "ConnectionResetError: [WinError 10054]" from a transport's close callback. Nothing
    is wrong and nothing can be done about it: the connection is gone either way.
    """
    if isinstance(context.get("exception"), ConnectionResetError | ConnectionAbortedError):
        return
    loop.default_exception_handler(context)


async def start(
    host: str, public_port: int, backend_port: int, ca: Path, name: str
) -> asyncio.Server:
    asyncio.get_running_loop().set_exception_handler(_ignore_connection_resets)
    return await asyncio.start_server(
        handler(backend_port, ca, name, public_port), host, public_port
    )


def port_busy_message(port: int, exc: OSError) -> str:
    return (
        f"\nCannot start: port {port} is not available ({exc.strerror or exc}).\n"
        f"Most likely another copy of this service is still running - look for a window\n"
        f"running `python -m papilot.serve`, `scripts/run_ui.py`, `uvicorn ...` or\n"
        f"`streamlit run ...` and stop it with Ctrl+C.\n"
        f"Or use another port: --port {port + 1}"
        f"  (with `python -m papilot`: --port for the API, --ui-port for the Streamlit UI)\n"
    )


def banner(name: str, public_port: int, ca: Path, ca_scheme: str = "https") -> str:
    return (
        f"\n{name}: https://localhost:{public_port}   (Ctrl+C to stop)\n"
        f"  plain http:// on this port only shows a page with the CA download + HTTPS link\n"
        f"  CA certificate: {ca_scheme}://localhost:{public_port}{CA_PATH}\n"
        f"  CA SHA-256 fingerprint: {fingerprint(ca)}\n"
    )
