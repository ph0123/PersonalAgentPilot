"""The public port: TLS is relayed untouched, plain HTTP never reaches the application."""

import asyncio

from papilot import gateway, tls


def _get(path: str = "/", host: str = "localhost:8000") -> bytes:
    return f"GET {path} HTTP/1.1\r\nHost: {host}\r\nAccept: */*\r\n\r\n".encode()


def test_plain_http_gets_the_https_page_with_both_buttons(sandbox):
    ca = tls.ensure_cert().ca
    raw = gateway.plain_http_response(_get("/openapi?x=1"), ca, "Test API", 8000)
    head, _, body = raw.partition(b"\r\n\r\n")
    assert head.startswith(b"HTTP/1.1 426 Upgrade Required")
    text = body.decode()
    assert 'href="https://localhost:8000/openapi?x=1"' in text  # continue where they were going
    assert f'href="{gateway.CA_PATH}"' in text and "Download the CA certificate" in text
    assert gateway.fingerprint(ca) in text


def test_plain_http_serves_the_ca_and_nothing_secret(sandbox):
    files = tls.ensure_cert()
    raw = gateway.plain_http_response(_get("/ca.crt"), files.ca, "Test API", 8000)
    head, _, body = raw.partition(b"\r\n\r\n")
    assert head.startswith(b"HTTP/1.1 200 OK")
    assert b"application/x-x509-ca-cert" in head and b"papilot-local-ca.crt" in head
    assert body == files.ca.read_bytes() and b"PRIVATE KEY" not in body


def test_hostile_host_header_and_path_cannot_inject_markup(sandbox):
    ca = tls.ensure_cert().ca
    evil = _get('/"><script>alert(1)</script>', 'evil.example"><script>x</script>')
    body = gateway.plain_http_response(evil, ca, "Test API", 8000).decode()
    assert "<script>alert(1)" not in body and "<script>x</script>" not in body
    assert 'href="https://localhost:8000/&quot;&gt;&lt;script&gt;' in body  # host fell back


def test_garbage_request_still_gets_an_answer(sandbox):
    ca = tls.ensure_cert().ca
    assert gateway.plain_http_response(b"\x00\x01nonsense", ca, "T", 8000).startswith(
        b"HTTP/1.1 426"
    )


def test_gateway_relays_tls_and_blocks_plain_http(sandbox):
    ca = tls.ensure_cert().ca
    seen_by_app: list[bytes] = []

    async def scenario() -> tuple[bytes, bytes]:
        async def app(reader, writer):  # stands in for the real HTTPS server
            data = await reader.read(100)
            seen_by_app.append(data)
            writer.write(b"app:" + data)
            await writer.drain()
            writer.close()

        backend = await asyncio.start_server(app, "127.0.0.1", 0)
        backend_port = backend.sockets[0].getsockname()[1]
        front = await gateway.start("127.0.0.1", 0, backend_port, ca, "Test API")
        port = front.sockets[0].getsockname()[1]

        async def talk(payload: bytes) -> bytes:
            reader, writer = await asyncio.open_connection("127.0.0.1", port)
            writer.write(payload)
            await writer.drain()
            answer = await asyncio.wait_for(reader.read(65536), timeout=5)
            writer.close()
            return answer

        tls_like = await talk(bytes([gateway.TLS_HANDSHAKE]) + b"\x03\x01hello")
        plain = await talk(_get("/domains"))
        front.close()
        backend.close()
        return tls_like, plain

    tls_like, plain = asyncio.run(scenario())
    assert tls_like == b"app:\x16\x03\x01hello"  # relayed byte for byte
    assert plain.startswith(b"HTTP/1.1 426")
    assert seen_by_app == [b"\x16\x03\x01hello"]  # the HTTP request never reached the app


def test_connection_resets_do_not_reach_the_log_but_real_errors_do():
    seen = []

    class Loop:
        def default_exception_handler(self, context):
            seen.append(context["message"])

    loop = Loop()
    gateway._ignore_connection_resets(
        loop, {"message": "closed", "exception": ConnectionResetError(10054, "reset by peer")}
    )
    gateway._ignore_connection_resets(loop, {"message": "real bug", "exception": ValueError("x")})
    gateway._ignore_connection_resets(loop, {"message": "no exception at all"})
    assert seen == ["real bug", "no exception at all"]
