"""The local HTTPS certificate: created once, verifiable, and renewed when it must be."""

import socket
import ssl
import threading

from cryptography import x509

from papilot import tls


def test_ensure_cert_creates_the_three_files_once(sandbox):
    files = tls.ensure_cert()
    assert files.ca.exists() and files.cert.exists() and files.key.exists()
    assert files.ca.parent == sandbox / "storage" / "certs"

    before = files.cert.read_bytes()
    tls.ensure_cert()
    assert files.cert.read_bytes() == before  # second start: nothing regenerated


def test_certificate_covers_localhost_and_extra_hosts(sandbox, monkeypatch):
    monkeypatch.setenv("TLS_HOSTS", "192.168.1.20, My-Laptop.lan")
    tls.get_settings.cache_clear()
    cert = x509.load_pem_x509_certificate(tls.ensure_cert().cert.read_bytes())
    covered = tls._hosts_in(cert)
    assert {"localhost", "127.0.0.1", "::1", "papilot", "192.168.1.20", "my-laptop.lan"} <= covered
    assert not cert.extensions.get_extension_for_class(x509.BasicConstraints).value.ca


def test_new_host_triggers_a_new_certificate(sandbox, monkeypatch):
    first = tls.ensure_cert().cert.read_bytes()
    monkeypatch.setenv("TLS_HOSTS", "10.0.0.7")
    tls.get_settings.cache_clear()
    assert tls.ensure_cert().cert.read_bytes() != first


def test_no_ca_private_key_is_kept(sandbox):
    files = tls.ensure_cert()
    assert sorted(p.name for p in files.ca.parent.iterdir()) == ["ca.pem", "cert.pem", "key.pem"]
    assert b"PRIVATE KEY" not in files.ca.read_bytes()
    ca = x509.load_pem_x509_certificate(files.ca.read_bytes())
    server_key = x509.load_pem_x509_certificate(files.cert.read_bytes()).public_key()
    assert ca.public_key() != server_key  # key.pem is the server's key, not the authority's


def _handshake(files: tls.CertFiles, client: ssl.SSLContext, hostname: str) -> None:
    """One real TLS handshake over a local socket, with full verification."""
    server_ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    server_ctx.load_cert_chain(files.cert, files.key)
    listener = socket.create_server(("127.0.0.1", 0))
    port = listener.getsockname()[1]

    def serve() -> None:
        try:
            conn, _ = listener.accept()
            with server_ctx.wrap_socket(conn, server_side=True) as tls_conn:
                tls_conn.recv(1)
        except OSError:
            pass  # the client refused us: that is the test's business

    thread = threading.Thread(target=serve, daemon=True)
    thread.start()
    try:
        with (
            socket.create_connection(("127.0.0.1", port), timeout=5) as raw,
            client.wrap_socket(raw, server_hostname=hostname) as conn,
        ):
            conn.send(b"x")
    finally:
        listener.close()
        thread.join(timeout=5)


def test_client_that_trusts_the_local_ca_verifies_the_server(sandbox):
    files = tls.ensure_cert()
    _handshake(files, tls.client_context(), "localhost")  # raises on any verification failure


def test_client_without_the_local_ca_refuses_the_server(sandbox):
    files = tls.ensure_cert()
    try:
        _handshake(files, ssl.create_default_context(), "localhost")
    except ssl.SSLCertVerificationError:
        return
    raise AssertionError("an unknown authority was accepted")


def test_certificate_is_not_valid_for_other_names(sandbox):
    files = tls.ensure_cert()
    try:
        _handshake(files, tls.client_context(), "example.com")
    except ssl.SSLCertVerificationError:
        return
    raise AssertionError("certificate accepted for a name it does not cover")
