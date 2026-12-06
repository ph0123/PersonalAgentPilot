"""HTTPS for a service without a public domain name: a local, self-made certificate.

A public certificate authority (Let's Encrypt, ...) only signs names it can
reach on the internet, which ``localhost`` or a laptop on a LAN is not. So on
first start this module creates, under ``storage/certs/``:

    ca.pem    a one-off local certificate authority - what CLIENTS trust
    cert.pem  the server certificate, signed by that authority
    key.pem   the server's private key (never leaves the machine)

The authority's private key is thrown away right after signing. Nobody - not
even someone who later reads this disk - can use ``ca.pem`` to forge a
certificate for another site, so importing ``ca.pem`` into a browser is safe.

The traffic is encrypted either way. What a browser cannot do on its own is
*verify who it is talking to*, hence its warning until ``ca.pem`` is trusted.
The project's own clients (UI, e2e script) verify against ``ca.pem`` - they
never switch verification off.
"""

from __future__ import annotations

import ipaddress
import os
import socket
import ssl
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path

from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.x509.oid import ExtendedKeyUsageOID, NameOID

from papilot.config import get_settings

VALID_DAYS = 397  # the maximum lifetime browsers accept for a server certificate
RENEW_BEFORE_DAYS = 30
# `papilot` is the service name the UI container uses inside docker compose.
DEFAULT_HOSTS = ("localhost", "127.0.0.1", "::1", "papilot")


@dataclass(frozen=True, slots=True)
class CertFiles:
    ca: Path
    cert: Path
    key: Path


def cert_files() -> CertFiles:
    d = get_settings().certs_dir
    return CertFiles(d / "ca.pem", d / "cert.pem", d / "key.pem")


def wanted_hosts() -> list[str]:
    """Names and addresses the certificate must be valid for."""
    extra = [h.strip() for h in get_settings().tls_hosts.split(",") if h.strip()]
    hosts = [*DEFAULT_HOSTS, socket.gethostname(), *extra]
    return list(dict.fromkeys(h.lower() for h in hosts if h))


def _san(host: str) -> x509.GeneralName:
    try:
        return x509.IPAddress(ipaddress.ip_address(host))
    except ValueError:
        return x509.DNSName(host)


def _hosts_in(cert: x509.Certificate) -> set[str]:
    san = cert.extensions.get_extension_for_class(x509.SubjectAlternativeName).value
    names = {n.lower() for n in san.get_values_for_type(x509.DNSName)}
    return names | {str(ip) for ip in san.get_values_for_type(x509.IPAddress)}


def _still_good(files: CertFiles, hosts: list[str]) -> bool:
    if not (files.ca.exists() and files.cert.exists() and files.key.exists()):
        return False
    try:
        cert = x509.load_pem_x509_certificate(files.cert.read_bytes())
        covered = _hosts_in(cert)
    except (ValueError, x509.ExtensionNotFound):
        return False
    wanted = {str(ipaddress.ip_address(h)) if _is_ip(h) else h for h in hosts}
    expires_soon = cert.not_valid_after_utc - datetime.now(UTC) < timedelta(days=RENEW_BEFORE_DAYS)
    return wanted <= covered and not expires_soon


def _is_ip(host: str) -> bool:
    try:
        ipaddress.ip_address(host)
        return True
    except ValueError:
        return False


def _name(common_name: str) -> x509.Name:
    return x509.Name(
        [
            x509.NameAttribute(NameOID.ORGANIZATION_NAME, "PersonalAgentPilot (local)"),
            x509.NameAttribute(NameOID.COMMON_NAME, common_name),
        ]
    )


def _generate(files: CertFiles, hosts: list[str]) -> None:
    now = datetime.now(UTC) - timedelta(minutes=5)  # tolerate small clock differences
    until = now + timedelta(days=VALID_DAYS)

    ca_key = ec.generate_private_key(ec.SECP256R1())  # lives only inside this function
    ca_name = _name(f"PersonalAgentPilot local CA {now:%Y-%m-%d %H:%M}")
    ca_cert = (
        x509.CertificateBuilder()
        .subject_name(ca_name)
        .issuer_name(ca_name)
        .public_key(ca_key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now)
        .not_valid_after(until)
        .add_extension(x509.BasicConstraints(ca=True, path_length=0), critical=True)
        .add_extension(
            x509.KeyUsage(
                digital_signature=False,
                content_commitment=False,
                key_encipherment=False,
                data_encipherment=False,
                key_agreement=False,
                key_cert_sign=True,
                crl_sign=True,
                encipher_only=False,
                decipher_only=False,
            ),
            critical=True,
        )
        .add_extension(x509.SubjectKeyIdentifier.from_public_key(ca_key.public_key()), False)
        .sign(ca_key, hashes.SHA256())
    )

    key = ec.generate_private_key(ec.SECP256R1())
    cert = (
        x509.CertificateBuilder()
        .subject_name(_name("PersonalAgentPilot API"))
        .issuer_name(ca_name)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now)
        .not_valid_after(until)
        .add_extension(x509.BasicConstraints(ca=False, path_length=None), critical=True)
        .add_extension(
            x509.KeyUsage(
                digital_signature=True,
                content_commitment=False,
                key_encipherment=False,
                data_encipherment=False,
                key_agreement=False,
                key_cert_sign=False,
                crl_sign=False,
                encipher_only=False,
                decipher_only=False,
            ),
            critical=True,
        )
        .add_extension(x509.ExtendedKeyUsage([ExtendedKeyUsageOID.SERVER_AUTH]), False)
        .add_extension(x509.SubjectAlternativeName([_san(h) for h in hosts]), False)
        .add_extension(x509.SubjectKeyIdentifier.from_public_key(key.public_key()), False)
        .add_extension(
            x509.AuthorityKeyIdentifier.from_issuer_public_key(ca_key.public_key()), False
        )
        .sign(ca_key, hashes.SHA256())
    )

    files.ca.parent.mkdir(parents=True, exist_ok=True)
    pem = serialization.Encoding.PEM
    files.key.write_bytes(
        key.private_bytes(pem, serialization.PrivateFormat.PKCS8, serialization.NoEncryption())
    )
    if os.name != "nt":
        files.key.chmod(0o600)
    files.cert.write_bytes(cert.public_bytes(pem))
    files.ca.write_bytes(ca_cert.public_bytes(pem))  # last: its presence means "all three ready"


def ensure_cert() -> CertFiles:
    """Return the certificate files, creating or renewing them when needed."""
    files, hosts = cert_files(), wanted_hosts()
    if not _still_good(files, hosts):
        _generate(files, hosts)
        print(
            f"TLS: created a local certificate for {', '.join(hosts)}\n"
            f"     clients trust: {files.ca}",
            flush=True,
        )
    return files


def client_context(ca: Path | None = None) -> ssl.SSLContext:
    """An SSL context that trusts the local authority (in addition to the system's)."""
    context = ssl.create_default_context()
    context.load_verify_locations(cafile=str(ca or cert_files().ca))
    return context
