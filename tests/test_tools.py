import pytest

from papilot import loganomaly, tools
from papilot.retrieval import Hit

NORMAL = [
    f"Dec  4 08:{m:02d}:01 gw01 sshd[{2000 + m}]: Accepted publickey for deploy from 10.0.0.{m} "
    f"port {50000 + m} ssh2"
    for m in range(40)
]
ATTACK = [
    f"Dec  4 09:00:{s:02d} gw01 sshd[3000]: Failed password for invalid user admin from "
    f"203.0.113.77 port 39112 ssh2"
    for s in range(12)
]
LOG = "\n".join(NORMAL[:25] + ATTACK + NORMAL[25:])


# --- analyze_log -----------------------------------------------------------
def test_analysis_finds_the_injected_burst():
    report = loganomaly.analyze(LOG)
    assert report["total_lines"] == 52
    top = report["anomalous_windows"][0]
    assert "Failed password" in top["dominant_template"]
    assert any("Failed password" in t["template"] for t in report["suspicious_templates"])
    assert "203.0.113.77" in loganomaly.render(report)


def test_templates_mask_variable_fields():
    _, ids = loganomaly.mine(NORMAL)
    assert len(set(ids)) == 1  # 40 lines differing only in numbers/IPs = one template


def test_too_short_log_is_reported_not_crashed():
    assert "error" in loganomaly.analyze("one line\ntwo lines")


def test_analyze_log_accepts_raw_text():
    content, report = tools.analyze_log.func(LOG)
    assert content.startswith("Log analysis: the log has 52 lines")
    assert "Dec <NUM>" not in content  # the shared masked prefix is cut from the display
    assert report["distinct_templates"] >= 2


# --- file sandbox ----------------------------------------------------------
def test_log_paths_resolve_inside_the_sandbox(sandbox):
    target = sandbox / "data" / "logs" / "app.log"
    target.write_text(LOG, encoding="utf-8")
    assert tools.resolve_log_path("app.log") == target.resolve()
    assert tools.resolve_log_path("data/logs/app.log") == target.resolve()
    assert tools.analyze_log.func("data/logs/app.log")[1]["total_lines"] == 52


@pytest.mark.parametrize("evil", ["C:/Windows/win.ini", "/etc/passwd", "../../.env"])
def test_paths_outside_the_sandbox_are_refused(sandbox, evil):
    (sandbox / ".env").write_text("JWT_SECRET=leak", encoding="utf-8")
    with pytest.raises(ValueError):
        tools.resolve_log_path(evil)


def test_only_file_reads_need_confirmation():
    assert tools.needs_confirmation("analyze_log", {"log": "data/logs/app.log"})
    assert tools.needs_confirmation("analyze_log", {"log": LOG}) is None
    assert tools.needs_confirmation("search_docs", {"query": "x", "domain": ""}) is None


def test_find_log_path_in_free_text():
    assert (
        tools.find_log_path("please analyze data/logs/ssh_auth.log now") == "data/logs/ssh_auth.log"
    )
    assert tools.find_log_path("what is SIP?") == ""


# --- search_docs / list_domains --------------------------------------------
def test_search_docs_returns_numbered_context_and_hits(sandbox, monkeypatch):
    hits = [Hit("c1", "Via records the path.", "protocols", "rfc3261.txt", 12, "", score=0.9)]
    monkeypatch.setattr(tools.registry, "ingested_domain_names", lambda *_: ["protocols"])
    seen = {}
    monkeypatch.setattr(
        tools.retrieval, "search", lambda q, domain=None, **_: seen.update(domain=domain) or hits
    )
    content, artifact = tools.search_docs.func("Via header", "protocols")
    assert content.startswith("[S1] (rfc3261.txt, page 12)")
    assert artifact[0]["citation"] == "[protocols/rfc3261.txt, p.12]"
    assert seen["domain"] == "protocols"

    tools.search_docs.func("Via header", "made_up_domain")  # unknown domain -> search all
    assert seen["domain"] is None


def test_list_domains_reads_the_folder_registry(sandbox):
    pack = sandbox / "data" / "domains" / "football"
    pack.mkdir()
    (pack / "sources.yaml").write_text(
        "name: football\ndescription: Rules.\nsources: []\n", "utf-8"
    )
    content, artifact = tools.list_domains.func()
    assert "football: Rules." in content and "NOT ingested" in content
    assert artifact[0]["name"] == "football" and artifact[0]["ingested"] is False


def test_tool_descriptions_are_available_to_the_planner():
    described = tools.describe_tools()
    assert all(name in described for name in ("search_docs", "list_domains", "analyze_log"))
