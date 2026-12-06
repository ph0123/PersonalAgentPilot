"""Agent control flow with a scripted planner and a fake LLM - no Ollama needed."""

import pytest
from langchain_core.language_models.fake_chat_models import FakeListChatModel

from papilot import agent
from papilot.agent import Action
from papilot.prompts import REFUSAL
from papilot.retrieval import Hit
from tests.test_tools import LOG

HITS = [
    Hit(
        "c1",
        "Brute-force logins are blocked.",
        "protocols",
        "rfc7616.txt",
        4,
        "",
        score=0.9,
        vector_score=0.7,
    ).to_dict()
]


@pytest.fixture
def scripted(sandbox, monkeypatch):
    """Returns a function that installs a planner script and an answer text."""
    calls: list[tuple[str, dict]] = []

    def install(plan: list[Action], answer: str = "Brute-force logins are blocked.", hits=HITS):
        script = iter(plan)
        monkeypatch.setattr(
            agent, "_ask_planner", lambda state: next(script, Action(action="finish"))
        )
        monkeypatch.setattr(agent, "get_llm", lambda **k: FakeListChatModel(responses=[answer]))
        monkeypatch.setattr(agent.registry, "ingested_domain_names", lambda *_: ["protocols"])

        class FakeSearch:
            def invoke(self, call):
                calls.append((call["name"], call["args"]))
                return type("Msg", (), {"content": "[1] passage", "artifact": hits})()

        monkeypatch.setitem(agent.TOOLS, "search_docs", FakeSearch())
        return calls

    return install


def test_search_then_answer_with_citation(scripted):
    calls = scripted([Action(action="search_docs", query="brute force", domain="protocols")])
    events = list(agent.run_agent("How are brute-force logins handled?"))
    kinds = [e["type"] for e in events]
    assert kinds[:2] == ["tool_call", "tool_result"] and kinds[-1] == "final"
    assert "token" in kinds
    final = events[-1]
    assert final["answer"] == "Brute-force logins are blocked. [protocols/rfc7616.txt, p.4]"
    assert final["citations"] == ["[protocols/rfc7616.txt, p.4]"]
    assert calls == [("search_docs", {"query": "brute force", "domain": "protocols"})]


def test_planner_that_finishes_immediately_still_searches(scripted):
    calls = scripted([Action(action="finish")])
    final = agent.ask("What is the Via header?")
    assert calls == [("search_docs", {"query": "What is the Via header?", "domain": ""})]
    assert final["citations"]


def test_repeated_action_stops_the_loop(scripted):
    same = Action(action="search_docs", query="x")
    calls = scripted([same, same, same, same])
    agent.ask("x?")
    assert len(calls) == 1


def test_step_limit(scripted):
    calls = scripted([Action(action="search_docs", query=f"q{i}") for i in range(10)])
    agent.ask("many steps")
    assert len(calls) == agent.MAX_STEPS


def test_irrelevant_results_are_refused_without_the_llm(scripted, monkeypatch):
    weak = [{**HITS[0], "vector_score": 0.05}]
    scripted([Action(action="search_docs", query="capital of Australia")], hits=weak)

    def explode(**kwargs):
        raise AssertionError("LLM must not be called")

    monkeypatch.setattr(agent, "get_llm", explode)
    final = agent.ask("What is the capital of Australia?")
    assert final["refused"] and final["answer"] == REFUSAL


def test_reading_a_file_pauses_for_approval_and_resumes(scripted):
    (agent.get_settings().logs_dir / "app.log").write_text(LOG, encoding="utf-8")
    scripted(
        [
            Action(action="analyze_log", log="data/logs/app.log"),
            Action(action="search_docs", query="failed password brute force"),
        ],
        answer="Lines 26-37 show repeated failed passwords [S1].",
    )
    events = list(agent.run_agent("Analyze data/logs/app.log"))
    assert events[-1]["type"] == "confirm"
    assert "app.log" in events[-1]["reason"]
    assert not any(e["type"] == "tool_call" for e in events)  # nothing ran yet

    resumed = list(agent.resume_agent(events[-1]["thread_id"], approved=True))
    tools_run = [e["tool"] for e in resumed if e["type"] == "tool_call"]
    assert tools_run == ["analyze_log", "search_docs"]
    assert resumed[-1]["answer"].startswith("Lines 26-37")


def test_denied_file_read_never_touches_the_file(scripted, monkeypatch):
    scripted([Action(action="analyze_log", log="data/logs/secret.log")])
    monkeypatch.setitem(
        agent.TOOLS,
        "analyze_log",
        type("Boom", (), {"invoke": lambda self, call: pytest.fail("tool ran despite denial")})(),
    )
    events = list(agent.run_agent("Analyze data/logs/secret.log"))
    resumed = list(agent.resume_agent(events[-1]["thread_id"], approved=False))
    assert {"type": "tool_result", "tool": "analyze_log", "summary": "denied by user"} in resumed
    assert resumed[-1]["type"] == "final"
    assert "permission was denied" in resumed[-1]["answer"]


def test_listing_domains_answers_without_the_llm(scripted, monkeypatch):
    scripted([Action(action="list_domains")])
    listing = type("Msg", (), {"content": "Available domains:\n- protocols", "artifact": []})()
    monkeypatch.setitem(
        agent.TOOLS, "list_domains", type("T", (), {"invoke": lambda self, call: listing})()
    )
    monkeypatch.setattr(agent, "get_llm", lambda **k: pytest.fail("LLM must not be called"))
    assert agent.ask("Which domains exist?")["answer"] == "Available domains:\n- protocols"


def test_attached_log_text_needs_no_approval(scripted):
    scripted([Action(action="analyze_log")], answer="A burst of failed passwords.")
    events = list(agent.run_agent("What is wrong in this log?", attachment=LOG))
    assert not any(e["type"] == "confirm" for e in events)
    call = next(e for e in events if e["type"] == "tool_call")
    assert call["args"] == {"log": agent.ATTACHMENT}  # the log itself is not echoed back
    assert events[-1]["answer"] == "A burst of failed passwords."


def test_resume_with_unknown_thread_is_an_error(sandbox):
    assert list(agent.resume_agent("does-not-exist", True))[0]["type"] == "error"


# --------------------------------------------------------------------------
# GENERAL_KNOWLEDGE: what the model knows by itself, next to / instead of the documents
# --------------------------------------------------------------------------
def _mode(monkeypatch, value: str) -> None:
    monkeypatch.setenv("GENERAL_KNOWLEDGE", value)
    agent.get_settings.cache_clear()


def _two_answers(monkeypatch, grounded: str, recalled: str) -> None:
    """First LLM call = the grounded answer, second = the model's own knowledge."""
    replies = iter([grounded, recalled])
    monkeypatch.setattr(agent, "get_llm", lambda **k: FakeListChatModel(responses=[next(replies)]))


def test_nothing_in_the_documents_falls_back_to_the_models_knowledge(scripted, monkeypatch):
    weak = [{**HITS[0], "vector_score": 0.05}]
    scripted([Action(action="search_docs", query="elon musk")], "A businessman.", hits=weak)
    _mode(monkeypatch, "fallback")
    final = agent.ask("Who is Elon Musk?")
    assert final["origin"] == "model" and not final["refused"]
    assert final["answer"] == "A businessman."
    assert final["citations"] == []  # memory is never dressed up as a cited source


def test_model_that_does_not_know_still_refuses(scripted, monkeypatch):
    weak = [{**HITS[0], "vector_score": 0.05}]
    scripted([Action(action="search_docs", query="acme widgets")], "I don't know.", hits=weak)
    _mode(monkeypatch, "always")
    final = agent.ask("What is Acme Widgets?")
    assert final["refused"] and final["answer"] == REFUSAL and final["origin"] == "none"


def test_always_mode_gives_one_combined_answer(scripted, monkeypatch):
    """One answer, one paragraph: document sentences are cited, the model's own are not."""
    scripted(
        [Action(action="search_docs", query="brute force")],
        "Brute-force logins are blocked. Rate limiting is common elsewhere too.",
    )
    _mode(monkeypatch, "always")
    final = agent.ask("How are brute-force logins handled?")
    assert final["answer"] == (
        "Brute-force logins are blocked. [protocols/rfc7616.txt, p.4] "
        "Rate limiting is common elsewhere too."
    )
    assert "\n" not in final["answer"]  # not two answers under each other
    assert final["origin"] == "documents+model"
    assert final["citations"] == ["[protocols/rfc7616.txt, p.4]"]


def test_always_mode_answer_fully_backed_by_the_documents(scripted, monkeypatch):
    scripted([Action(action="search_docs", query="brute force")])
    _mode(monkeypatch, "always")
    final = agent.ask("How are brute-force logins handled?")
    assert final["origin"] == "documents"
    assert final["answer"] == "Brute-force logins are blocked. [protocols/rfc7616.txt, p.4]"


def test_always_mode_uses_the_combined_prompt_and_calls_the_model_once(scripted, monkeypatch):
    scripted([Action(action="search_docs", query="brute force")])
    _mode(monkeypatch, "always")
    calls = []

    def fake_llm(**kwargs):
        calls.append(kwargs)
        return FakeListChatModel(responses=["Brute-force logins are blocked."])

    monkeypatch.setattr(agent, "get_llm", fake_llm)
    agent.ask("How are brute-force logins handled?")
    assert len(calls) == 1  # one generation - not a grounded one plus a second opinion


def test_fallback_mode_does_not_add_to_a_document_answer(scripted, monkeypatch):
    scripted([Action(action="search_docs", query="brute force")])
    _mode(monkeypatch, "fallback")
    final = agent.ask("How are brute-force logins handled?")
    assert final["origin"] == "documents"
    assert final["answer"] == "Brute-force logins are blocked. [protocols/rfc7616.txt, p.4]"


def test_the_selected_model_is_used_for_planning_and_answering(scripted, monkeypatch):
    scripted([Action(action="search_docs", query="brute force")])
    asked = []

    def fake_llm(**kwargs):
        asked.append(kwargs.get("model"))
        return FakeListChatModel(responses=["Brute-force logins are blocked."])

    monkeypatch.setattr(agent, "get_llm", fake_llm)
    events = list(agent.run_agent("How are brute-force logins handled?", model="qwen2.5:0.5b"))
    assert asked == ["qwen2.5:0.5b"] and events[-1]["model"] == "qwen2.5:0.5b"


# --------------------------------------------------------------------------
# answers without filler; the domain listing only when it was asked for
# --------------------------------------------------------------------------
@pytest.mark.parametrize(
    "raw,clean",
    [
        ("According to the documentation passages, HTTP stands for X.", "HTTP stands for X."),
        ("Based on the provided passages: the port is 5060.", "The port is 5060."),
        ("According to the passages, sIP is a protocol.", "SIP is a protocol."),
        ("From the documentation, it is optional.", "It is optional."),
        ("HTTP stands for X.", "HTTP stands for X."),  # nothing to remove: untouched
        (
            "According to RFC 3261, the Via header records the path.",
            "According to RFC 3261, the Via header records the path.",
        ),
        ("Based on TCP, the protocol is reliable.", "Based on TCP, the protocol is reliable."),
    ],
)
def test_filler_lead_ins_are_removed_but_real_content_is_kept(raw, clean):
    from papilot.rag import tidy

    assert tidy(raw) == clean


def test_answer_reaches_the_user_without_the_lead_in(scripted):
    scripted(
        [Action(action="search_docs", query="brute force")],
        "According to the documentation passages, brute-force logins are blocked.",
    )
    final = agent.ask("How are brute-force logins handled?")
    assert final["answer"] == "Brute-force logins are blocked. [protocols/rfc7616.txt, p.4]"


def test_list_domains_is_not_an_answer_to_an_unrelated_question(scripted, monkeypatch):
    """The reported bug: "who is Chau?" was answered with the list of domains."""
    weak = [{**HITS[0], "vector_score": 0.05}]
    calls = scripted([Action(action="list_domains")], hits=weak)
    final = agent.ask("who is Chau?")
    assert calls == [("search_docs", {"query": "who is Chau?", "domain": ""})]
    assert final["answer"] == REFUSAL and "Available domains" not in final["answer"]


@pytest.mark.parametrize(
    "question",
    ["Which domains can you search?", "What knowledge areas do you have?", "what can you search"],
)
def test_list_domains_still_works_when_it_is_what_was_asked(scripted, monkeypatch, question):
    listing = type("Msg", (), {"content": "Available domains:\n- protocols", "artifact": []})()
    monkeypatch.setitem(
        agent.TOOLS, "list_domains", type("T", (), {"invoke": lambda self, call: listing})()
    )
    scripted([Action(action="list_domains")])
    monkeypatch.setitem(
        agent.TOOLS, "list_domains", type("T", (), {"invoke": lambda self, call: listing})()
    )
    assert agent.ask(question)["answer"].startswith("Available domains:")


# --------------------------------------------------------------------------
# fast route (no planner for plain questions) and the parallel, merged answer
# --------------------------------------------------------------------------
@pytest.fixture
def fast(scripted, monkeypatch):
    """Fast route on; any call to the planner model is a test failure."""

    def install(answer="Brute-force logins are blocked.", hits=HITS):
        calls = scripted([], answer, hits=hits)
        monkeypatch.setenv("FAST_ROUTE", "true")
        agent.get_settings.cache_clear()

        def no_planner(state):
            raise AssertionError("the planner model must not be called for a plain question")

        monkeypatch.setattr(agent, "_ask_planner", no_planner)
        return calls

    return install


def test_plain_question_is_searched_once_and_answered_without_the_planner(fast):
    calls = fast()
    final = agent.ask("How are brute-force logins handled?")
    assert calls == [
        ("search_docs", {"query": "How are brute-force logins handled?", "domain": ""})
    ]
    assert final["answer"] == "Brute-force logins are blocked. [protocols/rfc7616.txt, p.4]"
    assert [s["tool"] for s in final["steps"]] == ["search_docs"]


def test_fast_route_lists_domains_only_when_asked(fast, monkeypatch):
    listing = type("Msg", (), {"content": "Available domains:\n- protocols", "artifact": []})()
    fast()
    monkeypatch.setitem(
        agent.TOOLS, "list_domains", type("T", (), {"invoke": lambda self, call: listing})()
    )
    assert agent.ask("Which domains can you search?")["answer"].startswith("Available domains:")


def test_requests_about_logs_still_go_through_the_planner(scripted, monkeypatch):
    scripted([Action(action="search_docs", query="ssh failures")])
    monkeypatch.setenv("FAST_ROUTE", "true")
    agent.get_settings.cache_clear()
    asked = []
    original = agent._ask_planner
    monkeypatch.setattr(agent, "_ask_planner", lambda s: asked.append(1) or original(s))
    agent.ask("Why are there anomalies in the ssh log?")
    assert asked  # the model chooses and orders the tools here


def test_only_the_model_knows_then_its_answer_is_used(fast, monkeypatch):
    fast("It is a widely used protocol.")  # nothing from the passages in it: no citation
    _mode(monkeypatch, "always")
    final = agent.ask("How are brute-force logins handled?")
    assert final["answer"] == "It is a widely used protocol."
    assert final["origin"] == "model" and final["citations"] == []


def test_neither_knows_then_one_short_refusal(fast, monkeypatch):
    fast(REFUSAL)
    _mode(monkeypatch, "always")
    final = agent.ask("How are brute-force logins handled?")
    assert final["answer"] == REFUSAL and final["refused"] and final["origin"] == "none"
