"""Every prompt in one file: prompts are code, and they get reviewed like code."""

from __future__ import annotations

from langchain_core.prompts import ChatPromptTemplate

REFUSAL = "I don't know based on the indexed documents."

# Written for a ~1.5B model, and tuned by measurement (see results/eval.md):
# * the question appears BEFORE the passages (so they are read with a goal) and
#   again AFTER them (small models attend most to the end of the prompt);
# * "stay close to their wording" pushes the model to extract rather than to
#   answer from its own - often wrong - memory of the protocol;
# * no citation instructions: a model this size ignores them, so citations are
#   attached deterministically in rag.attribute().
GROUNDED_SYSTEM = (
    "You are a careful technical assistant. You answer strictly from the passages the user "
    "gives you. You never use your own knowledge and you never guess."
)

RAG_PROMPT = ChatPromptTemplate.from_messages(
    [
        ("system", GROUNDED_SYSTEM),
        (
            "human",
            "QUESTION: {question}\n\nPASSAGES:\n{context}\n\n"
            "Answer the QUESTION in at most 4 sentences, using only what the passages say and "
            "staying close to their wording. Start directly with the answer: no introduction "
            "such as 'According to the passages'. If the passages do not contain the answer, reply "
            f"exactly: {REFUSAL}\n\n"
            "QUESTION: {question}\nANSWER:",
        ),
    ]
)

# The model's own knowledge (GENERAL_KNOWLEDGE). Its text is shown as it is, without an
# introductory sentence: what comes from the documents carries a citation, what the model
# remembers carries none - and the `origin` field of the final event says which is which,
# so every client can mark it (the chat page does, in the line under the answer).
DONT_KNOW = "I don't know."

GENERAL_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You answer from your own general knowledge, in at most 3 sentences.\n"
            "Answer only when the question is about something widely known: a famous person, "
            "a public company, a standard technology, a common concept.\n"
            "If the question asks for a specific detail you cannot be certain of - a code, a "
            "number, a setting, a procedure, something from a manual or an internal document, "
            "or a product or name you do not clearly recognise - you MUST reply exactly: "
            f"{DONT_KNOW}\n"
            "Never guess and never make up facts, names, numbers or sources.",
        ),
        ("human", "{question}"),
    ]
)

# --------------------------------------------------------------------------
# Agent
# --------------------------------------------------------------------------
PLANNER_SYSTEM = """You are the planner of an engineering assistant. Decide the NEXT action.

Available actions:
{tools}
- finish: you have enough observations to answer, or no tool can help.

Rules:
- Questions about protocols, specifications or technical documentation -> search_docs.
- The user gives a log file path or pastes log lines -> analyze_log first. After
  analyze_log, call search_docs to find documentation explaining what it found.
- ONLY when the user asks which domains / knowledge areas exist -> list_domains.
  Any other question (who is ..., what is ..., how does ...) -> search_docs.
- Never repeat an action with the same arguments.
- When the observations are sufficient, choose finish.

Known domains: {domains}

Examples:
User: What does RFC 3261 say about the Via header?
{{"action": "search_docs", "query": "RFC 3261 Via header purpose", "domain": "protocols", "log": ""}}
User: Analyze data/logs/app.log and explain the problem
{{"action": "analyze_log", "query": "", "domain": "", "log": "data/logs/app.log"}}
User: Which domains can you search?
{{"action": "list_domains", "query": "", "domain": "", "log": ""}}"""

PLANNER_PROMPT = ChatPromptTemplate.from_messages(
    [
        ("system", PLANNER_SYSTEM),
        ("human", "USER REQUEST:\n{question}\n\nACTIONS TAKEN SO FAR:\n{history}\n\nNext action?"),
    ]
)

# GENERAL_KNOWLEDGE=always: ONE answer that combines the documents with what the model
# knows. The passages come first and are what gets cited (by code, sentence by sentence);
# a sentence the model adds from memory simply ends up without a citation.
COMBINED_ANSWER_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a careful technical assistant. You give ONE short, direct answer - never "
            "two versions of it, and you never repeat a point.",
        ),
        (
            "human",
            "QUESTION: {question}\n\nPASSAGES FROM THE INDEXED DOCUMENTS:\n{observations}\n\n"
            "Write ONE answer to the QUESTION in at most 4 sentences. Build it on the passages "
            "and stay close to their wording. Only if the passages leave out something essential "
            "that you are sure of, weave it into the same answer. Start directly with the "
            "answer: no introduction such as 'According to the passages'. If neither the "
            f"passages nor your own knowledge answer the question, reply exactly: {REFUSAL}\n\n"
            "QUESTION: {question}\nANSWER:",
        ),
    ]
)

AGENT_ANSWER_PROMPT = ChatPromptTemplate.from_messages(
    [
        ("system", GROUNDED_SYSTEM),
        (
            "human",
            "REQUEST: {question}\n\nOBSERVATIONS FROM YOUR TOOLS:\n{observations}\n\n"
            "Answer the REQUEST in at most 6 sentences, using only the observations and staying "
            "close to their wording. Start directly with the answer: no introduction such as "
            "'According to the documentation'. If a log analysis is present, first state what it found "
            "(which lines, which messages), then explain it using the documentation passages. "
            f"If the observations do not contain the answer, reply exactly: {REFUSAL}\n\n"
            "REQUEST: {question}\nANSWER:",
        ),
    ]
)

# --------------------------------------------------------------------------
# Evaluation judge (plan section 5)
# --------------------------------------------------------------------------
# Performance detail: this prompt deliberately starts with the SAME system
# message and the SAME "QUESTION ... PASSAGES ..." prefix as RAG_PROMPT. Ollama
# keeps the previous request's KV cache, so judging an answer right after
# generating it re-reads none of the ~900 passage tokens - on CPU that turns a
# ~35 s judge call into a few seconds and roughly halves a full eval run.
JUDGE_PROMPT = ChatPromptTemplate.from_messages(
    [
        ("system", GROUNDED_SYSTEM),
        (
            "human",
            "QUESTION: {question}\n\nPASSAGES:\n{context}\n\n"
            "You are now a strict grader. Decide whether the ANSWER below is supported by the "
            "passages above.\n"
            "Score 2 = every factual claim is directly supported by the passages.\n"
            "Score 1 = mostly supported, with a minor unsupported detail.\n"
            "Score 0 = contains claims that are not in the passages, or contradicts them.\n"
            "List the unsupported claims (empty list if none).\n\n"
            "ANSWER TO GRADE:\n{answer}",
        ),
    ]
)
