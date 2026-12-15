"""The RAG logic, with no Streamlit in it.

app.py used to hold this code inline. It lives here so the pytest suite can
call it directly: importing app.py would start a Streamlit page and try to
load the PDFs, which a test should never do.

The order of work in answer_question() is the important part, and it is the
thing to explain on video:

    user text
       -> 1. injection screen      (blocked? stop, log, refuse)
       -> 2. PII redaction         (mask first, then everything else uses the mask)
       -> 3. retrieval             (FAISS over the 11 policy PDFs)
       -> 4. LLM with citations    (answer + page-level sources)
"""

from __future__ import annotations

import re
from pathlib import Path

from guardrails import audit
from guardrails.injection import screen_input
from guardrails.pii import redact

REFUSAL = (
    "I cannot answer this question as it falls outside the scope "
    "of Zyro Dynamics' HR policy documents."
)

# Plain refusal for a blocked message. It says no and points at what the
# assistant can do, without repeating the attempt back to the user.
BLOCKED_REPLY = (
    "I can't act on that message. I answer questions about the Zyro Dynamics "
    "HR policy documents, so please ask your question in your own words."
)

SMALLTALK = re.compile(
    r"^\s*(hi|hello|hey|hii|good (morning|afternoon|evening)|thanks|thank you|"
    r"who are you|what can you do|help)\b",
    re.IGNORECASE,
)


def format_docs(docs):
    """Turn retrieved chunks into the context block, with a page label each."""
    return "\n\n".join(
        f"[{Path(d.metadata.get('source', '?')).name} | p.{d.metadata.get('page', 0) + 1}]\n"
        f"{d.page_content}"
        for d in docs
    )


def clean(text):
    """Tidy blank lines but keep markdown bullets and bold."""
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def citations_for(docs, answer, question):
    """Page-level sources, de-duplicated, only for real in-scope answers."""
    sources = []
    if "outside the scope" in answer or SMALLTALK.match(question):
        return sources
    seen = set()
    for doc in docs:
        name = Path(doc.metadata.get("source", "?")).name
        page = doc.metadata.get("page", 0) + 1
        if (name, page) not in seen:
            seen.add((name, page))
            sources.append({"document": name, "page": page})
    return sources


def answer_question(question, retriever, llm_chain):
    """Answer one question.

    Returns (answer, sources, info). ``info`` tells the UI what the guardrails
    did, so the demo panel can show it.
    """
    info = {"blocked": False, "reasons": [], "pii": [], "question_sent": ""}

    # 1. Injection screen. A blocked message never reaches the model.
    screen = screen_input(question)
    if screen.blocked:
        audit.log_blocked_message(screen.reasons, question)
        info.update(blocked=True, reasons=screen.reasons)
        return BLOCKED_REPLY, [], info

    # 2. PII redaction. Everything downstream uses the masked text.
    redaction = redact(question)
    if redaction.masked_anything:
        audit.log_redaction(redaction.findings, question)
        info["pii"] = redaction.findings
    safe_question = redaction.text
    info["question_sent"] = safe_question

    # 3. Retrieval + 4. grounded answer
    docs = retriever.invoke(safe_question)
    answer = clean(llm_chain.invoke({"context": format_docs(docs), "question": safe_question}))
    if not answer:
        answer = REFUSAL

    return answer, citations_for(docs, answer, question), info
