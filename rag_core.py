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


# The chips under an answer: a few pages, best first. A simple question used
# to list every retrieved chunk's page (up to eight, most of them unrelated),
# so the pages are scored and only the ones close to the best hit survive.
MAX_CITATIONS = 3
CITATION_SCORE_FLOOR = 0.5  # share of the best hit's score a page must reach


def _page_key(doc):
    """(document name, 1-based page) for one retrieved chunk."""
    return Path(doc.metadata.get("source", "?")).name, doc.metadata.get("page", 0) + 1

_WORD = re.compile(r"[a-z]{4,}")
# Words that appear in almost every policy chunk, so sharing one proves
# nothing about whether the answer came from that page.
_GENERIC = {
    "policy", "policies", "employee", "employees", "company", "zyro", "dynamics",
    "applicable", "provision", "provisions", "apply", "applies", "document",
    "documents", "question", "answer", "about", "with", "your", "have", "will",
    "this", "that", "from", "they", "been", "which", "their", "there", "please",
    "should", "must", "other", "such", "also",
}


def _words(text):
    """Content words only: what an answer and a chunk can meaningfully share."""
    return {word for word in _WORD.findall(text.lower())} - _GENERIC


def _grounded_scores(pages, chunks, answer):
    """How much of the answer each page can actually account for.

    A word the answer shares with one retrieved chunk is evidence that the
    answer came from it; a word shared with every chunk ("employees",
    "apply") is not. So each shared word counts 1 / (pages containing it),
    and a page that shares only everyday policy words scores near zero.
    """
    answer_words = _words(answer)
    if not answer_words:
        return {}
    page_words, seen_in = {}, {}
    for key in pages:
        words = set()
        for text in chunks.get(key, []):
            words |= _words(text)
        page_words[key] = words
        for word in words & answer_words:
            seen_in[word] = seen_in.get(word, 0) + 1
    return {
        key: sum(1.0 / seen_in[word] for word in words & answer_words)
        for key, words in page_words.items()
    }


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


def _relevance_scores(retriever, question, k):
    """Best relevance score per (document, page), from the vector store.

    MMR returns its chunks in a diverse order, not a scored one, so ask the
    store for scored hits and keep the best score for each page. A retriever
    without a vector store (the fake one the tests use) simply gets no
    scores, and the citations fall back to retrieval order.
    """
    store = getattr(retriever, "vectorstore", None)
    if store is None:
        return {}
    try:
        scored = store.similarity_search_with_relevance_scores(question, k=max(k, 1))
    except Exception:
        return {}
    best = {}
    for doc, score in scored:
        key = _page_key(doc)
        best[key] = max(best.get(key, float("-inf")), float(score))
    return best


def citations_for(docs, answer, question, scores=None):
    """Page-level sources, de-duplicated, only for real in-scope answers.

    At most MAX_CITATIONS pages, best first when scores are available, and
    pages far behind the best hit are dropped: a simple leave question
    should not come back with a wall of unrelated documents.
    """
    sources = []
    if "outside the scope" in answer or SMALLTALK.match(question):
        return sources

    pages, seen = [], set()
    for doc in docs:
        key = _page_key(doc)
        if key not in seen:
            seen.add(key)
            pages.append(key)
    if not pages:
        return sources

    # Keep the pages the answer actually used: a retrieval hit the answer
    # never drew on (the IT security page for a sick-leave question) is noise
    # under the answer, not a citation.
    chunks = {}
    for doc in docs:
        chunks.setdefault(_page_key(doc), []).append(doc.page_content)

    scores = scores or {}
    grounded = _grounded_scores(pages, chunks, answer)
    if grounded and any(grounded.values()):
        best = max(grounded.values())
        pages = [key for key in pages if grounded[key] >= CITATION_SCORE_FLOOR * best]
        pages.sort(
            key=lambda key: (grounded[key], scores.get(key, float("-inf"))),
            reverse=True,
        )
    elif scores:
        pages.sort(key=lambda key: scores.get(key, float("-inf")), reverse=True)
        top = scores.get(pages[0], float("-inf"))
        if top != float("-inf"):
            floor = top * CITATION_SCORE_FLOOR
            pages = [key for key in pages if scores.get(key, float("-inf")) >= floor]

    return [{"document": name, "page": page} for name, page in pages[:MAX_CITATIONS]]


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
    scores = _relevance_scores(retriever, safe_question, len(docs))
    answer = clean(llm_chain.invoke({"context": format_docs(docs), "question": safe_question}))
    if not answer:
        answer = REFUSAL

    return answer, citations_for(docs, answer, question, scores), info
