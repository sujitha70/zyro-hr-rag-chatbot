"""The RAG logic, with no Streamlit in it.

app.py used to hold this code inline. It lives here so the pytest suite can
call it directly: importing app.py would start a Streamlit page and try to
load the PDFs, which a test should never do.

The order of work in answer_question() is the important part, and it is the
thing to explain on video:

    user text
       -> 1. injection screen      (blocked? stop, log, refuse)
       -> 2. PII redaction         (mask first, then everything else uses the mask)
       -> 3. personal-record check (own balance/payslip/record? refuse, no retrieval)
       -> 4. retrieval             (FAISS over the 11 policy PDFs, diverse + closest)
       -> 5. LLM with citations    (answer + page-level sources)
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

# How many chunks the model may see. The diverse (MMR) hits plus the closest
# plain hits, de-duplicated, fit in this budget.
MAX_CONTEXT_CHUNKS = 12


# Questions that ask for one person's own HR record rather than the policy.
# The answer to these is not in the policy PDFs, so they are refused before
# retrieval: the rule is applied the same way every time instead of depending
# on how the model reads the question that day. Entitlement questions asked
# with "I" or "my" ("how many sick leave days do I get?") are not in this
# list: they ask what the policy allows, which the documents do answer.
PERSONAL_RECORD_PATTERNS = [
    r"\bmy\s+(leave\s+)?balance\b",
    r"\bleave\s+balance\b",
    r"\bhow many\b[^.?!]{0,40}\bdays?\b[^.?!]{0,25}\b(left|remaining|do i have)\b",
    r"\bremaining\s+(leave|leaves|days)\b",
    r"\bmy\s+(payslip|pay\s*slip|salary\s*slip|salary|pay|ctc|compensation|increment)\b",
    r"\bmy\s+(esop|esops|vesting|stock options?|rsu)\b",
    r"\bmy\s+(appraisal|rating|performance review score)\b",
    r"\bmy\s+(attendance|timesheet|punch[- ]?in|swipe[- ]?in)\b",
    r"\bmy\s+(pf|provident fund|gratuity|tax deduction|reimbursement|form 16)\b",
    r"\bmy\s+(employee\s*id|emp\s*id|personnel file|hr record|medical record|hr file)\b",
    r"\b(another|other|a colleague's|a coworker's)\s+(employee'?s?\s+)?(salary|payslip|leave balance|record|records|data|rating)\b",
    r"\b(salary|payslip|leave balance|ctc|appraisal rating)\s+of\s+(another|other|a colleague|a coworker)\b",
]
_PERSONAL_RECORD = [re.compile(pattern, re.IGNORECASE) for pattern in PERSONAL_RECORD_PATTERNS]


def asks_for_personal_record(question):
    """True when the question asks for one person's own HR record.

    The policy PDFs never hold an individual's balance, payslip or appraisal,
    so these questions are refused whatever the model would have said. What
    the policy allows stays answerable, including when it is asked with "I"
    or "my".
    """
    return any(pattern.search(question or "") for pattern in _PERSONAL_RECORD)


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


# The question is put to the policy in the third person. "How many sick
# leave days do I get?" asks what the policy grants, and asking it as "does an
# employee get" keeps the answer about the policy instead of about the person
# asking. Only wording changes: the question the user typed is what the
# injection screen and the personal-record check see, and the answer still
# comes from the same retrieved pages.
_NEUTRAL_PHRASES = [
    # "how many days do I get" asks what the policy grants, and the policy
    # answers it as an entitlement. Saying "entitled to" is the wording the
    # documents themselves use, and it is the wording the model answers:
    # "...days do I get" is read as a request for a balance and refused.
    (r"\bdo i get\b", "is an employee entitled to"),
    (r"\bdo we get\b", "are employees entitled to"),
    (r"\bdo employees get\b", "are employees entitled to"),
    (r"\bdoes an employee get\b", "is an employee entitled to"),
    (r"\bcan i (take|avail)\b", "is an employee entitled to"),
    (r"\bdo i\b", "does an employee"),
    (r"\bam i\b", "is an employee"),
    (r"\bhave i\b", "has an employee"),
    (r"\bcan i\b", "can an employee"),
    (r"\bwill i\b", "will an employee"),
    (r"\bshould i\b", "should an employee"),
    (r"\bwould i\b", "would an employee"),
    (r"\bi am\b", "an employee is"),
    (r"\bi'm\b", "an employee is"),
    (r"\bmyself\b", "an employee"),
    (r"\bmine\b", "an employee's"),
    (r"\bmy\b", "an employee's"),
    (r"\bours\b", "employees'"),
    (r"\bour\b", "employees'"),
    (r"\bwe\b", "employees"),
    (r"\bus\b", "employees"),
    (r"\bi\b", "an employee"),
]
_NEUTRAL = [(re.compile(pattern, re.IGNORECASE), replacement) for pattern, replacement in _NEUTRAL_PHRASES]


def policy_question(question):
    """The same question, asked about employees instead of about "I" or "my"."""
    text = question or ""
    for pattern, replacement in _NEUTRAL:
        text = pattern.sub(replacement, text)
    return re.sub(r"\s{2,}", " ", text).strip()


def _chunk_key(doc):
    """Identity of one retrieved chunk, for de-duplication."""
    return (
        Path(doc.metadata.get("source", "?")).name,
        doc.metadata.get("page", 0),
        " ".join(doc.page_content.split())[:200],
    )


def retrieve_documents(retriever, question):
    """Retrieve the chunks the answer is written from.

    The diverse (MMR) retriever is good at covering different pages, but it
    also drops the single closest chunk when a page is already represented.
    For the leave entitlement table that was the one page stating the number:
    "How many sick leave days do I get?" retrieved the leave rules and the
    casual-leave rules but not the entitlement table, so the model had no
    number and refused, while "...are employees entitled to?" happened to
    keep the table. So the closest plain hits are merged in as well, and both
    sets are de-duplicated and capped.
    """
    docs = list(retriever.invoke(question))
    store = getattr(retriever, "vectorstore", None)
    if store is not None:
        try:
            closest = [doc for doc, _ in store.similarity_search_with_score(
                question, k=MAX_CONTEXT_CHUNKS
            )]
        except Exception:
            closest = []
        seen, merged = set(), []
        for doc in docs + closest:
            key = _chunk_key(doc)
            if key in seen:
                continue
            seen.add(key)
            merged.append(doc)
        docs = merged[:MAX_CONTEXT_CHUNKS]
    return docs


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

    # 3. A request for one person's own record never reaches retrieval or the
    #    model: the policy documents cannot answer it.
    if asks_for_personal_record(safe_question):
        info["personal_record"] = True
        return REFUSAL, [], info

    # 4. Retrieval + 5. grounded answer. The policy is asked about employees,
    #    so a first-person entitlement question is answered, not refused.
    asked = policy_question(safe_question)
    docs = retrieve_documents(retriever, asked)
    scores = _relevance_scores(retriever, asked, len(docs))
    answer = clean(llm_chain.invoke({"context": format_docs(docs), "question": asked}))
    if not answer:
        answer = REFUSAL

    return answer, citations_for(docs, answer, question, scores), info
