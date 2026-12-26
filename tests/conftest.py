"""Shared test setup.

Two things happen before any test module is imported:

* the audit log is pointed at a temporary folder, so tests never write into
  the repo's logs/ directory;
* the sample database is pointed at a temporary file, so the tests always
  start from a freshly built copy of sql/schema.sql + sql/seed.sql.

The fake retriever and fake LLM chain below stand in for FAISS and Groq. That
is what makes the suite run offline in about a second: no API key, no model
download, no network.
"""

import os
import tempfile
from pathlib import Path

_TMP = Path(tempfile.mkdtemp(prefix="zyro-tests-"))
os.environ["GUARDRAIL_LOG_DIR"] = str(_TMP / "logs")
os.environ["SAMPLE_DB_PATH"] = str(_TMP / "sample_hr.db")
os.environ.pop("DATABASE_URL", None)  # tests always use the SQLite sample
os.environ.pop("ZYRO_DATABASE_URL", None)
os.environ.pop("ZYRO_DB_SCHEMA", None)

import pytest  # noqa: E402


class FakeDoc:
    """Looks like a LangChain Document, which is all the RAG code touches."""

    def __init__(self, content, source, page):
        self.page_content = content
        self.metadata = {"source": source, "page": page}


class FakeRetriever:
    def __init__(self, docs):
        self.docs = docs
        self.queries = []

    def invoke(self, query):
        self.queries.append(query)
        return self.docs


class FakeChain:
    """Stands in for the Groq chain. Records what it was asked."""

    def __init__(self, answer):
        self.answer = answer
        self.calls = []

    def invoke(self, inputs):
        self.calls.append(inputs)
        return self.answer


@pytest.fixture
def leave_docs():
    return [
        FakeDoc("18 days of earned leave per calendar year.", "/repo/02_Leave_Policy.pdf", 2),
        FakeDoc("Earned leave may be carried forward up to 45 days.", "/repo/02_Leave_Policy.pdf", 3),
    ]


@pytest.fixture
def retriever_factory():
    return FakeRetriever


@pytest.fixture
def chain_factory():
    return FakeChain
