"""Exercise capability evidence and the explicit skills-oracle revision."""

import json
from pathlib import Path

import pytest

from pipeline.chunker import IntelligentChunker
from scripts.run_eval import check_facts

ROOT = Path(__file__).resolve().parents[1]
SOURCE = "05_skills_and_tools.txt"
MAIN = "CORE SKILLS AND CAPABILITIES:"
ADDITIONAL = "ADDITIONAL SKILLS:"
SUMMARIES = {
    "CAPABILITY SUMMARY IN ENGLISH:",
    "COMPETENCES PROFESSIONNELLES EN FRANCAIS:",
}


@pytest.fixture
def skills_chunks():
    return IntelligentChunker().chunk_document(
        (ROOT / "data" / SOURCE).read_text(), {"source": SOURCE}
    )


@pytest.fixture
def lexical_search():
    from app.services.advanced_rag import BM25Index

    documents = []
    chunker = IntelligentChunker()
    for path in sorted((ROOT / "data").glob("*.txt")):
        documents.extend(
            chunker.chunk_document(path.read_text(), {"source": path.name})
        )
    index = BM25Index()
    index.build(documents)
    return index


def test_capability_evidence_does_not_mix_in_technology_entries(skills_chunks):
    selected = [
        doc
        for doc in skills_chunks
        if doc.metadata["section_header"] in {MAIN, ADDITIONAL}
    ]
    assert {doc.metadata["section_header"] for doc in selected} == {MAIN, ADDITIONAL}
    for document in selected:
        assert "Python" not in document.page_content
        assert "BigQuery" not in document.page_content
        assert "Used at:" not in document.page_content
    languages = next(
        d
        for d in skills_chunks
        if d.metadata["section_header"] == "PROGRAMMING LANGUAGES:"
    )
    assert "Primary programming language: Python" in languages.page_content
    assert "SQL (advanced, 10+ years)" in languages.page_content


@pytest.mark.parametrize(
    "question",
    [
        "What are Bolaji's top skills?",
        "What are Bolaji's key skills?",
        "Summarize his main professional capabilities.",
        "Quelles sont ses compétences principales ?",
        "Quelles sont ses compétences ?",
    ],
)
def test_real_lexical_retrieval_finds_capability_evidence(lexical_search, question):
    result = lexical_search.search(question, top_k=8)
    assert any(
        doc.metadata["source"] == SOURCE
        and doc.metadata["section_header"] in {MAIN, *SUMMARIES}
        for doc, _score in result
    )


@pytest.mark.parametrize(
    "question,terms",
    [
        ("What other professional capabilities does Bolaji have?", ("leadership",)),
        (
            "Which tools support Bolaji's pipeline orchestration?",
            ("Apache Airflow",),
        ),
        ("Which programming languages does Bolaji use?", ("Python", "SQL")),
        ("Which tools support AI applications and APIs?", ("FastAPI",)),
    ],
)
def test_followup_evidence_and_technology_context_remain_retrievable(
    lexical_search, question, terms
):
    text = "\n".join(
        d.page_content for d, _ in lexical_search.search(question, top_k=8)
    )
    assert all(term in text for term in terms)


def test_technology_ownership_and_transfer_limits_survive_chunking(skills_chunks):
    text = "\n".join(d.page_content for d in skills_chunks)
    assert "does not establish sole implementation" in text
    assert "comparison does not establish direct dbt use" in text
    assert "does not establish Power BI, DAX, or Tableau production use" in text


@pytest.mark.parametrize(
    "case_id",
    [
        "skill-001",
        "skill-001-fr",
        "skill-overview-001",
        "skill-overview-002",
        "skill-overview-001-fr",
    ],
)
def test_revised_oracle_requires_capabilities_not_a_tool_inventory(case_id):
    rows = [
        json.loads(line)
        for line in (ROOT / "eval/golden.jsonl").read_text().splitlines()
    ]
    row = next(r for r in rows if r["id"] == case_id)
    assert check_facts(row["gold"], row)[0]
    assert not check_facts(
        "Python, SQL, BigQuery, Apache Airflow, Dataform and FastAPI.", row
    )[0]
    assert not check_facts("He has many professional skills.", row)[0]
