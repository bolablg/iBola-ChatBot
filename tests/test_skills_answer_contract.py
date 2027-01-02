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
}


@pytest.fixture
def skills_chunks():
    return IntelligentChunker().chunk_document(
        (ROOT / "data" / SOURCE).read_text(), {"source": SOURCE}
    )


@pytest.fixture(scope="module")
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
        "skill-overview-001",
        "skill-overview-002",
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


def test_broad_skills_draft_uses_all_curated_labels_in_order_only_for_broad_requests():
    from langchain_core.documents import Document

    from app.services.evidence_policy import capability_summary_draft

    doc = Document(
        page_content="Bolaji's core professional skills are service design; research and analysis; and training.",
        metadata={
            "source": "05_skills_and_tools.txt",
            "section_header": "CAPABILITY SUMMARY IN ENGLISH:",
            "required_facet": "professional_capability_summary",
            "retain_requested_facet": True,
        },
    )
    broad = "List his key skills."
    assert capability_summary_draft([doc], broad).splitlines()[1:] == [
        "- service design",
        "- research and analysis",
        "- training",
    ]
    assert (
        capability_summary_draft([doc], "Which of his skills relate to logistics?")
        is None
    )
    assert (
        capability_summary_draft(
            [
                doc.model_copy(
                    update={"metadata": {**doc.metadata, "source": "different.txt"}}
                )
            ],
            broad,
        )
        is None
    )
    other = doc.model_copy(
        update={"page_content": doc.page_content.replace("training", "mentoring")}
    )
    assert capability_summary_draft([doc, other], broad) is None
