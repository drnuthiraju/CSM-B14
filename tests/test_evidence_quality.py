
from langchain_core.documents import Document

from src.rag.evidence_quality import (
    validate_document,
    clean_evidence
)


def test_valid_document():

    document = Document(
        page_content="Earth revolves around the Sun.",
        metadata={
            "source_id": "source_1",
            "source": "RAGTruth"
        }
    )

    assert validate_document(document)


def test_missing_metadata():

    document = Document(
        page_content="Some evidence",
        metadata={}
    )

    assert not validate_document(document)


def test_empty_document():

    document = Document(
        page_content="   ",
        metadata={
            "source_id": "source_1",
            "source": "RAGTruth"
        }
    )

    assert not validate_document(document)


def test_duplicate_documents():

    documents = [
        Document(
            page_content="Earth revolves around the Sun.",
            metadata={
                "source_id": "1",
                "source": "RAGTruth"
            }
        ),
        Document(
            page_content=" earth revolves around the sun. ",
            metadata={
                "source_id": "2",
                "source": "RAGTruth"
            }
        )
    ]

    result = clean_evidence(documents)

    assert len(result) == 1
