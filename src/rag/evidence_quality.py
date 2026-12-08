
from __future__ import annotations

import re

from langchain_core.documents import Document


def validate_document(document: Document) -> bool:
    """
    Check whether a retrieved document has
    usable content and source metadata.
    """

    if not isinstance(document, Document):
        return False

    if not document.page_content.strip():
        return False

    metadata = document.metadata or {}

    if not metadata.get("source_id"):
        return False

    if not metadata.get("source"):
        return False

    return True


def normalize_text(text: str) -> str:
    """
    Normalize text for duplicate detection.
    """

    return re.sub(
        r"\s+",
        " ",
        text.strip().lower()
    )


def clean_evidence(
    documents: list[Document]
) -> list[Document]:
    """
    Remove invalid and duplicate evidence.

    Preserve the first occurrence of each
    normalized passage.
    """

    unique_documents = []
    seen = set()

    for document in documents:

        if not validate_document(document):
            continue

        key = normalize_text(document.page_content)

        if key in seen:
            continue

        seen.add(key)
        unique_documents.append(document)

    return unique_documents
