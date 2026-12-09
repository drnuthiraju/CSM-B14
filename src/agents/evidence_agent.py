
from __future__ import annotations

from src.rag.retriever import EvidenceRetriever
from src.rag.evidence_quality import clean_evidence


class EvidenceRetrievalAgent:

    def __init__(self, retriever: EvidenceRetriever):
        self.retriever = retriever

    def run(self, state):

        retrievals = {}

        for claim in state["claims"]:

            documents = self.retriever.retrieve(
                claim["text"]
            )

            documents = clean_evidence(documents)

            retrievals[claim["text"]] = [
                {
                    "text": doc.page_content,
                    "source_id": doc.metadata.get("source_id"),
                    "source": doc.metadata.get("source")
                }
                for doc in documents
            ]

        return {"retrievals": retrievals}
