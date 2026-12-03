"""Typed records for questions and pages."""

from typing import NamedTuple

from pydantic import BaseModel


class PageKey(NamedTuple):
    """A page in the corpus. `page` is 0-indexed, matching the PDF page order."""

    doc_id: str
    page: int


class Query(BaseModel):
    query_id: int
    text: str
    answer: str
    query_types: list[str]
    query_type_for_generation: str
    query_format: str
    content_type: list[str]
    source_type: str
    generator: str  # "human" or a synthetic pipeline name


class Page(BaseModel):
    corpus_id: int
    doc_id: str
    page: int
    markdown: str

    @property
    def key(self) -> PageKey:
        return PageKey(self.doc_id, self.page)
