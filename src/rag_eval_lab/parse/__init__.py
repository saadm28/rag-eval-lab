"""PDF parsers. Every parser returns one ParsedPage per PDF page (0-indexed)."""

from rag_eval_lab.parse.base import ParsedDoc, ParsedPage, Parser, parse_corpus

PARSERS = ("vidore_md", "pymupdf4llm", "docling")


def get_parser(name: str) -> Parser:
    if name == "vidore_md":
        from rag_eval_lab.parse.vidore import VidoreMarkdownParser

        return VidoreMarkdownParser()
    if name == "pymupdf4llm":
        from rag_eval_lab.parse.pymupdf import PyMuPDF4LLMParser

        return PyMuPDF4LLMParser()
    if name == "docling":
        from rag_eval_lab.parse.docling import DoclingParser

        return DoclingParser()
    raise ValueError(f"unknown parser {name!r}; choose from {PARSERS}")


__all__ = ["PARSERS", "ParsedDoc", "ParsedPage", "Parser", "get_parser", "parse_corpus"]
