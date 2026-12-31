"""Pure-stdlib loaders extracting plain text from TXT, HTML, and DOCX resumes."""

from __future__ import annotations

from dataclasses import dataclass, field
from html.parser import HTMLParser
import io
from pathlib import Path
import re
from typing import Dict, List, Optional, Protocol
import xml.etree.ElementTree as ET
import zipfile

from hirelens.core.cache import content_hash

_BLANK_LINES_RE = re.compile(r"\n{3,}")
_WORD_NS = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
_BLOCK_TAGS = {"p", "div", "section", "article", "header", "footer", "tr", "h1", "h2", "h3", "h4", "h5", "h6", "br"}
_SKIP_TAGS = {"script", "style", "noscript", "head", "svg"}


class LoaderError(Exception):
    """Base error raised while reading or decoding a resume file."""


class UnsupportedFormatError(LoaderError):
    """Raised when no loader supports a file extension or byte signature."""


@dataclass(frozen=True)
class LoadedDocument:
    """Normalized plain-text payload returned by a document loader."""

    text: str
    content_type: str
    source_path: Optional[str]
    checksum: str
    metadata: Dict[str, str] = field(default_factory=dict)


class DocumentLoader(Protocol):
    """Protocol for byte/path resume loaders."""

    supported_extensions: tuple[str, ...]

    def load_bytes(self, data: bytes, *, source_path: Optional[str] = None) -> LoadedDocument:
        ...


def _clean_text(text: str) -> str:
    normalized = text.replace("\r\n", "\n").replace("\r", "\n").replace("\xa0", " ")
    lines = [line.rstrip() for line in normalized.split("\n")]
    return _BLANK_LINES_RE.sub("\n\n", "\n".join(lines)).strip()


class TXTLoader:
    """Decode plain-text and Markdown resumes with multi-encoding fallback."""

    supported_extensions = (".txt", ".md", ".text")

    def load_bytes(self, data: bytes, *, source_path: Optional[str] = None) -> LoadedDocument:
        decoded: Optional[str] = None
        used_encoding = "utf-8"
        for encoding in ("utf-8-sig", "utf-8", "utf-16", "latin-1"):
            try:
                decoded = data.decode(encoding)
                used_encoding = encoding
                break
            except UnicodeDecodeError:
                continue
        if decoded is None:
            raise LoaderError("Unable to decode text payload with supported encodings")
        cleaned = _clean_text(decoded)
        return LoadedDocument(
            text=cleaned,
            content_type="text/plain",
            source_path=source_path,
            checksum=content_hash(cleaned),
            metadata={"encoding": used_encoding},
        )


class _ResumeHTMLParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._chunks: List[str] = []
        self._skip_depth = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, Optional[str]]]) -> None:
        low = tag.lower()
        if low in _SKIP_TAGS:
            self._skip_depth += 1
            return
        if self._skip_depth:
            return
        if low == "li":
            self._chunks.append("\n- ")
        elif low in _BLOCK_TAGS:
            self._chunks.append("\n")

    def handle_endtag(self, tag: str) -> None:
        low = tag.lower()
        if low in _SKIP_TAGS and self._skip_depth > 0:
            self._skip_depth -= 1
            return
        if not self._skip_depth and low in _BLOCK_TAGS:
            self._chunks.append("\n")

    def handle_data(self, data: str) -> None:
        if not self._skip_depth and data:
            self._chunks.append(data)

    def text(self) -> str:
        return _clean_text("".join(self._chunks))


class HTMLLoader:
    """Extract clean readable text from HTML resumes using stdlib ``html.parser``."""

    supported_extensions = (".html", ".htm")

    def load_bytes(self, data: bytes, *, source_path: Optional[str] = None) -> LoadedDocument:
        parser = _ResumeHTMLParser()
        try:
            raw = data.decode("utf-8-sig", errors="replace")
            parser.feed(raw)
            parser.close()
        except Exception as exc:
            raise LoaderError(f"Failed to parse HTML document: {exc}") from exc
        cleaned = parser.text()
        return LoadedDocument(
            text=cleaned,
            content_type="text/html",
            source_path=source_path,
            checksum=content_hash(cleaned),
        )


class DOCXLoader:
    """Extract paragraphs and table cells from OOXML ``.docx`` archives."""

    supported_extensions = (".docx",)

    def _paragraph_text(self, elem: ET.Element) -> str:
        parts: List[str] = []
        for node in elem.iter():
            if node.tag == f"{_WORD_NS}t" and node.text:
                parts.append(node.text)
            elif node.tag == f"{_WORD_NS}tab":
                parts.append("\t")
            elif node.tag == f"{_WORD_NS}br":
                parts.append("\n")
        return "".join(parts).strip()

    def load_bytes(self, data: bytes, *, source_path: Optional[str] = None) -> LoadedDocument:
        try:
            with zipfile.ZipFile(io.BytesIO(data)) as archive:
                if "word/document.xml" not in archive.namelist():
                    raise LoaderError("DOCX archive is missing word/document.xml")
                xml_bytes = archive.read("word/document.xml")
        except zipfile.BadZipFile as exc:
            raise LoaderError(f"Invalid DOCX archive: {exc}") from exc

        try:
            root = ET.fromstring(xml_bytes)
        except ET.ParseError as exc:
            raise LoaderError(f"Malformed word/document.xml: {exc}") from exc

        lines: List[str] = []
        for para in root.iter(f"{_WORD_NS}p"):
            text = self._paragraph_text(para)
            if text:
                lines.append(text)
        cleaned = _clean_text("\n".join(lines))
        return LoadedDocument(
            text=cleaned,
            content_type="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            source_path=source_path,
            checksum=content_hash(cleaned),
        )


class ResumeLoaderRegistry:
    """Dispatch path or raw byte loading to registered format loaders."""

    def __init__(self) -> None:
        self._loaders: Dict[str, DocumentLoader] = {}
        self.register(TXTLoader())
        self.register(HTMLLoader())
        self.register(DOCXLoader())

    def register(self, loader: DocumentLoader) -> None:
        for ext in loader.supported_extensions:
            self._loaders[ext.lower()] = loader

    def load_path(self, path: str | Path) -> LoadedDocument:
        target = Path(path)
        ext = target.suffix.lower()
        loader = self._loaders.get(ext)
        if loader is None:
            raise UnsupportedFormatError(f"Unsupported resume format: {ext!r}")
        return loader.load_bytes(target.read_bytes(), source_path=str(target))

    def load_bytes(self, data: bytes, *, filename: Optional[str] = None) -> LoadedDocument:
        if filename:
            ext = Path(filename).suffix.lower()
            if ext in self._loaders:
                return self._loaders[ext].load_bytes(data, source_path=filename)
        if data[:2] == b"PK":
            return DOCXLoader().load_bytes(data, source_path=filename)
        head = data[:256].lstrip().lower()
        if head.startswith((b"<!doctype html", b"<html", b"<body", b"<div")):
            return HTMLLoader().load_bytes(data, source_path=filename)
        return TXTLoader().load_bytes(data, source_path=filename)
