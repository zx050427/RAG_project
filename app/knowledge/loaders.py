"""文档解析器。"""

import hashlib
import io
from pathlib import Path
from typing import Callable

SUPPORTED_EXTENSIONS = ("txt", "md", "markdown", "pdf", "docx")


class UnsupportedFileTypeError(ValueError):
    """不支持的扩展名。"""


def _load_plain_text(content: bytes) -> str:
    return content.decode("utf-8")


def _load_pdf(content: bytes) -> str:
    from pypdf import PdfReader

    reader = PdfReader(io.BytesIO(content))
    return "\n".join((page.extract_text() or "") for page in reader.pages)


def _load_docx(content: bytes) -> str:
    from docx import Document

    doc = Document(io.BytesIO(content))
    return "\n".join(p.text for p in doc.paragraphs)


LOADERS: dict[str, Callable[[bytes], str]] = {
    "txt": _load_plain_text,
    "md": _load_plain_text,
    "markdown": _load_plain_text,
    "pdf": _load_pdf,
    "docx": _load_docx,
}


def extract_text(filename: str, content: bytes) -> str:
    ext = Path(filename).suffix.lower().lstrip(".")
    if ext not in LOADERS:
        raise UnsupportedFileTypeError(
            f"不支持的文件类型: {ext}(支持: {', '.join(SUPPORTED_EXTENSIONS)})"
        )
    return LOADERS[ext](content)


def sha256_of(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()
