"""知识库入库测试:解析、去重、切分(全离线)。"""
import asyncio
import io

import pytest

from app.knowledge import (
    KnowledgeService,
    UnsupportedFileTypeError,
    build_splitter,
    extract_text,
)
from app.db import ParentChunk


@pytest.fixture
def knowledge_service(tmp_settings, vector_store, session_factory):
    return KnowledgeService(
        vector_store=vector_store,
        splitter=build_splitter(
            tmp_settings.chunk_size,
            tmp_settings.chunk_overlap,
            tmp_settings.separators,
        ),
        session_factory=session_factory,
        max_split_chars=tmp_settings.max_split_chars,
    )


def _ingest(svc, filename, content: bytes):
    return asyncio.run(svc.ingest(filename, content))


def test_ingest_created(knowledge_service, vector_store):
    result = _ingest(
        knowledge_service, "测试.txt", "这是知识库文档内容".encode("utf-8")
    )
    assert result.status == "created"
    assert result.chunk_count == 1  # 短文本不切分
    assert vector_store._collection.count() == 1


def test_ingest_duplicate(knowledge_service, vector_store):
    content = "这是知识库文档内容".encode("utf-8")
    first = _ingest(knowledge_service, "测试.txt", content)
    assert first.status == "created"

    second = _ingest(knowledge_service, "换个名字.txt", content)
    assert second.status == "duplicate"
    assert second.message == "[Repeat] 内容已存在知识库"
    assert vector_store._collection.count() == 1  # 未重复入库


def test_ingest_large_text_splits(knowledge_service):
    long_text = "这是知识库文档内容。" * 120  # 1200 字,超过 max_split_chars=1000
    result = _ingest(knowledge_service, "长文档.txt", long_text.encode("utf-8"))
    assert result.status == "created"
    assert result.chunk_count > 1


def test_unsupported_extension():
    with pytest.raises(UnsupportedFileTypeError):
        extract_text("数据.xyz", b"whatever")


def test_pdf_extract_does_not_crash():
    from pypdf import PdfWriter

    writer = PdfWriter()
    writer.add_blank_page(width=200, height=200)
    buf = io.BytesIO()
    writer.write(buf)
    text = extract_text("空白.pdf", buf.getvalue())
    assert isinstance(text, str)  # 空白页无文本,返回空串但不报错


def test_docx_extract_roundtrip():
    from docx import Document

    doc = Document()
    doc.add_paragraph("中文段落一")
    doc.add_paragraph("中文段落二")
    buf = io.BytesIO()
    doc.save(buf)

    text = extract_text("示例.docx", buf.getvalue())
    assert "中文段落一" in text
    assert "中文段落二" in text


def test_list_documents(knowledge_service):
    _ingest(knowledge_service, "a.txt", "知识库文档内容".encode("utf-8"))
    _ingest(knowledge_service, "b.txt", "另一段内容".encode("utf-8"))

    docs = knowledge_service.list_documents()
    assert len(docs) == 2
    assert docs[0].filename == "b.txt"  # 最新入库在前
    assert docs[1].filename == "a.txt"
    for d in docs:
        assert d.sha256 and d.chunk_count > 0


def test_delete_document(knowledge_service, vector_store):
    _ingest(knowledge_service, "a.txt", "知识库文档内容".encode("utf-8"))
    docs = knowledge_service.list_documents()
    sha = docs[0].sha256
    assert vector_store._collection.count() == 1

    assert knowledge_service.delete_document(sha) is True
    assert vector_store._collection.count() == 0
    assert knowledge_service.list_documents() == []


def test_delete_document_missing(knowledge_service):
    assert knowledge_service.delete_document("不存在的指纹") is False


def test_parent_child_ingest_stores_parent_and_indexes_child(
    tmp_settings, vector_store, session_factory
):
    service = KnowledgeService(
        vector_store=vector_store,
        splitter=build_splitter(
            tmp_settings.child_chunk_size,
            tmp_settings.child_chunk_overlap,
            tmp_settings.separators,
        ),
        session_factory=session_factory,
        max_split_chars=tmp_settings.max_split_chars,
        parent_splitter=build_splitter(
            tmp_settings.parent_chunk_size,
            tmp_settings.parent_chunk_overlap,
            tmp_settings.separators,
        ),
    )
    text = "这是完整的父块条款，用来验证父块回溯。"

    result = asyncio.run(service.ingest("条款.txt", text.encode("utf-8")))

    assert result.status == "created"
    assert result.chunk_count == 1
    assert vector_store._collection.count() == 1

    with session_factory() as session:
        parent = session.get(ParentChunk, f"{result.sha256}-p0")
        assert parent is not None
        assert parent.content == text
        child_data = vector_store._collection.get(include=["metadatas"])
        assert child_data["metadatas"][0]["parent_chunk_id"] == parent.id


def test_parent_child_long_text_creates_multiple_children(
    tmp_settings, vector_store, session_factory
):
    service = KnowledgeService(
        vector_store=vector_store,
        splitter=build_splitter(12, 0, ["\n", "。", " "]),
        session_factory=session_factory,
        max_split_chars=tmp_settings.max_split_chars,
        parent_splitter=build_splitter(80, 0, ["\n", "。", " "]),
    )
    text = "第一条款完整内容。" * 8

    result = asyncio.run(service.ingest("长条款.txt", text.encode("utf-8")))

    assert result.status == "created"
    assert result.chunk_count > 1
    assert vector_store._collection.count() == result.chunk_count
    with session_factory() as session:
        assert session.query(ParentChunk).count() >= 1
