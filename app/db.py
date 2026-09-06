"""SQLAlchemy 数据层:文档去重表 + 引擎/会话工厂。

对话历史由 LangGraph 检查点(SQLite)持久化,见 app/history.py,
本模块只保留知识库去重所需的表。线程安全策略:
每次操作通过 session_factory 新开 Session,不跨请求共享;
引擎 check_same_thread=False 允许 asyncio.to_thread 线程池复用。
"""
from datetime import datetime
from pathlib import Path

from sqlalchemy import String, Text, create_engine
from sqlalchemy.engine import Engine
from sqlalchemy.orm import (
    DeclarativeBase,
    Mapped,
    mapped_column,
    Session,
    sessionmaker,
)


class Base(DeclarativeBase):
    """所有 ORM 模型的基类。"""


class DocumentHash(Base):
    """文档去重表:sha256 唯一索引。"""

    __tablename__ = "document_hashes"

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    sha256: Mapped[str] = mapped_column(String(64), unique=True, index=True)
    filename: Mapped[str] = mapped_column(String(255))
    chunk_count: Mapped[int] = mapped_column(default=0)
    created_at: Mapped[datetime] = mapped_column(default=datetime.now)


class ParentChunk(Base):
    """父块表:只保存完整父块文本,不参与向量化。

    子块(向量库中的索引块)通过 metadata.parent_chunk_id 关联到这里,
    检索命中子块后再取回完整父块喂给 LLM。
    """

    __tablename__ = "parent_chunks"

    id: Mapped[str] = mapped_column(String(128), primary_key=True)
    sha256: Mapped[str] = mapped_column(String(64), index=True)
    source: Mapped[str] = mapped_column(String(255))
    content: Mapped[str] = mapped_column(Text)


def create_db_engine(sqlite_path: Path) -> Engine:
    """SQLite 引擎。Windows 下用 as_posix() 生成 sqlite:///D:/... 绝对路径 URL。"""
    sqlite_path.parent.mkdir(parents=True, exist_ok=True)
    return create_engine(
        f"sqlite:///{sqlite_path.as_posix()}",
        connect_args={"check_same_thread": False, "timeout": 30},
    )


def init_db(engine: Engine) -> None:
    """建表(幂等)。"""
    Base.metadata.create_all(engine)


def build_session_factory(engine: Engine) -> sessionmaker[Session]:
    """每次操作新开会话的工厂。"""
    return sessionmaker(bind=engine, expire_on_commit=False)
