"""pytest 公共夹具:全部离线,数据落在临时目录,不触碰项目真实数据。"""
import os
import sys
from pathlib import Path

# 关闭 chromadb 遥测,避免测试期联网
os.environ.setdefault("ANONYMIZED_TELEMETRY", "False")

import pytest
import pytest_asyncio
from langchain_core.embeddings import FakeEmbeddings
from langchain_core.language_models.fake_chat_models import FakeListChatModel

# 保证 app 包可导入(pytest.ini 已设 pythonpath=.,此处双保险)
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import Settings
from app.db import build_session_factory, create_db_engine, init_db
from app.history import build_checkpointer
from app.monitoring import monitoring_service
from app.vector_store import build_vector_store


@pytest.fixture
def tmp_settings(tmp_path) -> Settings:
    """全部数据落在临时目录的配置。"""
    return Settings(
        _env_file=None,
        dashscope_api_key="test-key",
        data_dir=tmp_path / "data",
        chroma_persist_dir=tmp_path / "data" / "chroma_db",
        sqlite_path=tmp_path / "data" / "chat_history.db",
        log_dir=tmp_path / "logs",
        api_key="",
    )


@pytest.fixture
def session_factory(tmp_settings):
    """临时 SQLite 会话工厂(文档去重表)。"""
    engine = create_db_engine(tmp_settings.sqlite_path)
    init_db(engine)
    yield build_session_factory(engine)
    engine.dispose()


@pytest.fixture
def vector_store(tmp_settings):
    """临时 Chroma(16 维 FakeEmbeddings,免联网)。"""
    return build_vector_store(tmp_settings, FakeEmbeddings(size=16))


@pytest_asyncio.fixture
async def checkpointer(tmp_settings):
    """临时异步检查点保存器(LangGraph SQLite)。"""
    conn, saver = await build_checkpointer(tmp_settings.sqlite_path)
    yield saver
    await conn.close()


@pytest.fixture
def fake_model() -> FakeListChatModel:
    """固定回答的假模型。"""
    return FakeListChatModel(responses=["测试回答"])
