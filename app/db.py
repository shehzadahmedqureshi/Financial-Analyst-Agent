from __future__ import annotations

import json
import uuid
from contextlib import contextmanager
from datetime import datetime
from typing import Any, Dict, Optional

from sqlalchemy import (
    JSON,
    Column,
    DateTime,
    Enum as SAEnum,
    ForeignKey,
    Integer,
    String,
    Text,
    create_engine,
)
from sqlalchemy.orm import declarative_base, relationship, scoped_session, sessionmaker

from .config import settings
from .schemas import RunStatus


engine = create_engine(f"sqlite:///{settings.sqlite_path}", connect_args={"check_same_thread": False})
SessionLocal = scoped_session(sessionmaker(bind=engine, autoflush=False, autocommit=False))
Base = declarative_base()


class Run(Base):
    __tablename__ = "runs"

    id = Column(String, primary_key=True, default=lambda: str(uuid.uuid4()))
    question = Column(Text, nullable=False)
    status = Column(SAEnum(RunStatus), nullable=False, default=RunStatus.pending)
    last_node = Column(String, nullable=True)
    state_json = Column(JSON, nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow, nullable=False)

    answer = relationship("Answer", uselist=False, back_populates="run", cascade="all, delete-orphan")
    logs = relationship("NodeLog", back_populates="run", cascade="all, delete-orphan")


class NodeLog(Base):
    __tablename__ = "node_logs"

    id = Column(Integer, primary_key=True, autoincrement=True)
    run_id = Column(String, ForeignKey("runs.id"), index=True, nullable=False)
    node = Column(String, nullable=False)
    start_ts = Column(DateTime, nullable=False)
    end_ts = Column(DateTime, nullable=False)
    latency_ms = Column(Integer, nullable=False)
    retries = Column(Integer, nullable=False, default=0)
    success = Column(Integer, nullable=False, default=1)
    error_message = Column(Text, nullable=True)

    run = relationship("Run", back_populates="logs")


class Answer(Base):
    __tablename__ = "answers"

    id = Column(Integer, primary_key=True, autoincrement=True)
    run_id = Column(String, ForeignKey("runs.id"), unique=True, nullable=False)
    payload_json = Column(JSON, nullable=False)
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)

    run = relationship("Run", back_populates="answer")


def init_db() -> None:
    Base.metadata.create_all(bind=engine)


@contextmanager
def db_session():
    session = SessionLocal()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()

# Ensure tables exist on import (useful for tests and scripts)
try:
    init_db()
except Exception:
    # Defer to app startup if creation failed for any reason
    pass

