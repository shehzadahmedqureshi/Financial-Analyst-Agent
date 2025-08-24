from __future__ import annotations

import threading
from fastapi import FastAPI, HTTPException
from fastapi.responses import ORJSONResponse

from contextlib import asynccontextmanager

from .config import settings
from .db import init_db, db_session, Run, Answer
from .schemas import CreateRunRequest, CreateRunResponse, RunStatus, RunStatusResponse, AnswerResponse, AnswerPayload
from .graph import run_graph


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup
    init_db()
    with db_session() as s:
        pending = s.query(Run).filter(Run.status.in_([RunStatus.pending, RunStatus.running]))
        for run in pending:
            _start_background(run.id, run.question)
    yield
    # Shutdown logic (if needed) goes here


app = FastAPI(title="Mini Analyst Agent", default_response_class=ORJSONResponse, lifespan=lifespan)


def _start_background(run_id: str, question: str) -> None:
    t = threading.Thread(target=run_graph, args=(run_id, question), daemon=True)
    t.start()


@app.post("/runs", response_model=CreateRunResponse)
def create_run(req: CreateRunRequest):
    with db_session() as s:
        run = Run(question=req.question, status=RunStatus.pending)
        s.add(run)
        s.flush()
        run_id = run.id
    _start_background(run_id, req.question)
    return CreateRunResponse(id=run_id, status=RunStatus.running)


@app.get("/runs/{run_id}", response_model=RunStatusResponse)
def get_run(run_id: str):
    with db_session() as s:
        run = s.get(Run, run_id)
        if not run:
            raise HTTPException(status_code=404, detail="Run not found")
        return RunStatusResponse(id=run.id, status=run.status, last_node=run.last_node)


@app.get("/answer/{run_id}", response_model=AnswerResponse)
def get_answer(run_id: str):
    with db_session() as s:
        run = s.get(Run, run_id)
        if not run:
            raise HTTPException(status_code=404, detail="Run not found")
        ans = s.query(Answer).filter(Answer.run_id == run_id).first()
        payload = None
        if ans:
            payload = AnswerPayload(**ans.payload_json)
        return AnswerResponse(id=run.id, status=run.status, answer=payload)


