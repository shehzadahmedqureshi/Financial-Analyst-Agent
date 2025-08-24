from __future__ import annotations

import time
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Dict, List, Optional

from tenacity import retry, stop_after_attempt, wait_exponential

from .db import db_session, NodeLog, Run, Answer
from .schemas import AnswerPayload, StructuredFact, SourceRef, ValidatorMessage, RunStatus
from .retriever import retrieve
from langgraph.graph import StateGraph, END
from .extractors import extract_facts_from_chunks
from .validators import validate_facts, validate_answer_relevance


@dataclass
class GraphState:
    question: str
    retrieved: List[Dict[str, Any]]
    facts: List[StructuredFact]
    validations: List[ValidatorMessage]
    answer_text: Optional[str]


def _log_node(run_id: str, node: str, start_ts: float, retries: int, success: bool, error_message: Optional[str] = None) -> None:
    end_ts = time.time()
    with db_session() as s:
        s.add(NodeLog(
            run_id=run_id,
            node=node,
            start_ts=datetime.fromtimestamp(start_ts),
            end_ts=datetime.fromtimestamp(end_ts),
            latency_ms=int((end_ts - start_ts) * 1000),
            retries=retries,
            success=1 if success else 0,
            error_message=error_message,
        ))


def _update_run(run_id: str, status: RunStatus, last_node: Optional[str] = None, state: Optional[GraphState] = None) -> None:
    with db_session() as s:
        run = s.get(Run, run_id)
        if not run:
            return
        run.status = status
        if last_node is not None:
            run.last_node = last_node
        if state is not None:
            run.state_json = {
                "question": state.question,
                "retrieved": state.retrieved,
                "facts": [f.model_dump() for f in state.facts],
                "validations": [v.model_dump() for v in state.validations],
                "answer_text": state.answer_text,
            }


def node_doc_retriever(state: GraphState, run_id: str, retries: int = 0) -> GraphState:
    start = time.time()
    try:
        results = retrieve(state.question, k=8, domain="internal")
        state.retrieved = results
        _update_run(run_id, RunStatus.running, last_node="doc_retriever", state=state)
        _log_node(run_id, "doc_retriever", start, retries, True)
        return state
    except Exception as e:
        _log_node(run_id, "doc_retriever", start, retries, False, str(e))
        raise


def node_structured_extractor(state: GraphState, run_id: str, retries: int = 0) -> GraphState:
    start = time.time()
    try:
        state.facts = extract_facts_from_chunks(state.question, state.retrieved)
        _update_run(run_id, RunStatus.running, last_node="structured_extractor", state=state)
        _log_node(run_id, "structured_extractor", start, retries, True)
        return state
    except Exception as e:
        _log_node(run_id, "structured_extractor", start, retries, False, str(e))
        raise


def node_validator(state: GraphState, run_id: str, retries: int = 0) -> GraphState:
    start = time.time()
    try:
        # Validate fact quality and structure
        fact_validations = validate_facts(state.facts)
        
        # Validate if facts actually answer the question
        relevance_validations = validate_answer_relevance(state.question, state.facts)
        
        # Combine all validations
        state.validations = fact_validations + relevance_validations
        
        _update_run(run_id, RunStatus.running, last_node="validator", state=state)
        _log_node(run_id, "validator", start, retries, True)
        return state
    except Exception as e:
        _log_node(run_id, "validator", start, retries, False, str(e))
        raise


def node_web_fetch(state: GraphState, run_id: str, retries: int = 0) -> GraphState:
    start = time.time()
    try:
        # Only fetch for questions that imply web context
        q = state.question.lower()
        needs_web = (
            any(kw in q for kw in ["eu market", "press release", "outlook", "web"]) 
            or ("cagr" in q and any(y in q for y in ["2025", "2026", "2027"]))
        )
        if needs_web:
            web_results = retrieve(state.question, k=4, domain="web")
            # Merge while avoiding duplicates by path+chunk
            seen = {(r["path"], r["chunk_index"]) for r in state.retrieved}
            for r in web_results:
                key = (r["path"], r["chunk_index"])
                if key not in seen:
                    state.retrieved.append(r)
                    seen.add(key)
        _update_run(run_id, RunStatus.running, last_node="web_fetch", state=state)
        _log_node(run_id, "web_fetch", start, retries, True)
        return state
    except Exception as e:
        _log_node(run_id, "web_fetch", start, retries, False, str(e))
        raise


def node_compose_answer(state: GraphState, run_id: str, retries: int = 0) -> GraphState:
    start = time.time()
    try:
        # Compose answer based on the specific question asked
        question_lower = state.question.lower()
        parts: List[str] = []
        
        # Check if question is about competitors
        if any(word in question_lower for word in ["competitor", "competition", "rival"]):
            comps = sorted({f.company for f in state.facts if f.metric == "competitor" and f.company})
            if comps:
                # Try to find context about why these are "top" competitors
                competitor_context = []
                for comp in comps[:3]:
                    # Look for any additional info about this competitor
                    comp_facts = [f for f in state.facts if f.company == comp and f.metric != "competitor"]
                    if comp_facts:
                        # Add context if available
                        context_parts = []
                        for fact in comp_facts:
                            if fact.value and fact.period:
                                context_parts.append(f"{fact.value} {fact.unit or ''} in {fact.period}")
                        if context_parts:
                            competitor_context.append(f"{comp} ({', '.join(context_parts)})")
                        else:
                            competitor_context.append(comp)
                    else:
                        competitor_context.append(comp)
                
                if competitor_context:
                    parts.append(f"Top competitors identified: {', '.join(competitor_context)}.")
                else:
                    parts.append(f"Top competitors: {', '.join(comps[:3])}.")
            else:
                parts.append("No competitors found in the available data.")
        
        # Check if question is about financials/revenue
        elif any(word in question_lower for word in ["revenue", "financial", "earnings", "growth"]):
            rev = next((f for f in state.facts if f.metric == "revenue" and f.period == "2023"), None)
            yoy = next((f for f in state.facts if f.metric == "yoy_growth"), None)
            if rev and yoy:
                parts.append(f"Company X 2023 revenue: {rev.value} {rev.unit}. YoY vs 2022: {yoy.value}%.")
            elif rev:
                parts.append(f"Company X 2023 revenue: {rev.value} {rev.unit}.")
        
        # Check if question is about churn
        elif any(word in question_lower for word in ["churn", "retention", "customer"]):
            churn23 = next((f for f in state.facts if f.metric == "churn_logo" and f.period == "2023"), None)
            churn22 = next((f for f in state.facts if f.metric == "churn_logo" and f.period == "2022"), None)
            if churn23 and churn22:
                parts.append(f"Logo churn improved from {churn22.value}% (2022) to {churn23.value}% (2023).")
            elif churn23:
                parts.append(f"Logo churn in 2023: {churn23.value}%.")
        
        # Check if question is about market trends
        elif any(word in question_lower for word in ["market", "trend", "cagr", "eu"]):
            eu_cagr = next((f for f in state.facts if f.metric == "eu_saas_cagr" and f.period == "2020-2024"), None)
            eu_outlook = next((f for f in state.facts if f.metric == "eu_saas_cagr_outlook" and f.period == "2025-2027"), None)
            
            if eu_cagr and eu_outlook:
                parts.append(f"EU SaaS CAGR 2020–2024: {eu_cagr.value}%. Outlook 2025–2027: {eu_outlook.value}%.")
            elif eu_cagr:
                parts.append(f"EU SaaS CAGR 2020–2024: {eu_cagr.value}%. Note: 2025–2027 outlook data not available in the current corpus.")
            elif eu_outlook:
                parts.append(f"EU SaaS CAGR 2025–2027 outlook: {eu_outlook.value}%. Note: 2020–2024 historical data not available in the current corpus.")
            else:
                parts.append("EU SaaS CAGR data not found in the current corpus.")
        
        # If no specific question pattern matched, provide relevant facts
        if not parts:
            # Look for any facts that might be relevant
            relevant_facts = []
            for fact in state.facts:
                if fact.company and fact.value and fact.period:
                    relevant_facts.append(f"{fact.company} {fact.metric}: {fact.value} {fact.unit or ''} in {fact.period}")
                elif fact.metric == "competitor" and fact.company:
                    relevant_facts.append(f"Competitor: {fact.company}")
            
            if relevant_facts:
                parts = relevant_facts[:3]  # Limit to top 3 most relevant
            else:
                # Fallback to retrieved text snippets
                snippets = [r["text"][:200] for r in state.retrieved[:3]]
                parts = snippets

        answer_text = " \n".join(parts)
        state.answer_text = answer_text
        _update_run(run_id, RunStatus.running, last_node="compose_answer", state=state)
        _log_node(run_id, "compose_answer", start, retries, True)
        return state
    except Exception as e:
        _log_node(run_id, "compose_answer", start, retries, False, str(e))
        raise


def _build_langgraph():
    graph = StateGraph(dict)

    def wrap(fn, name):
        def _inner(state: Dict[str, Any]):
            run_id = state["run_id"]
            gs = GraphState(
                question=state.get("question", ""),
                retrieved=state.get("retrieved", []),
                facts=[StructuredFact(**f) if isinstance(f, dict) else f for f in state.get("facts", [])],
                validations=[ValidatorMessage(**v) if isinstance(v, dict) else v for v in state.get("validations", [])],
                answer_text=state.get("answer_text"),
            )
            out = fn(gs, run_id)
            return {
                "run_id": run_id,
                "question": out.question,
                "retrieved": out.retrieved,
                "facts": [f.model_dump() for f in out.facts],
                "validations": [v.model_dump() for v in out.validations],
                "answer_text": out.answer_text,
            }
        _inner.__name__ = name
        return _inner

    graph.add_node("doc_retriever", wrap(node_doc_retriever, "doc_retriever"))
    graph.add_node("structured_extractor", wrap(node_structured_extractor, "structured_extractor"))
    graph.add_node("validator", wrap(node_validator, "validator"))
    graph.add_node("web_fetch", wrap(node_web_fetch, "web_fetch"))
    graph.add_node("compose_answer", wrap(node_compose_answer, "compose_answer"))

    graph.set_entry_point("doc_retriever")
    graph.add_edge("doc_retriever", "structured_extractor")
    graph.add_edge("structured_extractor", "validator")
    graph.add_edge("validator", "web_fetch")
    graph.add_edge("web_fetch", "compose_answer")
    graph.add_edge("compose_answer", END)

    return graph.compile()


# Prebuild graph (used for fresh runs); resume uses manual sequencing
EXECUTOR = _build_langgraph()


NODE_SEQUENCE = [
    ("doc_retriever", node_doc_retriever),
    ("structured_extractor", node_structured_extractor),
    ("validator", node_validator),
    ("web_fetch", node_web_fetch),
    ("compose_answer", node_compose_answer),
]


def _execute_with_retries(fn, state: GraphState, run_id: str, max_retries: int = 2) -> GraphState:
    last_exc: Optional[Exception] = None
    for attempt in range(0, max_retries + 1):
        try:
            return fn(state, run_id, attempt)
        except Exception as e:
            last_exc = e
            if attempt < max_retries:
                time.sleep(0.2 * (2 ** attempt))
                continue
            raise last_exc


def run_graph(run_id: str, question: str) -> None:
    # Determine resume point and initial state
    with db_session() as s:
        run = s.get(Run, run_id)
        saved = run.state_json if run else None
        last_node = run.last_node if run else None

    if saved:
        gs = GraphState(
            question=saved.get("question", question),
            retrieved=saved.get("retrieved", []),
            facts=[StructuredFact(**f) for f in saved.get("facts", [])],
            validations=[ValidatorMessage(**v) for v in saved.get("validations", [])],
            answer_text=saved.get("answer_text"),
        )
    else:
        gs = GraphState(question=question, retrieved=[], facts=[], validations=[], answer_text=None)

    # Decide start index
    start_idx = 0
    if last_node:
        for i, (name, _) in enumerate(NODE_SEQUENCE):
            if name == last_node:
                start_idx = i + 1
                break

    _update_run(run_id, RunStatus.running, last_node=last_node, state=gs)

    # Fresh run path: optionally use langgraph for first portion
    if start_idx == 0 and not saved:
        out = EXECUTOR.invoke({
            "run_id": run_id,
            "question": gs.question,
            "retrieved": gs.retrieved,
            "facts": [f.model_dump() for f in gs.facts],
            "validations": [v.model_dump() for v in gs.validations],
            "answer_text": gs.answer_text,
        })
        gs = GraphState(
            question=out["question"],
            retrieved=out.get("retrieved", []),
            facts=[StructuredFact(**f) for f in out.get("facts", [])],
            validations=[ValidatorMessage(**v) for v in out.get("validations", [])],
            answer_text=out.get("answer_text"),
        )
        start_idx = len(NODE_SEQUENCE)  # Completed via graph
    else:
        # Resume via manual node execution
        for i in range(start_idx, len(NODE_SEQUENCE)):
            name, fn = NODE_SEQUENCE[i]
            gs = _execute_with_retries(fn, gs, run_id)

    payload = AnswerPayload(
        question=gs.question,
        answer_text=gs.answer_text,
        facts=gs.facts,
        validations=gs.validations,
    )

    with db_session() as s:
        s.add(Answer(run_id=run_id, payload_json=payload.model_dump()))
        run = s.get(Run, run_id)
        if run:
            run.status = RunStatus.completed
            run.last_node = "completed"

