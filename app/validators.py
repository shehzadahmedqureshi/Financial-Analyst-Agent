from __future__ import annotations

from typing import List

from .schemas import StructuredFact, ValidatorMessage


def validate_facts(facts: List[StructuredFact]) -> List[ValidatorMessage]:
    messages: List[ValidatorMessage] = []

    # Deduplicate exact duplicates
    seen = set()
    deduped: List[StructuredFact] = []
    for f in facts:
        key = (f.company, f.metric, f.period, f.value, f.unit)
        if key in seen:
            messages.append(ValidatorMessage(level="warning", code="duplicate_fact", message="Duplicate fact removed", details={"key": str(key)}))
        else:
            seen.add(key)
            deduped.append(f)

    # De-duplicate source_refs inside each fact
    for f in deduped:
        unique_refs = []
        seen_ref_keys = set()
        for ref in f.source_refs:
            key = (ref.path, ref.chunk_index, ref.char_start, ref.char_end)
            if key not in seen_ref_keys:
                seen_ref_keys.add(key)
                unique_refs.append(ref)
        if len(unique_refs) < len(f.source_refs):
            messages.append(
                ValidatorMessage(
                    level="warning",
                    code="duplicate_source_refs",
                    message="Duplicate source_refs removed from fact",
                    details={"fact": f.model_dump()}
                )
            )
        f.source_refs = unique_refs

    # Check for facts with missing critical information
    for f in deduped:
        if f.metric == "competitor" and not f.company:
            messages.append(ValidatorMessage(level="error", code="missing_company", message="Competitor fact missing company name", details={"fact": f.model_dump()}))
        
        if f.metric in ["revenue", "yoy_growth"] and not f.value:
            messages.append(ValidatorMessage(level="warning", code="missing_value", message=f"{f.metric} fact missing value", details={"fact": f.model_dump()}))
        
        if f.metric == "yoy_growth" and not f.period:
            messages.append(ValidatorMessage(level="warning", code="missing_period", message="YoY growth fact missing period", details={"fact": f.model_dump()}))

    # Units consistency for revenue
    for f in deduped:
        if f.metric == "revenue" and f.unit and "millions" in f.unit.lower():
            if not any(cur in f.unit for cur in ["EUR", "USD"]):
                messages.append(ValidatorMessage(level="warning", code="unit_missing_currency", message="Revenue unit missing currency", details={"fact": f.model_dump()}))

    # Period consistency for yoy
    for f in deduped:
        if f.metric == "yoy_growth":
            if not f.period or "_vs_" not in f.period and "vs" not in f.period:
                messages.append(ValidatorMessage(level="warning", code="period_yoy_format", message="YoY period should specify base and compare years", details={"fact": f.model_dump()}))

    # Check for low-quality facts (very low scores)
    low_score_facts = [f for f in deduped if any(ref.score < 0.1 for ref in f.source_refs)]
    if low_score_facts:
        messages.append(ValidatorMessage(level="warning", code="low_quality_facts", message=f"Found {len(low_score_facts)} facts with low retrieval scores", details={"count": len(low_score_facts)}))

    # Check for facts without source references
    facts_without_sources = [f for f in deduped if not f.source_refs]
    if facts_without_sources:
        messages.append(ValidatorMessage(level="error", code="missing_sources", message=f"Found {len(facts_without_sources)} facts without source references", details={"count": len(facts_without_sources)}))

    return messages


def validate_answer_relevance(question: str, facts: List[StructuredFact]) -> List[ValidatorMessage]:
    """Validate if the extracted facts actually answer the question"""
    messages: List[ValidatorMessage] = []
    question_lower = question.lower()
    
    # Check if question is about competitors
    if any(word in question_lower for word in ["competitor", "competition", "rival"]):
        competitor_facts = [f for f in facts if f.metric == "competitor" and f.company]
        if not competitor_facts:
            messages.append(ValidatorMessage(
                level="warning", 
                code="question_not_answered", 
                message="Question about competitors but no competitor facts found", 
                details={"question": question, "found_facts": [f.metric for f in facts]}
            ))
    
    # Check if question is about financials
    elif any(word in question_lower for word in ["revenue", "financial", "earnings", "growth"]):
        financial_facts = [f for f in facts if f.metric in ["revenue", "yoy_growth"]]
        if not financial_facts:
            messages.append(ValidatorMessage(
                level="warning", 
                code="question_not_answered", 
                message="Question about financials but no financial facts found", 
                details={"question": question, "found_facts": [f.metric for f in facts]}
            ))
    
    # Check if question is about churn
    elif any(word in question_lower for word in ["churn", "retention", "customer"]):
        churn_facts = [f for f in facts if f.metric == "churn_logo"]
        if not churn_facts:
            messages.append(ValidatorMessage(
                level="warning", 
                code="question_not_answered", 
                message="Question about churn but no churn facts found", 
                details={"question": question, "found_facts": [f.metric for f in facts]}
            ))
    
    # Check if question is about market/CAGR
    elif any(word in question_lower for word in ["market", "trend", "cagr", "eu"]):
        cagr_facts = [f for f in facts if f.metric in ["eu_saas_cagr", "eu_saas_cagr_outlook"]]
        if not cagr_facts:
            messages.append(ValidatorMessage(
                level="warning", 
                code="question_not_answered", 
                message="Question about EU market CAGR but no CAGR facts found", 
                details={"question": question, "found_facts": [f.metric for f in facts]}
            ))
        else:
            # Check if specific periods were requested
            if "2020" in question_lower and "2024" in question_lower:
                cagr_2020_2024 = next((f for f in facts if f.metric == "eu_saas_cagr" and f.period == "2020-2024"), None)
                if not cagr_2020_2024:
                    messages.append(ValidatorMessage(
                        level="warning", 
                        code="missing_period_data", 
                        message="Question specifically asks for 2020-2024 CAGR but this data is missing", 
                        details={"question": question, "requested_period": "2020-2024"}
                    ))
            
            if "2025" in question_lower and "2027" in question_lower:
                cagr_2025_2027 = next((f for f in facts if f.metric == "eu_saas_cagr_outlook" and f.period == "2025-2027"), None)
                if not cagr_2025_2027:
                    messages.append(ValidatorMessage(
                        level="warning", 
                        code="missing_period_data", 
                        message="Question specifically asks for 2025-2027 outlook but this data is missing", 
                        details={"question": question, "requested_period": "2025-2027"}
                    ))
    
    # Check if web sources were requested but not found
    if "web source" in question_lower or "web" in question_lower:
        web_sources_in_facts = any("web" in ref.source_id.lower() for fact in facts for ref in fact.source_refs)
        if not web_sources_in_facts:
            messages.append(ValidatorMessage(
                level="warning", 
                code="web_sources_missing", 
                message="Question specifically requests web sources but none were found", 
                details={"question": question, "source_types": [ref.source_id for fact in facts for ref in fact.source_refs]}
            ))
    
    return messages


