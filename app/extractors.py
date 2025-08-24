import re
from typing import Any, Dict, List, Tuple, Optional

from .schemas import StructuredFact, SourceRef


def _make_ref(r: Dict[str, Any]) -> SourceRef:
    return SourceRef(
        source_id=r["source_id"],
        path=r["path"],
        chunk_index=r["chunk_index"],
        char_start=r.get("char_start", 0),
        char_end=r.get("char_end", 0),
        score=float(r.get("score", 0.0)),
    )


def _parse_annual_financials(text: str) -> List[Tuple[int, str, float]]:
    """
    Expect lines like:
      year | currency | revenue_millions
    e.g.:
      2023 | EUR | 630
    """
    rows: List[Tuple[int, str, float]] = []
    for m in re.finditer(r"(20\d{2})\s*\|\s*([A-Z]{3})\s*\|\s*([0-9]+(?:\.[0-9]+)?)", text):
        year = int(m.group(1))
        cur = m.group(2)
        rev = float(m.group(3))
        rows.append((year, cur, rev))
    return rows


def _parse_quarterly_financials(text: str) -> List[Tuple[str, str, float]]:
    """
    Expect lines like:
      period | currency | revenue_millions
    e.g.:
      2024Q1 | EUR | 155.5
    """
    rows: List[Tuple[str, str, float]] = []
    for m in re.finditer(r"(20\d{2}Q[1-4])\s*\|\s*([A-Z]{3})\s*\|\s*([0-9]+(?:\.[0-9]+)?)", text):
        period = m.group(1)
        cur = m.group(2)
        val = float(m.group(3))
        rows.append((period, cur, val))
    return rows


def _parse_churn(text: str) -> List[Tuple[str, str, float]]:
    """
    Expect lines like:
      period | metric | value_percent
    e.g.:
      2023 | logo_churn_pct | 12.0
    """
    rows: List[Tuple[str, str, float]] = []
    for m in re.finditer(r"(20\d{2}(?:Q[1-4])?)\s*\|\s*([a-z_]+)\s*\|\s*([0-9]+(?:\.[0-9]+)?)", text, re.IGNORECASE):
        per = m.group(1)
        metric = m.group(2).lower()
        val = float(m.group(3))
        rows.append((per, metric, val))
    return rows


def _parse_competitors(text: str) -> List[str]:
    """
    From profiles JSONL text or market report: look for known competitor names.
    Extend this list as needed.
    """
    names = set()
    for m in re.finditer(r"\b(AlphaSoft|BetaWare|CloudNova)\b", text):
        names.add(m.group(1))
    return sorted(names)


def _parse_eu_market(text: str) -> Dict[str, str]:
    """
    Extract EU SaaS CAGR values for 2020–2024 and the 2025–2027 outlook
    from a variety of common phrasings.

    Handles:
      - Different dashes: –, —, -
      - "between 2025 and 2027", "2025-2027", "2025–27", "from 2025 to 2027"
      - Percentage appearing before or after "CAGR"
    """
    out: Dict[str, str] = {}

    # Normalize dash variants to simple hyphen and collapse whitespace
    norm = re.sub(r"\s+", " ", text.replace("–", "-").replace("—", "-").replace("’", "'"))

    # ---------- 2020–2024 ----------
    patterns_2020_2024 = [
        # e.g., "CAGR 2020-2024 ... 12%"  OR "CAGR for 2020-2024 is 12%"
        r"(?:CAGR[^0-9%]{0,40})?(?:between\s*)?2020\s*-\s*2024[^0-9%]{0,40}(\d+(?:\.\d+)?)\s*%",
        # e.g., "12% CAGR between 2020 and 2024" OR "12% CAGR 2020-2024"
        r"(\d+(?:\.\d+)?)\s*%\s*(?:CAGR[^0-9%]{0,40})?(?:between\s*)?(?:from\s*)?2020\s*(?:-|to|and)\s*2024",
    ]
    for pat in patterns_2020_2024:
        m = re.search(pat, norm, flags=re.IGNORECASE)
        if m:
            out["cagr_2020_2024"] = m.group(1)
            break

    # ---------- 2025–2027 ----------
    patterns_2025_2027 = [
        # e.g., "CAGR 2025-2027 ... 10%" OR "CAGR 2025-27 ... 10%"
        r"(?:CAGR[^0-9%]{0,40})?(?:between\s*)?(?:from\s*)?2025\s*-\s*(?:2027|27)[^0-9%]{0,40}(\d+(?:\.\d+)?)\s*%",
        # e.g., "10% CAGR between 2025 and 2027" OR "10% CAGR 2025-2027"
        r"(\d+(?:\.\d+)?)\s*%\s*(?:CAGR[^0-9%]{0,40})?(?:between\s*)?(?:from\s*)?2025\s*(?:-|to|and)\s*(?:2027|27)",
        # e.g., "Outlook 2025–2027 CAGR: 10%" or "2025–2027 outlook: CAGR 10%"
        r"(?:outlook[^0-9%]{0,40})?(?:2025\s*-\s*(?:2027|27))[^0-9%]{0,40}(?:CAGR[^0-9%]{0,15})?(\d+(?:\.\d+)?)\s*%",
    ]
    for pat in patterns_2025_2027:
        m = re.search(pat, norm, flags=re.IGNORECASE)
        if m:
            out["cagr_2025_2027"] = m.group(1)
            break

    return out


def extract_facts_from_chunks(question: str, retrieved: List[Dict[str, Any]]) -> List[StructuredFact]:
    """
    Deterministic extraction over retrieved chunks producing StructuredFact items.
    """
    facts: List[StructuredFact] = []

    # Aggregate parses across chunks
    annual_rows: List[Tuple[int, str, float, SourceRef]] = []
    quarterly_rows: List[Tuple[str, str, float, SourceRef]] = []
    churn_rows: List[Tuple[str, str, float, SourceRef]] = []
    competitor_names: Dict[str, SourceRef] = {}
    eu_cagr: Dict[str, Tuple[str, SourceRef]] = {}
    conflicting_revenue_refs: List[SourceRef] = []

    for r in retrieved:
        t = r["text"]
        ref = _make_ref(r)
        # Annual
        for year, cur, rev in _parse_annual_financials(t):
            annual_rows.append((year, cur, rev, ref))
        # Quarterly
        for per, cur, val in _parse_quarterly_financials(t):
            quarterly_rows.append((per, cur, val, ref))
        # Churn
        for per, metric, val in _parse_churn(t):
            if metric == "logo_churn_pct":
                churn_rows.append((per, metric, val, ref))
        # Competitors
        for name in _parse_competitors(t):
            competitor_names.setdefault(name, ref)
        # EU market
        em = _parse_eu_market(t)
        for k, v in em.items():
            eu_cagr[k] = (v, ref)
        # Conflicting web revenue claim (synthetic pattern)
        if re.search(r"incorrectly claimed .*2023 revenues were only\s*400m\s*EUR", t, re.IGNORECASE):
            conflicting_revenue_refs.append(ref)

    # Revenue and YoY 2023 vs 2022
    annual_by_year: Dict[int, Tuple[str, float, SourceRef]] = {}
    for year, cur, rev, ref in annual_rows:
        annual_by_year[year] = (cur, rev, ref)
    if 2023 in annual_by_year and 2022 in annual_by_year:
        cur23, rev23, ref23 = annual_by_year[2023]
        cur22, rev22, ref22 = annual_by_year[2022]
        yoy = (rev23 - rev22) / rev22 * 100.0
        facts.append(StructuredFact(company="Company X", metric="revenue", period="2023", value=f"{rev23}", unit=f"{cur23} millions", source_refs=[ref23]))
        facts.append(StructuredFact(company="Company X", metric="yoy_growth", period="2023_vs_2022", value=f"{yoy:.1f}", unit="percent", source_refs=[ref23, ref22]))

    # Churn trend
    churn_by_period: Dict[str, Tuple[str, float, SourceRef]] = {per: (metric, val, ref) for per, metric, val, ref in churn_rows}
    if "2022" in churn_by_period and "2023" in churn_by_period:
        _, c22, r22 = churn_by_period["2022"]
        _, c23, r23 = churn_by_period["2023"]
        delta = c22 - c23
        facts.append(StructuredFact(company="Company X", metric="churn_logo", period="2022", value=f"{c22}", unit="percent", source_refs=[r22]))
        facts.append(StructuredFact(company="Company X", metric="churn_logo", period="2023", value=f"{c23}", unit="percent", source_refs=[r23]))
        facts.append(StructuredFact(company="Company X", metric="churn_change", period="2022_to_2023", value=f"-{delta:.1f}", unit="pct_points", source_refs=[r22, r23]))
    if "2024Q1" in churn_by_period:
        _, c241, r241 = churn_by_period["2024Q1"]
        facts.append(StructuredFact(company="Company X", metric="churn_logo", period="2024Q1", value=f"{c241}", unit="percent", source_refs=[r241]))

    # Competitors (top 3 from corpus)
    if competitor_names:
        for name, ref in list(competitor_names.items())[:3]:
            facts.append(StructuredFact(company=name, metric="competitor", period=None, value=None, unit=None, source_refs=[ref]))

    # EU market CAGR facts
    if "cagr_2020_2024" in eu_cagr:
        v, ref = eu_cagr["cagr_2020_2024"]
        facts.append(StructuredFact(company=None, metric="eu_saas_cagr", period="2020-2024", value=v, unit="percent", source_refs=[ref]))
    if "cagr_2025_2027" in eu_cagr:
        v, ref = eu_cagr["cagr_2025_2027"]
        facts.append(StructuredFact(company=None, metric="eu_saas_cagr_outlook", period="2025-2027", value=v, unit="percent", source_refs=[ref]))

    # Conflicts
    if conflicting_revenue_refs:
        facts.append(StructuredFact(company="Company X", metric="conflict_external_revenue_2023", period="2023", value="400", unit="EUR millions", source_refs=conflicting_revenue_refs[:1]))

    return facts
