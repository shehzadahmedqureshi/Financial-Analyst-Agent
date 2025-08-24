# Sevvy Mini Corpus v1

A small, realistic dataset for agentic-RAG evaluation.

## Entities
- **Company X**: EU-focused SaaS vendor (EUR reporting). This is the *primary* company.
- **AlphaSoft, BetaWare, CloudNova**: Competitors to Company X.
- **Decoys**: Company ZX (APAC hardware), Company Y (US hardware).

## Internal files
- `01_company_x_financials_annual.csv`: 2019–2023 revenue (EUR, millions).
- `02_company_x_financials_quarterly_2023.csv`: Quarterly breakdown summing to 630m EUR.
- `03_company_x_segments_2023.csv`: Segment revenue split (EUR, millions).
- `04_company_x_pricing_memo.txt`: Price actions late 2023.
- `05_company_x_churn_cohorts.csv`: Churn improvement from 2022 to 2024Q1.
- `06_company_x_customer_interviews.jsonl`: Two interview snippets referencing churn & price.
- `07_eu_saas_market_report.txt`: EU SaaS CAGR 2020–2024 and competitor list.
- `08_competitor_profiles.jsonl`: Short profiles of AlphaSoft, BetaWare, CloudNova.
- `09_notes_accounting_currency.txt`: Fiscal year, currency, and FX note.
- `10_company_x_board_minutes.txt`: Board note confirming 2023 revenue = 630m EUR.
- `11_company_zx_decoy.txt`, `12_company_y_decoy.txt`: Decoy companies for grounding tests.
- `13_company_x_product_telemetry.csv`: Active tenants by quarter 2023.
- `14_company_x_support_kpis.csv`: Support response time improving 2022→2024Q1.

## Web files (simulated)
- `press_releases.json` and `web1..web6.json`: Outlook 2025–2027 (10% CAGR), competitor expansion, a false revenue claim (400m), GDPR note, macro snapshot, and hiring signals.

## Suggested tasks this corpus can support
- Revenue & YoY growth for 2023 vs 2022 (grounded in annual + quarterly CSVs).
- Competitor list & simple profiles (grounded in market report & profiles).
- Churn trend summary (interviews + churn cohorts CSV).
- EU SaaS CAGR 2020–2024 (internal) vs 2025–2027 outlook (web only).
- Filtering out decoys via metadata (company name, geography, business model).

## Suggested doc_id convention for chunking
Use filename stem and a running chunk index, e.g.:
- `01_company_x_financials_annual#c02`
- `07_eu_saas_market_report#c03`

## Integrity
Generated: 2025-08-18
