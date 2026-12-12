# freight-lane-delay-sim

> **Status: active build / project specification.** This repository currently contains the project design only. No implementation or results have been published yet; nothing below reports measured outcomes.

US DOT BTS freight lane delay analysis and a safety-stock vs. freight-cost tradeoff simulator.

## Problem Statement

Shippers and logistics planners choose transport modes and carriers along origin–destination lanes without a clear, data-driven view of how unreliable each lane is. Lane delays translate directly into inventory decisions: the more variable the transit time, the more safety stock is needed to hold a target service level. Planners rarely see the tradeoff between paying more for a faster or more reliable option and holding extra inventory to buffer a cheaper but less reliable one.

## Motivation

Freight reliability is a supply-chain planning problem, not just a transportation metric. Combining public freight performance data with classical inventory theory (safety stock as a function of demand and lead-time variability) makes the cost of unreliability explicit and comparable across lanes and modes.

## System Design / Architecture

```mermaid
flowchart LR
    A[BTS public freight data<br/>raw downloads] --> B[Ingestion & cleaning<br/>Python / Pandas]
    B --> C[(DuckDB<br/>analytical tables)]
    C --> D[Lane-level delay &<br/>variability metrics<br/>SQL]
    D --> E[Safety-stock &<br/>inventory-cost model]
    D --> F[Freight-cost by<br/>lane / mode]
    E --> G[Tradeoff simulator<br/>service level, holding cost,<br/>mode / option choice]
    F --> G
    G --> H[Streamlit dashboard]
```

## Methodology

1. **Ingest** public freight datasets and normalize origin, destination, mode, and time fields.
2. **Build lanes**: define a lane as an origin–destination (and mode) pair; aggregate observations per lane.
3. **Measure reliability**: compute lane-level delay and transit-time variability statistics (e.g., mean, median, spread, tail delay).
4. **Explain differences**: compare delay patterns across modes, corridors, and time periods, and inspect which observable factors are associated with higher delay.
5. **Inventory link**: translate transit-time variability into lead-time demand variability and compute safety stock for user-selected service levels.
6. **Tradeoff simulation**: let the user vary service level, holding cost, and freight options, and compare total cost = freight cost + inventory holding cost per lane.

All outputs will be computed from the actual downloaded data once the code is in place; no results are claimed at this stage.

## Data Sources

- **U.S. Department of Transportation, Bureau of Transportation Statistics (BTS)** public freight data (e.g., Freight Analysis Framework and related BTS freight/commodity-flow datasets). Exact tables and fields will be documented in the repository once selected and downloaded.
- Cost assumptions (holding-cost rate, freight rates) will be user-configurable inputs, with sources cited where public values are used.

## Planned Repository Structure

```
freight-lane-delay-sim/
├── README.md
├── data/
│   ├── raw/            # downloaded BTS files (not committed if large)
│   └── processed/      # cleaned lane-level tables
├── src/
│   ├── ingest.py       # download & cleaning
│   ├── lanes.py        # lane construction & aggregation (DuckDB/SQL)
│   ├── reliability.py  # delay & variability metrics
│   ├── inventory.py    # safety-stock calculations
│   └── tradeoff.py     # freight vs. inventory cost simulator
├── app/
│   └── streamlit_app.py
├── notebooks/          # exploratory analysis
├── tests/
└── requirements.txt
```

## Repository Roadmap

- [ ] Select and download BTS freight datasets; document fields and coverage
- [ ] Ingestion and cleaning pipeline
- [ ] DuckDB lane tables and reliability metrics
- [ ] Safety-stock model linked to lead-time variability
- [ ] Tradeoff simulator
- [ ] Streamlit dashboard
- [ ] Tests and reproducible run instructions

## Tech Stack

Python · SQL · DuckDB · Pandas · NumPy · Streamlit · Git
