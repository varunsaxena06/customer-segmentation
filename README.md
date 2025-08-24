# Customer Segmentation for E‑commerce

**Goal:** Group customers by value/behavior (RFM) to target campaigns and improve ROI.

**Tech stack:** Python (pandas, scikit‑learn), KMeans; Tableau/Power BI‑ready CSVs.

## Approach
- Standardize RFM features (lower recency = better; we invert it).
- KMeans with k chosen via elbow method.
- Export per‑segment stats and a labeled CSV for activation.

## How to run
```bash
python src/segment.py
```
Outputs in `reports/`:
- `segments.csv` – customer_id with segment label
- `segment_stats.csv` – mean RFM by segment
- `elbow_plot.png`
