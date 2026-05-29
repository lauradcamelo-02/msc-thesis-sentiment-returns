# Code folder

Suggested layout:

- `01_download_data.py` — pull stock prices, FF factors, brand data
- `02_clean_reddit.py` — process Reddit dataset, filter to relevant tickers
- `03_sentiment_scoring.py` — VADER + (optionally) FinBERT
- `04_merge_panel.py` — build the final panel dataset
- `05_descriptive_stats.py` — tables and exploratory plots
- `06_regressions.py` — the three nested specifications + robustness
- `utils.py` — shared helper functions
- `requirements.txt` — pinned versions for reproducibility

Use a Jupyter notebook (`exploration.ipynb`) for sandbox work, but keep the final pipeline in `.py` files.
