# NEPSE AlphaVector — Local Setup

## Files in this folder
```
alphavector/
├── app.py             ← main Streamlit app (unchanged)
├── data_utils.py      ← data layer with SQLite disk cache
├── nepse_stocks.py    ← stock lists (unchanged)
├── requirements.txt   ← Python dependencies
├── run.bat            ← Windows double-click launcher
├── run.sh             ← Mac / Linux launcher
└── cache/             ← created automatically on first run
    └── alphavector_cache.db   ← SQLite disk cache
```

## Quick Start

### Windows
1. Make sure Python 3.10+ is installed (https://python.org)
2. Double-click **run.bat**
3. Browser opens at http://localhost:8501

### Mac / Linux
```bash
chmod +x run.sh
./run.sh
```

### Manual (any OS)
```bash
pip install -r requirements.txt
streamlit run app.py
```

## How the disk cache works

| Data type        | Cache TTL | Where stored              |
|------------------|-----------|---------------------------|
| Live prices      | 5 min     | SQLite + Streamlit memory |
| Market summary   | 10 min    | SQLite + Streamlit memory |
| Historical OHLCV | 1 hour    | SQLite + Streamlit memory |

On first load, data is fetched from ShareSansar / MeroLagani as usual.
On every subsequent load within the TTL, it reads from your hard disk
(`cache/alphavector_cache.db`) — no network round trip needed.

## Clearing the cache

Go to **Settings → Clear All Caches** inside the app, or just delete
the `cache/` folder and restart.

## Offline mode

When network is unavailable the app automatically falls back to
seeded-simulation data (same behaviour as before).
