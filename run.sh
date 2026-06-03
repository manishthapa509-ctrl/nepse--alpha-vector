#!/usr/bin/env bash
set -euo pipefail

echo ""
echo " ========================================================="
echo "  NEPSE AlphaVector v2  --  Nepal Stock Exchange Analytics"
echo " ========================================================="
echo ""

# Python check
if ! command -v python3 &>/dev/null; then
    if ! command -v python &>/dev/null; then
        echo " [ERROR] Python not found. Install Python 3.9+ first."
        exit 1
    fi
    PY="python"
else
    PY="python3"
fi

echo " [1/3] Python: $($PY --version)"

# Install dependencies
echo " [2/3] Checking dependencies..."
$PY -m pip install -q -r requirements.txt

# Cache dir
mkdir -p cache

echo " [3/3] Starting NEPSE AlphaVector..."
echo ""
echo " Open your browser at: http://localhost:8501"
echo " Press Ctrl+C to stop."
echo ""

$PY -m streamlit run app.py \
    --server.port 8501 \
    --server.address localhost \
    --server.headless false \
    --browser.gatherUsageStats false
