#!/usr/bin/env bash
set -e
cd "$(dirname "$0")"

echo "========================================================"
echo "  PokeStat Lab - BLM2011 Istatistik Projesi Baslatiliyor"
echo "========================================================"

if ! command -v python3 >/dev/null 2>&1; then
  echo "[HATA] python3 bulunamadi. Lutfen Python 3.10+ kurun."
  exit 1
fi

if ! python3 -c "import streamlit, scipy, statsmodels, seaborn, pandas, numpy, matplotlib" >/dev/null 2>&1; then
  echo "[BILGI] Gerekli kutuphaneler kuruluyor..."
  python3 -m pip install -r requirements.txt
fi

echo "[BILGI] Arayuz tarayicida aciliyor..."
python3 -m streamlit run app.py --server.headless false
