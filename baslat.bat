@echo off
chcp 65001 >nul
cd /d "%~dp0"
title PokeStat Lab - BLM2011 Hipotez Testleri

echo ========================================================
echo   PokeStat Lab - BLM2011 Istatistik Projesi Baslatiliyor
echo ========================================================
echo.

where python >nul 2>nul
if %errorlevel% neq 0 (
    echo [HATA] Python bulunamadi. Lutfen Python 3.10+ kurun: https://www.python.org/downloads/
    pause
    exit /b 1
)

python -c "import streamlit, scipy, statsmodels, seaborn, pandas, numpy, matplotlib" >nul 2>nul
if %errorlevel% neq 0 (
    echo [BILGI] Gerekli kutuphaneler kuruluyor ^(ilk calistirmada 1-2 dk surebilir^)...
    python -m pip install -r requirements.txt
    if %errorlevel% neq 0 (
        echo [HATA] Paket kurulumu basarisiz oldu. Internet baglantinizi kontrol edin.
        pause
        exit /b 1
    )
)

echo [BILGI] Arayuz tarayicida aciliyor... Kapatmak icin bu pencereyi kapatin veya Ctrl+C yapin.
echo.
python -m streamlit run app.py --server.headless false
pause
