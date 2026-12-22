# BLM2011 İstatistik ve Olasılık Hesapları — Proje Ödevi

**Konu:** Pokémon Veri Seti (`abcsds/pokemon`, `n = 800`) üzerinde betimsel istatistikler, 5 temel hipotez testi (elle matematiksel formül kodlaması + `scipy`/`statsmodels` doğrulaması), teorik dağılım grafikleri ve `α = 0,01 / 0,05 / 0,10` karşılaştırmalı analizi.

- **Veri Seti Kaynağı:** https://www.kaggle.com/datasets/abcsds/pokemon
- **Canlı Arayüz (Streamlit Cloud):** `[DEPLOY_SONRASI_LINK_BURAYA]` *(Uygulama uzun süre kullanılmadığında uyku moduna geçebilir; ekrandaki **"Wake up"** butonuna tıklamanız yeterlidir, ~15 saniyede açılır.)*

## Kurulum ve Arayüzün Çalıştırılması (Yerel)

### Yöntem 1 — Tek Tıkla Başlatma (Önerilen)
- **Windows:** `baslat.bat` dosyasına çift tıklayın. Eksik kütüphaneleri otomatik kurar ve tarayıcıda arayüzü açar.
- **macOS / Linux:** Terminalde `chmod +x baslat.sh && ./baslat.sh` komutunu çalıştırın.

### Yöntem 2 — Terminal / CMD ile Manuel
1. Python 3.10+ kurulu olduğundan emin olun.
2. Proje klasörüne girip bağımlılıkları kurun:
   ```bash
   cd BLM2011_Proje
   pip install -r requirements.txt
   ```
3. İnteraktif Streamlit arayüzünü başlatın:
   ```bash
   python -m streamlit run app.py --server.headless false
   ```
   Tarayıcı otomatik olarak `http://localhost:8501` adresinde açılır. *(Pokédex kartındaki resmi çizimler — 48 Mega ve tüm alternatif formlar dahil 800/800 — internet bağlantısıyla PokéAPI CDN üzerinden yüklenir.)*

## Streamlit Community Cloud Deploy Ayarları
- **Repository:** Sadece `BLM2011_Proje/` klasörünün içeriğini barındıran GitHub deposu
- **Main file path:** `app.py`
- **Python version (Advanced settings):** `3.12` veya `3.13`

## Komut Satırından Doğrulama ve Rapor Üretimi

- **Elle formül vs. kütüphane doğrulamasını terminalde görmek için:**
  ```bash
  python stats_core.py
  ```
- **Tüm grafikleri, HTML raporu ve PDF raporu yeniden üretmek için:**
  ```bash
  python build_report.py
  ```
  *(Öncesinde `build_report.py` başındaki `STUDENT_1_NAME`, `STUDENT_1_ID`, `STUDENT_2_NAME`, `STUDENT_2_ID` ve katkı tablosu alanlarını kendi bilgilerinizle güncelleyin.)*

## Klasör Yapısı

```text
BLM2011_Proje/
├── data/
│   └── Pokemon.csv                  # 800 satır, 13 sütun (ham Kaggle veri seti)
├── assets/                          # Rapor için üretilen yüksek çözünürlüklü PNG grafikler
├── report/
│   ├── BLM2011_Proje_Raporu.html    # Kaynak HTML rapor
│   └── BLM2011_Proje_Raporu.pdf     # Teslime hazır PDF rapor
├── stats_core.py                    # Ön işleme, betimsel istatistikler, 5 hipotez testi ve doğrulama
├── charts.py                        # Histogram, boxplot, kategorik, kovaryans ve teorik dağılım grafikleri
├── app.py                           # Streamlit web arayüzü (6 sekme: PokéStat Lab + Proje Ekibi)
├── build_report.py                  # Grafik + HTML + Chrome headless PDF derleyici
├── requirements.txt
└── README.md
```

## Uygulanan 5 Hipotez Testi

| ID | Test | Yön | Araştırma Sorusu |
|---|---|---|---|
| **T1** | Tek Örneklem Ortalama t-testi | Çift Yönlü | Ortalama `HP` değeri 70'ten farklı mıdır? |
| **T2** | Tek Örneklem Oran z-testi | Tek Yönlü (Sol) | `Legendary` Pokémon oranı %10'dan düşük müdür? |
| **T3** | Bağımsız İki Örneklem t-testi (Welch) | Tek Yönlü (Sağ) | `Legendary` Pokémon'ların ortalama `Total` değeri normal olanlardan yüksek midir? |
| **T4** | Bağımlı İki Örneklem t-testi | Çift Yönlü | Aynı Pokémon'un `Defense` ve `Sp. Def` ortalamaları farklı mıdır? |
| **T5** | İki Örneklem Oran z-testi | Çift Yönlü | `Gen 1–3` ve `Gen 4–6` arasında çift tipli (`Type 2`) oranı farklı mıdır? |
