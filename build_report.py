"""
BLM2011 Proje Raporu Derleyicisi (Klasik Akademik Word / Times New Roman Şablonu)
Bilgehan Taşdelen'in BLM2642 Optimizasyon Ödevi rapor biçimiyle birebir uyumludur:
- Beyaz zemin, Times New Roman, siyah-beyaz düz çerçeveli tablolar, girintili paragraflar
- Kapakta YTÜ logosu (assets/ytu_logo.png)
- Chrome headless ile report/BLM2011_Proje_Raporu.pdf üretimi
"""

from __future__ import annotations

import html
import subprocess
from pathlib import Path

import matplotlib.pyplot as plt

from charts import (
    plot_all_boxplots,
    plot_all_histograms_grid,
    plot_categorical_overview,
    plot_covariance_and_correlation,
    plot_test_context,
    plot_theoretical_distribution,
)
from stats_core import (
    ALPHA_LEVELS,
    DATASET_URL,
    build_comparative_table,
    compute_correlation_matrix,
    compute_covariance_matrix,
    descriptive_table,
    get_outlier_records,
    get_preprocessing_summary,
    load_data,
    run_all_tests,
    verify_descriptive_against_pandas,
)

ROOT = Path(__file__).parent
ASSETS = ROOT / "assets"
REPORT_DIR = ROOT / "report"
HTML_PATH = REPORT_DIR / "BLM2011_Proje_Raporu.html"
PDF_PATH = REPORT_DIR / "BLM2011_Proje_Raporu.pdf"
YTU_LOGO_PATH = ASSETS / "ytu_logo.png"
CHROME_PATH = Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe")

# Grup üyeleri ve bağlantılar
STUDENT_1_NAME = "Bilgehan Taşdelen"
STUDENT_1_ID = "24011012"
STUDENT_2_NAME = "Yağmur Cüre"
STUDENT_2_ID = "24011026"
GITHUB_URL = "https://github.com/Bt238/BLM2011_Proje_24011012_24011026"
# Canlı Streamlit Cloud linki:
LIVE_APP_URL = "https://blm2011proje2401101224011026-hsvli6zkregsaog2xrspck.streamlit.app/"


def fmt_num(val: float, decimals: int = 3) -> str:
    return f"{val:.{decimals}f}"


def fmt_p(p: float) -> str:
    if p == 0.0:
        return "< 1e-300"
    if p < 1e-4:
        return f"{p:.2e}"
    return f"{p:.4f}"


def save_fig(fig: plt.Figure, name: str) -> str:
    path = ASSETS / name
    fig.savefig(path, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return f"../assets/{name}"


def generate_all_assets(df, results) -> dict[str, str]:
    """Klasik rapor stiline uygun (ince siyah çerçeveli, noktalı ızgaralı, serif) PNG grafikler üretir."""
    ASSETS.mkdir(parents=True, exist_ok=True)
    paths: dict[str, str] = {}

    classic_rc = {
        "font.family": "DejaVu Serif",
        "axes.facecolor": "#FFFFFF",
        "figure.facecolor": "#FFFFFF",
        "axes.edgecolor": "#333333",
        "axes.linewidth": 0.8,
        "axes.grid": True,
        "grid.color": "#CCCCCC",
        "grid.linestyle": ":",
        "grid.linewidth": 0.65,
        "grid.alpha": 0.85,
        "axes.titleweight": "bold",
        "axes.titlesize": 10.8,
        "axes.labelsize": 9.5,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.frameon": True,
        "legend.edgecolor": "#888888",
        "legend.facecolor": "#FFFFFF",
    }

    with plt.rc_context(classic_rc):
        paths["hist_grid"] = save_fig(plot_all_histograms_grid(df), "hist_grid.png")
        paths["boxplots"] = save_fig(plot_all_boxplots(df), "boxplots_all.png")
        paths["categorical"] = save_fig(plot_categorical_overview(df), "categorical_overview.png")
        cov = compute_covariance_matrix(df)
        corr = compute_correlation_matrix(df)
        paths["cov_corr"] = save_fig(plot_covariance_and_correlation(cov, corr), "cov_corr_heatmap.png")

        for r in results:
            paths[f"{r.test_id}_ctx"] = save_fig(plot_test_context(df, r.test_id), f"{r.test_id}_context.png")
            paths[f"{r.test_id}_dist"] = save_fig(plot_theoretical_distribution(r, alpha=0.05), f"{r.test_id}_dist_005.png")

        for r in (results[1], results[3]):
            for a in ALPHA_LEVELS:
                tag = f"{int(a * 100):02d}"
                paths[f"{r.test_id}_a{tag}"] = save_fig(plot_theoretical_distribution(r, alpha=a), f"{r.test_id}_alpha_{tag}.png")

    return paths


def build_formula_text(test_id: str) -> str:
    formulas = {
        "T1": "t = (x̄ - μ<sub>0</sub>) / (s / √n), &nbsp;&nbsp; df = n - 1",
        "T2": "z = (p̂ - p<sub>0</sub>) / √[p<sub>0</sub> (1 - p<sub>0</sub>) / n]",
        "T3": "t = (x̄<sub>1</sub> - x̄<sub>2</sub>) / √(s<sub>1</sub><sup>2</sup>/n<sub>1</sub> + s<sub>2</sub><sup>2</sup>/n<sub>2</sub>), &nbsp;&nbsp; df = Welch-Satterthwaite",
        "T4": "d<sub>i</sub> = x<sub>1i</sub> - x<sub>2i</sub>, &nbsp;&nbsp; t = (d̄ - 0) / (s<sub>d</sub> / √n), &nbsp;&nbsp; df = n - 1",
        "T5": "z = (p̂<sub>1</sub> - p̂<sub>2</sub>) / √[p̂<sub>p</sub>(1 - p̂<sub>p</sub>)(1/n<sub>1</sub> + 1/n<sub>2</sub>)], &nbsp;&nbsp; p̂<sub>p</sub> = (x<sub>1</sub> + x<sub>2</sub>) / (n<sub>1</sub> + n<sub>2</sub>)",
    }
    return f'<p class="formula">{formulas[test_id]}</p>'


def build_calc_line(r) -> str:
    s = r.summary_stats
    if r.test_id == "T1":
        return (
            f"n = {s['n']}, x̄ = {fmt_num(s['x_bar'], 3)}, μ<sub>0</sub> = {s['mu0']:g}, "
            f"s<sup>2</sup> = {fmt_num(s['s2'], 3)}, s = {fmt_num(s['s'], 3)}, "
            f"SE = {fmt_num(s['se'], 4)}, df = {s['df']} sonucunda <b>t = {fmt_num(r.test_stat_manual, 4)}</b> "
            f"ve %95 güven aralığı [{fmt_num(s['ci95_lo'], 2)}, {fmt_num(s['ci95_hi'], 2)}] olarak bulunmuştur."
        )
    if r.test_id == "T2":
        return (
            f"n = {s['n']}, x = {s['x']}, p̂ = {fmt_num(s['p_hat'], 5)} (%{fmt_num(s['p_hat']*100, 3)}), "
            f"p<sub>0</sub> = {fmt_num(s['p0'], 2)}, SE<sub>0</sub> = {fmt_num(s['se0'], 5)} sonucunda "
            f"<b>z = {fmt_num(r.test_stat_manual, 4)}</b> olarak hesaplanmıştır."
        )
    if r.test_id == "T3":
        return (
            f"n<sub>1</sub> = {s['n1']}, x̄<sub>1</sub> = {fmt_num(s['m1'], 2)}, s<sub>1</sub> = {fmt_num(s['s1'], 2)}; "
            f"n<sub>2</sub> = {s['n2']}, x̄<sub>2</sub> = {fmt_num(s['m2'], 2)}, s<sub>2</sub> = {fmt_num(s['s2'], 2)}; "
            f"SE = {fmt_num(s['se'], 4)}, df = {fmt_num(s['df'], 2)}, Cohen's d = {fmt_num(s['cohens_d'], 2)} "
            f"sonucunda <b>t = {fmt_num(r.test_stat_manual, 4)}</b> elde edilmiştir."
        )
    if r.test_id == "T4":
        return (
            f"n = {s['n']}, x̄<sub>Defense</sub> = {fmt_num(s['mean1'], 2)}, x̄<sub>Sp.Def</sub> = {fmt_num(s['mean2'], 2)}, "
            f"d̄ = {fmt_num(s['d_bar'], 3)}, s<sub>d</sub> = {fmt_num(s['s_d'], 3)}, "
            f"SE<sub>d</sub> = {fmt_num(s['se_d'], 4)}, df = {s['df']}, r = {fmt_num(s['corr_r'], 3)} "
            f"sonucunda <b>t = {fmt_num(r.test_stat_manual, 4)}</b> bulunmuştur."
        )
    return (
        f"n<sub>1</sub> = {s['n1']}, x<sub>1</sub> = {s['x1']} (p̂<sub>1</sub> = {fmt_num(s['p1_hat'], 4)}); "
        f"n<sub>2</sub> = {s['n2']}, x<sub>2</sub> = {s['x2']} (p̂<sub>2</sub> = {fmt_num(s['p2_hat'], 4)}); "
        f"p̂<sub>p</sub> = {fmt_num(s['p_pool'], 4)}, SE<sub>p</sub> = {fmt_num(s['se_pool'], 5)} "
        f"sonucunda <b>z = {fmt_num(r.test_stat_manual, 4)}</b> olarak hesaplanmıştır."
    )


def _normalize_dots(text: str) -> str:
    """Metindeki ondalık virgül kullanımını eski rapordaki nokta stiline (0.05 gibi) uyarlar."""
    return (
        text.replace("0,01", "0.01")
        .replace("0,05", "0.05")
        .replace("0,10", "0.10")
        .replace("0,001", "0.001")
        .replace("%8,13", "%8.125")
        .replace("%8,12", "%8.125")
        .replace("%8.12)", "%8.125)")
        .replace("—", "-")
    )


def render_test_section(r, idx: int, paths: dict[str, str]) -> str:
    sym = "t" if r.distribution == "t" else "z"
    assump_items = "".join(
        f"<li><b>{html.escape(a['Varsayım'])} ({html.escape(a['Sonuç'])}):</b> {html.escape(_normalize_dots(a['Açıklama']))}</li>"
        for a in r.assumptions
    )
    alpha_rows = "".join(
        f"<tr>"
        f"<td>{fmt_num(row['alpha'], 2)}</td>"
        f"<td>{html.escape(row['crit_text'])}</td>"
        f"<td>{html.escape(row['region_text'])}</td>"
        f"<td>{fmt_p(r.p_value_manual)}</td>"
        f"<td>{'Red' if row['reject_by_crit'] else 'Reddedilemez'}</td>"
        f"<td>{'Red' if row['reject_by_p'] else 'Reddedilemez'}</td>"
        f"<td><b>{html.escape(row['decision'])}</b></td>"
        f"</tr>"
        for row in r.alpha_decisions
    )

    page_cls = "test-section"
    return f"""
    <section class="{page_cls}">
      <h3>4.{idx} {r.test_id}: {html.escape(r.short_name)} ({html.escape(r.title)})</h3>

      <ul class="tight-list">
        <li><b>Araştırma Sorusu:</b> {html.escape(_normalize_dots(r.research_question))}</li>
        <li><b>Hipotezler:</b> {html.escape(_normalize_dots(r.h0))} &nbsp; ve &nbsp; {html.escape(_normalize_dots(r.h1))}</li>
        <li><b>Test Yönü:</b> {html.escape(r.tail_label)}</li>
        <li><b>Test Seçimi ve Gerekçesi:</b> {html.escape(_normalize_dots(r.justification))}</li>
      </ul>

      <p class="subhead">Varsayımların İncelenmesi:</p>
      <ul class="tight-list">{assump_items}</ul>

      <p class="subhead">Anlamlılık Düzeyi, Formül ve Hesaplama:</p>
      <p class="body">
        Bu test α = 0.01, α = 0.05 ve α = 0.10 anlamlılık düzeylerinde değerlendirilmiş olup ana dağılım grafiği
        α = 0.05 için çizdirilmiştir. Kullanılan test istatistiği formülü aşağıdadır:
      </p>
      {build_formula_text(r.test_id)}
      <p class="body">{build_calc_line(r)}</p>
      <p class="body">
        Hazır kütüphane doğrulaması (<b>{html.escape(r.lib_name)}</b>) ile elde edilen değerler
        {sym} = {fmt_num(r.test_stat_lib, 4)} ve p = {fmt_p(r.p_value_lib)} şeklindedir
        (elle hesaplama ile mutlak fark: |Δ{sym}| = {abs(r.test_stat_manual - r.test_stat_lib):.2e}).
        {html.escape(_normalize_dots(r.lib_note))}
      </p>

      <p class="subhead">Kritik Değerler, Ret Bölgeleri, p-Değeri ve İstatistiksel Karar Tablosu:</p>
      <table class="classic-table compact">
        <thead>
          <tr>
            <th>α</th>
            <th>Kritik Değer</th>
            <th>Ret Bölgesi</th>
            <th>p-Değeri</th>
            <th>Kritik Değer Yöntemi</th>
            <th>p-Değeri Yöntemi</th>
            <th>Karar</th>
          </tr>
        </thead>
        <tbody>{alpha_rows}</tbody>
      </table>

      <div class="fig-pair">
        <figure>
          <img src="{paths[f'{r.test_id}_ctx']}" alt="{r.test_id} veri grafiği">
          <figcaption>{r.test_id} Veri ve Referans/Grup Karşılaştırması</figcaption>
        </figure>
        <figure>
          <img src="{paths[f'{r.test_id}_dist']}" alt="{r.test_id} teorik dağılım grafiği">
          <figcaption>{r.test_id} Teorik {sym}-Dağılımı (α = 0.05)</figcaption>
        </figure>
      </div>

      <p class="subhead">Bulguların Yorumlanması:</p>
      <p class="body">{html.escape(_normalize_dots(r.general_interpretation))}</p>
      <p class="body muted-italic">{html.escape(_normalize_dots(r.sensitivity_note))}</p>
    </section>
    """


def build_html(df, prep, desc_df, cov_df, corr_df, ver_df, results, paths: dict[str, str]) -> str:
    desc_rows = "".join(
        f"<tr>"
        f"<td>{r['Değişken']}</td>"
        f"<td>{int(r['n'])}</td>"
        f"<td>{fmt_num(r['Ortalama'], 2)}</td>"
        f"<td>{fmt_num(r['Medyan (Q2)'], 1)}</td>"
        f"<td>{fmt_num(r['Varyans (s²)'], 2)}</td>"
        f"<td>{fmt_num(r['Std. Sapma (s)'], 2)}</td>"
        f"<td>{int(r['Min'])}</td>"
        f"<td>{fmt_num(r['Q1'], 1)}</td>"
        f"<td>{fmt_num(r['Q3'], 1)}</td>"
        f"<td>{int(r['Max'])}</td>"
        f"<td>{fmt_num(r['IQR'], 1)}</td>"
        f"<td>{int(r['Aykırı Sayısı'])}</td>"
        f"<td>{fmt_num(r['Çarpıklık'], 2)}</td>"
        f"</tr>"
        for _, r in desc_df.iterrows()
    )

    cov_header = "<tr><th></th>" + "".join(f"<th>{c}</th>" for c in cov_df.columns) + "</tr>"
    cov_rows = "".join(
        "<tr><td>" + idx + "</td>" + "".join(f"<td>{fmt_num(cov_df.loc[idx, col], 1)}</td>" for col in cov_df.columns) + "</tr>"
        for idx in cov_df.index
    )

    ver_max_err = float(ver_df.drop(columns=["Değişken"]).to_numpy().max())

    hp_out = get_outlier_records(df, "HP").head(6)
    hp_out_rows = "".join(
        f"<tr><td>{int(r['#'])}</td><td>{html.escape(str(r['Name']))}</td><td>{html.escape(str(r['Type 1']))}</td>"
        f"<td>{int(r['Generation'])}</td><td>{html.escape(str(r['Legendary_Label']))}</td><td>{int(r['HP'])}</td></tr>"
        for _, r in hp_out.iterrows()
    )

    comp_df = build_comparative_table(results)
    comp_rows = "".join(
        f"<tr>"
        f"<td>{r['ID']}</td>"
        f"<td>{html.escape(r['Test'])}</td>"
        f"<td>{html.escape(r['Yön'])}</td>"
        f"<td>{fmt_num(r['Test İst. (Elle)'], 4)}</td>"
        f"<td>{fmt_num(r['Test İst. (Küt.)'], 4)}</td>"
        f"<td>{r['|Δ İst.|']}</td>"
        f"<td>{r['p-değeri']}</td>"
        f"<td>{html.escape(r['α = 0,01'])}</td>"
        f"<td>{html.escape(r['α = 0,05'])}</td>"
        f"<td>{html.escape(r['α = 0,10'])}</td>"
        f"</tr>"
        for _, r in comp_df.iterrows()
    )

    test_sections = "".join(render_test_section(r, i + 1, paths) for i, r in enumerate(results))

    logo_html = (
        f'<img class="ytu-logo" src="../assets/ytu_logo.png" alt="Yıldız Teknik Üniversitesi Logosu">'
        if YTU_LOGO_PATH.exists()
        else ""
    )
    live_line = (
        f'<p><b>Canlı Arayüz Linki:</b> <a href="{LIVE_APP_URL}">{LIVE_APP_URL}</a></p>'
        if LIVE_APP_URL.strip()
        else ""
    )

    return f"""<!DOCTYPE html>
<html lang="tr">
<head>
<meta charset="UTF-8">
<title>BLM2011 Proje Raporu - Pokémon Veri Seti Hipotez Testleri</title>
<style>
  @page {{
    size: A4 portrait;
    margin: 14mm 17mm 14mm 17mm;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    font-family: "Times New Roman", "Liberation Serif", Georgia, serif;
    color: #000000;
    background: #FFFFFF;
    font-size: 9.7pt;
    line-height: 1.32;
    margin: 0;
  }}

  /* Kapak Sayfası - Klasik YTÜ Bilgisayar Mühendisliği Formatı */
  .cover {{
    height: 266mm;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
    align-items: center;
    text-align: center;
    padding: 8mm 6mm 14mm 6mm;
    page-break-after: always;
  }}
  .cover-univ {{
    font-size: 13.5pt;
    font-weight: bold;
    line-height: 1.35;
    letter-spacing: 0.3px;
  }}
  .ytu-logo {{
    width: 39mm;
    height: auto;
    margin-top: 8mm;
  }}
  .cover-course {{
    font-size: 15.5pt;
    font-weight: bold;
    line-height: 1.35;
  }}
  .cover-title {{
    font-size: 13.5pt;
    font-weight: bold;
    line-height: 1.45;
  }}
  .cover-meta {{
    font-size: 10.2pt;
    line-height: 1.52;
  }}
  .cover-meta p {{
    margin: 0;
    text-indent: 0;
    text-align: center;
  }}
  .cover-meta a {{
    color: #0563C1;
    text-decoration: underline;
  }}

  /* Başlıklar ve Paragraflar */
  h2 {{
    font-size: 11.8pt;
    font-weight: bold;
    color: #000000;
    margin: 15pt 0 6pt 0;
    break-after: avoid;
    page-break-after: avoid;
  }}
  h3 {{
    font-size: 10.6pt;
    font-weight: bold;
    color: #000000;
    margin: 12pt 0 4pt 0;
    break-after: avoid;
    page-break-after: avoid;
  }}
  p.subhead {{
    font-size: 10.2pt;
    font-weight: bold;
    text-indent: 0;
    margin: 7pt 0 2.5pt 0;
    break-after: avoid;
    page-break-after: avoid;
  }}
  p.body {{
    margin: 0 0 5.5pt 0;
    text-align: justify;
    text-indent: 9mm;
  }}
  p.body.no-indent {{
    text-indent: 0;
  }}
  p.formula {{
    text-align: center;
    font-weight: bold;
    font-size: 10.3pt;
    margin: 6pt 0 6pt 0;
    text-indent: 0;
    break-inside: avoid;
  }}
  p.muted-italic {{
    font-size: 9.2pt;
    font-style: italic;
    color: #222222;
  }}
  ul, ol {{
    margin: 2pt 0 6pt 0;
    padding-left: 7mm;
  }}
  li {{
    margin-bottom: 2.5pt;
    text-align: justify;
  }}
  ul.tight-list li {{
    margin-bottom: 1.8pt;
  }}

  /* Düz Siyah Çerçeveli Klasik Word Tabloları */
  table.classic-table {{
    width: 100%;
    border-collapse: collapse;
    margin: 4pt 0 8pt 0;
    font-size: 9.0pt;
    break-inside: avoid;
    page-break-inside: avoid;
  }}
  table.classic-table th, table.classic-table td {{
    border: 0.7pt solid #000000;
    padding: 3pt 4.2pt;
    text-align: center;
    vertical-align: middle;
    background: #FFFFFF;
    color: #000000;
  }}
  table.classic-table th {{
    font-weight: bold;
  }}
  table.classic-table.left-align td, table.classic-table.left-align th {{
    text-align: left;
  }}
  table.classic-table.compact {{
    font-size: 8.2pt;
  }}
  table.classic-table.compact th, table.classic-table.compact td {{
    padding: 2.3pt 3pt;
  }}
  p.table-caption {{
    font-size: 9.8pt;
    font-weight: bold;
    text-indent: 0;
    margin: 7pt 0 2pt 0;
    break-after: avoid;
    page-break-after: avoid;
  }}

  /* Grafikler */
  figure {{
    margin: 6pt 0 8pt 0;
    text-align: center;
    break-inside: avoid;
    page-break-inside: avoid;
  }}
  figure img {{
    max-width: 100%;
    height: auto;
    display: block;
    margin: 0 auto;
  }}
  figure.single-wide img {{
    max-height: 76mm;
  }}
  figure.single-tall img {{
    max-height: 92mm;
  }}
  figcaption {{
    font-size: 8.6pt;
    font-style: italic;
    margin-top: 2.5pt;
    color: #222222;
  }}
  .fig-pair {{
    display: flex;
    gap: 4mm;
    align-items: flex-start;
    margin: 5pt 0 6pt 0;
    break-inside: avoid;
    page-break-inside: avoid;
  }}
  .fig-pair figure {{
    flex: 1;
    margin: 0;
  }}
  .fig-pair figure img {{
    max-height: 46mm;
    width: 100%;
    object-fit: contain;
  }}
  .fig-tri {{
    display: flex;
    gap: 2.5mm;
    margin: 4pt 0 6pt 0;
    break-inside: avoid;
    page-break-inside: avoid;
  }}
  .fig-tri figure {{
    flex: 1;
    margin: 0;
  }}
  .fig-tri figure img {{
    max-height: 33mm;
    width: 100%;
    object-fit: contain;
  }}
  .test-section {{
    margin-top: 6pt;
    page-break-before: always;
  }}
  .test-section h3 {{
    margin-top: 2pt;
  }}
  p.subhead {{
    font-size: 9.8pt;
    font-weight: bold;
    text-indent: 0;
    margin: 5pt 0 2pt 0;
    break-after: avoid;
    page-break-after: avoid;
  }}
  .keep-together {{
    break-inside: avoid;
    page-break-inside: avoid;
  }}
  a {{
    color: #0563C1;
    text-decoration: underline;
  }}
</style>
</head>
<body>

<!-- KAPAK SAYFASI -->
<div class="cover">
  <div>
    <div class="cover-univ">
      YILDIZ TEKNİK ÜNİVERSİTESİ<br>
      BİLGİSAYAR MÜHENDİSLİĞİ BÖLÜMÜ
    </div>
    {logo_html}
  </div>

  <div class="cover-course">
    BLM2011<br>
    İstatistik ve Olasılık Hesapları
  </div>

  <div class="cover-title">
    Veri Setleri Üzerinde Hipotez Testlerinin Uygulanması<br>
    Proje Ödevi (Pokémon Veri Seti)
  </div>

  <div class="cover-meta">
    <p><b>İsimler:</b> {html.escape(STUDENT_1_NAME)} / {html.escape(STUDENT_2_NAME)}</p>
    <p><b>Öğrenci Numaraları:</b> {html.escape(STUDENT_1_ID)} / {html.escape(STUDENT_2_ID)}</p>
    <p><b>Veri Seti Linki:</b> <a href="{DATASET_URL}">{DATASET_URL}</a></p>
    <p><b>GitHub Deposu:</b> <a href="{GITHUB_URL}">{GITHUB_URL}</a></p>
    {live_line}
    <p><b>Teslim Tarihi:</b> 27 Aralık 2026</p>
  </div>
</div>

<!-- BÖLÜM 1 -->
<h2>1. Kullanılan Veri Setinin Tanıtımı ve Ön İşleme</h2>
<p class="body">
  Bu projenin ilk aşamasında Kaggle platformundan açık erişimli olarak temin edilen <b>Pokémon with stats</b>
  (abcsds/pokemon, Alberto Barradas) veri seti incelenmiştir. Veri setine
  <a href="{DATASET_URL}">{DATASET_URL}</a> bağlantısından ulaşılabilmektedir. Veri seti 1. nesilden 6. nesle kadar
  yer alan Pokémon karakterlerinin temel savaş istatistiklerini, birincil ve ikincil tiplerini, nesil bilgilerini
  ve efsanevi (Legendary) olma durumlarını içermektedir.
</p>
<p class="body">
  Veri seti toplam <b>{prep['n_rows']} gözlem</b> ve <b>{prep['n_cols_raw']} ham sütundan</b> oluşmaktadır;
  dolayısıyla proje yönergesindeki en az 100 gözlem şartı fazlasıyla sağlanmaktadır. Bu {prep['n_rows']} kaydın
  <b>{prep['n_unique_pokedex']}</b> tanesi benzersiz Pokédex (#) numarasına sahipken, kalan <b>{prep['n_alt_forms']}</b>
  satır Mega ({prep['n_mega']} adet) ve diğer alternatif formlardan oluşmaktadır.
</p>

<p class="table-caption">Veri Setindeki Değişkenler ve Türleri:</p>
<table class="classic-table left-align compact">
  <thead>
    <tr><th style="width:20%">Değişken</th><th style="width:20%">Değişken Türü</th><th>Açıklama</th></tr>
  </thead>
  <tbody>
    <tr><td>#</td><td>Ayrık Sayısal (Kimlik)</td><td>Pokédex numarası (1-721). Mega ve alternatif formlar aynı numarayı paylaşır.</td></tr>
    <tr><td>Name</td><td>Kategorik (Nominal)</td><td>Pokémon veya alternatif form adı (800 benzersiz isim).</td></tr>
    <tr><td>Type 1</td><td>Kategorik (Nominal)</td><td>Birincil element tipi (toplam 18 farklı sınıf).</td></tr>
    <tr><td>Type 2</td><td>Kategorik (Nominal)</td><td>İkincil element tipi (414 dolu, 386 boş).</td></tr>
    <tr><td>Total</td><td>Nicel (Oran)</td><td>Altı temel savaş özelliğinin toplamı (180-780).</td></tr>
    <tr><td>HP, Attack, Defense, Sp. Atk, Sp. Def, Speed</td><td>Nicel (Oran)</td><td>Can puanı, fiziksel ve özel saldırı/savunma, hız değerleri.</td></tr>
    <tr><td>Generation</td><td>Kategorik (Ordinal)</td><td>Karakterin tanıtıldığı nesil (1-6).</td></tr>
    <tr><td>Legendary</td><td>Kategorik (İkili)</td><td>Efsanevi durumu (True: 65 [%8.125], False: 735 [%91.875]).</td></tr>
    <tr><td>Has_Type2 / Gen_Group</td><td>Kategorik (Türetilmiş)</td><td>Hipotez testleri için oluşturulan çift tiplilik ve Gen 1-3 / Gen 4-6 grupları.</td></tr>
  </tbody>
</table>

<p class="subhead">Veri Ön İşleme ve Veri Kalitesi Kontrolleri:</p>
<ul>
  <li><b>Eksik Değerler:</b> Type 2 dışındaki sütunlarda eksik değer bulunmamaktadır (0). Type 2 içindeki 386 boş hücre kayıp veri olmayıp Pokémon'un tek tipli olduğunu gösterdiğinden "Yok (Tek Tipli)" olarak etiketlenmiş ve analizde kullanılmak üzere <b>Has_Type2</b> ikili sütunu türetilmiştir.</li>
  <li><b>Tekrarlı Kayıtlar ve Alt Formlar:</b> İsim bazında tekrar eden satır yoktur (0). Ancak 79 satır aynı Pokédex numarasına ait Mega (48) veya alternatif form (Deoxys, Rotom, Kyurem vb.) olduğundan, bağımsızlık varsayımı üzerindeki etkiyi kontrol etmek amacıyla her hipotez testinin sonunda 721 benzersiz temel form üzerinde duyarlılık kontrolü verilmiştir.</li>
  <li><b>Tutarlılık Kontrolü:</b> 800 satırın 799'unda <b>Total = HP + Attack + Defense + Sp. Atk + Sp. Def + Speed</b> eşitliği sağlanmaktadır. Yalnızca Kaggle kaynaklı <b>GengarMega Gengar</b> (#94) satırında Total değeri 600 iken alt istatistiklerin toplamı 580 çıkmaktadır (kaynak dosyada Sp. Def değerinin 75 yazılmasından kaynaklanır). Ham veriye müdahale etmemek adına bu kayıt değiştirilmeden burada raporlanmıştır.</li>
</ul>

<!-- BÖLÜM 2 -->
<h2>2. Betimsel İstatistikler ve Veri Görselleştirme</h2>
<p class="body">
  Hipotez testlerine geçmeden önce nicel değişkenlerin tamamı için aritmetik ortalama, medyan (Q2), örneklem varyansı
  (n - 1 ile, ddof = 1), standart sapma, minimum ve maksimum değerler, çeyrekler (Q1, Q2, Q3), çeyrekler açıklığı (IQR),
  aykırı değer sayıları ve çarpıklık değerleri doğrudan matematiksel formüller kodlanarak hesaplanmıştır. Elde edilen
  sonuçlar pandas kütüphanesiyle doğrulanmış olup en büyük mutlak fark <b>{ver_max_err:.2e}</b> mertebesindedir.
</p>

<p class="table-caption">Nicel Değişkenlere Ait Betimsel İstatistik Tablosu:</p>
<table class="classic-table compact">
  <thead>
    <tr>
      <th>Değişken</th><th>n</th><th>Ortalama</th><th>Medyan</th><th>Varyans (s<sup>2</sup>)</th>
      <th>Std. (s)</th><th>Min</th><th>Q1</th><th>Q3</th><th>Max</th><th>IQR</th><th>Aykırı</th><th>Çarpıklık</th>
    </tr>
  </thead>
  <tbody>{desc_rows}</tbody>
</table>

<figure class="single-wide">
  <img src="{paths['hist_grid']}" alt="Nicel değişkenlerin histogram dağılımları">
  <figcaption>Şekil 1: Nicel değişkenlerin histogram, yoğunluk eğrisi, ortalama, medyan ve çarpıklık grafikleri.</figcaption>
</figure>

<figure class="single-wide">
  <img src="{paths['boxplots']}" alt="Nicel değişkenlerin kutu grafikleri">
  <figcaption>Şekil 2: Total ve temel altı özelliğin kutu grafikleri (1.5 × IQR aykırı değer tespiti).</figcaption>
</figure>

<p class="subhead">Grafik Yorumu:</p>
<ul>
  <li><b>Simetrik ve Hafif Çarpık Değişkenler:</b> Total değişkeni oldukça simetrik bir dağılıma sahiptir (çarpıklık = 0.15) ve IQR yöntemine göre hiç aykırı değer içermemektedir. Speed değişkeni ise hafif sağa çarpıktır (0.36) ve yalnızca 2 aykırı gözlem barındırmaktadır.</li>
  <li><b>Belirgin Sağa Çarpıklık ve Aykırı Değerler:</b> HP (çarpıklık = 1.57, 19 aykırı değer) ve Defense (çarpıklık = 1.16, 13 aykırı değer) belirgin biçimde sağa çarpıktır. Bu durum Blissey (HP = 255), Chansey (HP = 250), SteelixMega (Defense = 230) ve Shuckle (Defense = 230) gibi tek bir alana odaklanmış uç karakterlerden kaynaklanmaktadır. Attack, Sp. Atk ve Sp. Def değişkenleri ise orta düzeyde sağa çarpık yapıdadır (7-10 aykırı değer).</li>
</ul>

<div class="keep-together">
  <p class="table-caption">HP Değişkenindeki En Uç Aykırı Değerler (Üst Sınır = 125.0):</p>
  <table class="classic-table compact" style="width:78%; margin:3pt auto 8pt auto;">
    <thead><tr><th>#</th><th>İsim</th><th>Type 1</th><th>Nesil</th><th>Sınıf</th><th>HP</th></tr></thead>
    <tbody>{hp_out_rows}</tbody>
  </table>
</div>

<h3>2.1 Değişkenler Arası Kovaryans ve Korelasyon</h3>
<p class="body">
  Nicel değişkenlerin birlikte değişim yönünü ve gücünü incelemek amacıyla örneklem kovaryans matrisi
  Cov(X, Y) = Σ(x<sub>i</sub> - x̄)(y<sub>i</sub> - ȳ) / (n - 1) bağıntısıyla hesaplanmış ve Pearson korelasyon
  katsayılarıyla birlikte görselleştirilmiştir.
</p>

<p class="table-caption">Örneklem Kovaryans Matrisi:</p>
<table class="classic-table compact">
  <thead>{cov_header}</thead>
  <tbody>{cov_rows}</tbody>
</table>

<figure class="single-wide">
  <img src="{paths['cov_corr']}" alt="Kovaryans ve korelasyon ısı haritası">
  <figcaption>Şekil 3: Örneklem kovaryans matrisi (sol) ve Pearson korelasyon matrisi (sağ).</figcaption>
</figure>

<p class="subhead">Kovaryans ve Korelasyon Yorumu:</p>
<p class="body">
  Tüm değişken çiftleri arasında pozitif kovaryans gözlenmektedir; yani bir istatistik yükseldiğinde diğerleri de
  ortalama olarak artış eğilimindedir. Total ile en yüksek doğrusal ilişki Sp. Atk (Cov = 2933.3, r = 0.75) ve Attack
  (Cov = 2866.6, r = 0.74) arasındadır. En zayıf ilişki ise Defense ile Speed arasındadır (Cov = 13.8, r = 0.02); bu durum
  oyun dengesinde yüksek savunmalı tank karakterlerin genellikle düşük hızda tasarlandığını göstermektedir. Ayrıca
  Defense ve Sp. Def arasındaki r = 0.51 düzeyindeki pozitif korelasyon, T4 bağımlı t-testinin tercih edilmesini
  sayısal olarak desteklemektedir.
</p>

<h3>2.2 Kategorik Değişkenlerin Görselleştirilmesi</h3>
<figure class="single-tall">
  <img src="{paths['categorical']}" alt="Kategorik değişken grafikleri">
  <figcaption>Şekil 4: Type 1 dağılımı, nesil sayıları, efsanevi oranı ve nesil gruplarına göre çift tiplilik yüzdeleri.</figcaption>
</figure>
<p class="body">
  Birincil tip dağılımında en kalabalık sınıf Water (112), ardından Normal (98), Grass (70) ve Bug (69) gelmektedir;
  en az temsil edilen sınıf ise Flying (4) tipidir. Toplam 800 Pokémon'un 65 tanesi (%8.125) efsanevidir.
  İlk üç nesilde (Gen 1-3) çift tipli Pokémon oranı %49.8 iken son üç nesilde (Gen 4-6) %54.1'e çıkmıştır; bu farkın
  istatistiksel olarak anlamlı olup olmadığı T5 testiyle sınanmıştır.
</p>

<!-- BÖLÜM 3 -->
<h2>3. Araştırma Soruları ve Kullanılan İstatistiksel Yöntemler</h2>
<p class="body">
  Ödev yönergesinde talep edilen beş farklı hipotez testinin her biri için bir araştırma sorusu oluşturulmuştur.
  Soruların bir kısmı çift yönlü (T1, T4, T5), bir kısmı ise tek yönlü sol kuyruk (T2) ve sağ kuyruk (T3) olarak
  kurgulanmıştır.
</p>

<table class="classic-table left-align compact">
  <thead>
    <tr><th style="width:6%">ID</th><th style="width:23%">Hipotez Testi</th><th style="width:16%">Yön</th><th>Araştırma Sorusu</th><th style="width:18%">Hipotezler</th></tr>
  </thead>
  <tbody>
    <tr><td>T1</td><td>Tek Örneklem Ortalama t-Testi</td><td>Çift Yönlü</td><td>Ortalama HP değeri 70'ten farklı mıdır?</td><td>H<sub>0</sub>: μ = 70<br>H<sub>1</sub>: μ ≠ 70</td></tr>
    <tr><td>T2</td><td>Tek Örneklem Oran z-Testi</td><td>Tek Yönlü (Sol)</td><td>Efsanevi Pokémon oranı %10'dan düşük müdür?</td><td>H<sub>0</sub>: p ≥ 0.10<br>H<sub>1</sub>: p &lt; 0.10</td></tr>
    <tr><td>T3</td><td>Bağımsız İki Örneklem t-Testi (Welch)</td><td>Tek Yönlü (Sağ)</td><td>Efsanevi Pokémon'ların ortalama Total gücü normal olanlardan yüksek midir?</td><td>H<sub>0</sub>: μ<sub>1</sub> ≤ μ<sub>2</sub><br>H<sub>1</sub>: μ<sub>1</sub> &gt; μ<sub>2</sub></td></tr>
    <tr><td>T4</td><td>Bağımlı İki Örneklem t-Testi</td><td>Çift Yönlü</td><td>Aynı Pokémon'un Defense ve Sp. Def ortalamaları farklı mıdır?</td><td>H<sub>0</sub>: μ<sub>d</sub> = 0<br>H<sub>1</sub>: μ<sub>d</sub> ≠ 0</td></tr>
    <tr><td>T5</td><td>İki Örneklem Oran z-Testi</td><td>Çift Yönlü</td><td>Gen 1-3 ve Gen 4-6 arasında çift tipli oranı farklı mıdır?</td><td>H<sub>0</sub>: p<sub>1</sub> = p<sub>2</sub><br>H<sub>1</sub>: p<sub>1</sub> ≠ p<sub>2</sub></td></tr>
  </tbody>
</table>

<p class="subhead">Hesaplama ve Doğrulama İlkeleri:</p>
<ul>
  <li><b>Elle Formül Kodlama:</b> Tüm istatistikler, standart hatalar, serbestlik dereceleri, kritik değerler ve p-değerleri <i>stats_core.py</i> dosyasında açık matematiksel formüllerle kodlanmıştır (örneklem varyansı için n - 1 Bessel düzeltmesi kullanılmıştır).</li>
  <li><b>Hazır Kütüphane Kontrolü:</b> Elde edilen değerler <i>scipy.stats</i> ve <i>statsmodels</i> ile doğrulanmıştır. Özellikle tek örneklem oran testinde <i>proportions_ztest</i> fonksiyonunun varsayılan olarak paydada p̂(1 - p̂) kullanması nedeniyle, ders formülündeki p<sub>0</sub>(1 - p<sub>0</sub>) ifadesiyle birebir uyum için <b>prop_var = 0.10</b> parametresi verilmiştir. Bağımsız iki örneklem testinde Levene testi varyansların farklı olduğunu gösterdiğinden (p &lt; 0.001) Welch düzeltmesi (<b>equal_var = False</b>) seçilmiştir.</li>
  <li><b>Merkezi Limit Teoremi (CLT):</b> Tüm örneklem büyüklükleri 30'un çok üzerinde olduğundan (n<sub>1</sub> = 65, n<sub>2</sub> = 735, n = 800), ham dağılımlarda çarpıklık görülse dahi örneklem ortalamalarının dağılımı CLT gereği yaklaşık normal kabul edilmiştir.</li>
</ul>

<!-- BÖLÜM 4 -->
<h2 style="page-break-before: always; margin-top: 0;">4. Hipotez Testlerinin Uygulanması</h2>
<p class="body no-indent" style="margin-bottom: -4pt;">
  Aşağıdaki alt bölümlerde beş hipotez testinin her biri yönergede belirtilen 11 adımın tamamını kapsayacak biçimde
  sunulmuştur. T1 testi hemen aşağıdan devam etmekte olup diğer testler okunabilirlik açısından kendi sayfasında yer almaktadır.
</p>
{test_sections.replace('class="test-section"', 'class="keep-together" style="margin-top:10pt;"', 1)}

<!-- BÖLÜM 5 -->
<h2 style="page-break-before: always;">5. Karşılaştırmalı Analiz (α = 0.01, 0.05, 0.10) ve Genel Değerlendirme</h2>
<p class="body">
  Uygulanan beş hipotez testinin elle hesaplanan test istatistikleri, hazır kütüphane doğrulama değerleri,
  mutlak farkları ve üç farklı anlamlılık düzeyindeki istatistiksel kararları aşağıdaki tabloda toplu olarak
  karşılaştırılmıştır.
</p>

<table class="classic-table compact">
  <thead>
    <tr>
      <th>ID</th><th>Test</th><th>Yön</th><th>Elle İst.</th><th>Küt. İst.</th><th>|Δ İst.|</th><th>p-Değeri</th>
      <th>α = 0.01</th><th>α = 0.05</th><th>α = 0.10</th>
    </tr>
  </thead>
  <tbody>{comp_rows}</tbody>
</table>

<p class="subhead">Anlamlılık Düzeyindeki (α) Değişimin Etkisi:</p>
<ul>
  <li><b>Genel Eğilim:</b> Anlamlılık düzeyi büyüdükçe (0.01 → 0.05 → 0.10) ret bölgesi genişlemekte, kritik eşikler sıfıra yaklaşmakta ve H<sub>0</sub> hipotezinin reddedilmesi kolaylaşmaktadır. Bunun karşılığında Tip I hata (doğru H<sub>0</sub>'ı yanlışlıkla reddetme) riski artarken Tip II hata olasılığı azalmaktadır.</li>
  <li><b>T2 (Tek Örneklem Oran z-Testi, p = 0.0385):</b> Sınırda bir p-değeri elde edildiği için α seçimi kararı doğrudan değiştirmektedir. Katı α = 0.01 düzeyinde H<sub>0</sub> reddedilemezken α = 0.05 ve α = 0.10 düzeylerinde H<sub>0</sub> reddedilmektedir.</li>
  <li><b>T4 (Bağımlı İki Örneklem t-Testi, p = 0.0584):</b> Geleneksel α = 0.05 ve katı α = 0.01 düzeylerinde fiziksel ve özel savunma arasındaki ≈2 puanlık fark istatistiksel olarak anlamlı değildir; yalnızca esnek α = 0.10 düzeyinde H<sub>0</sub> reddedilmektedir. Ayrıca pratik etki büyüklüğünün (Cohen's d = 0.067) oldukça düşük olması, istatistiksel anlamlılık ile pratik önemin ayrı değerlendirilmesi gerektiğini göstermektedir.</li>
  <li><b>Kararı Değişmeyen Testler (T1, T3, T5):</b> T3 testinde kanıt son derece güçlü olduğu için (p = 4.68e-47) tüm α düzeylerinde H<sub>0</sub> reddedilmiştir. T1 (p = 0.4119) ve T5 (p = 0.2243) testlerinde ise kanıt zayıf olduğundan α değişimi sonucu etkilememiştir.</li>
</ul>

<p class="subhead">Sınırda Testler (T2 ve T4) İçin Teorik Dağılım Karşılaştırması:</p>
<div class="fig-tri">
  <figure><img src="{paths['T2_a01']}" alt="T2 alpha 0.01"><figcaption>T2, α = 0.01 (Reddedilemez)</figcaption></figure>
  <figure><img src="{paths['T2_a05']}" alt="T2 alpha 0.05"><figcaption>T2, α = 0.05 (Reddedilir)</figcaption></figure>
  <figure><img src="{paths['T2_a10']}" alt="T2 alpha 0.10"><figcaption>T2, α = 0.10 (Reddedilir)</figcaption></figure>
</div>
<div class="fig-tri">
  <figure><img src="{paths['T4_a01']}" alt="T4 alpha 0.01"><figcaption>T4, α = 0.01 (Reddedilemez)</figcaption></figure>
  <figure><img src="{paths['T4_a05']}" alt="T4 alpha 0.05"><figcaption>T4, α = 0.05 (Reddedilemez)</figcaption></figure>
  <figure><img src="{paths['T4_a10']}" alt="T4 alpha 0.10"><figcaption>T4, α = 0.10 (Reddedilir)</figcaption></figure>
</div>

<p class="subhead">Genel Sonuç:</p>
<p class="body">
  Elde edilen istatistiksel bulgular, Pokémon tasarımında efsanevi karakterlerin normal karakterlere kıyasla belirgin bir
  toplam güç üstünlüğüne sahip olduğunu (T3, ortalama fark +220.17 puan), efsanevi Pokémon oranının %95 güven düzeyinde
  %10'un altında kaldığını (T2, %8.125), ortalama HP değerinin 70 referans değeriyle uyumlu olduğunu (T1), fiziksel ve
  özel savunma değerlerinin birbirine oldukça yakın olduğunu (T4) ve nesiller ilerledikçe çift tipli Pokémon oranının
  istatistiksel açıdan anlamlı biçimde değişmediğini (T5) ortaya koymuştur.
</p>

<!-- BÖLÜM 6 -->
<div class="keep-together">
  <h2>6. Grup Üyelerinin Projeye Katkıları</h2>
  <table class="classic-table left-align compact">
    <thead><tr><th style="width:28%">Grup Üyesi</th><th style="width:14%">Katkı</th><th>Sorumluluklar</th></tr></thead>
    <tbody>
      <tr>
        <td><b>{html.escape(STUDENT_1_NAME)}</b> ({html.escape(STUDENT_1_ID)})</td>
        <td style="text-align:center;">%50</td>
        <td>Veri seti seçimi ve ön işleme, betimsel istatistikler, T1-T3 hipotez testlerinin elle formül kodlaması, rapor ve video sunumu.</td>
      </tr>
      <tr>
        <td><b>{html.escape(STUDENT_2_NAME)}</b> ({html.escape(STUDENT_2_ID)})</td>
        <td style="text-align:center;">%50</td>
        <td>Veri görselleştirmeleri, T4-T5 testleri ve kütüphane doğrulamaları, PokéStat Lab arayüzü, rapor düzenleme ve video sunumu.</td>
      </tr>
    </tbody>
  </table>
  <p class="body no-indent" style="font-size: 9pt; margin-top: 6pt;">
    <b>Kaynak Kod ve Arayüz:</b> Projenin tüm kaynak kodları (<i>app.py</i>, <i>stats_core.py</i>, <i>charts.py</i>,
    <i>data/Pokemon.csv</i>, <i>requirements.txt</i>, <i>baslat.bat</i>, <i>README.md</i>) teslim arşivinde ve
    <a href="{GITHUB_URL}">{GITHUB_URL}</a> adresinde yer almaktadır.
  </p>
</div>

</body>
</html>
"""


def main() -> None:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    df = load_data()
    prep = get_preprocessing_summary(df)
    desc_df = descriptive_table(df)
    cov_df = compute_covariance_matrix(df)
    corr_df = compute_correlation_matrix(df)
    ver_df = verify_descriptive_against_pandas(df)
    results = run_all_tests(df)

    print("1) Klasik akademik grafikler üretiliyor...")
    paths = generate_all_assets(df, results)

    print("2) HTML rapor yazılıyor...")
    html_text = build_html(df, prep, desc_df, cov_df, corr_df, ver_df, results, paths)
    HTML_PATH.write_text(html_text, encoding="utf-8")

    print("3) Chrome headless ile PDF oluşturuluyor...")
    if not CHROME_PATH.exists():
        raise FileNotFoundError(f"Chrome bulunamadı: {CHROME_PATH}")

    cmd = [
        str(CHROME_PATH),
        "--headless",
        "--disable-gpu",
        "--no-sandbox",
        "--no-pdf-header-footer",
        f"--print-to-pdf={PDF_PATH}",
        HTML_PATH.resolve().as_uri(),
    ]
    subprocess.run(cmd, check=True)
    print(f"Tamamlandı: {PDF_PATH} ({PDF_PATH.stat().st_size:,} bayt)")


if __name__ == "__main__":
    main()
