"""
BLM2011 Proje Raporu Derleyicisi
1. Tüm yüksek çözünürlüklü PNG grafikleri assets/ klasörüne üretir.
2. Tüm PDF gereksinimlerini içeren akademik HTML raporunu oluşturur.
3. Google Chrome headless moduyla report/BLM2011_Proje_Raporu.pdf dosyasını basar.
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
CHROME_PATH = Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe")

# === BURAYI TESLİM ÖNCESİ KENDİ BİLGİLERİNİZLE GÜNCELLEYİN ===
STUDENT_1_NAME = "Bilgehan Taşdelen"
STUDENT_1_ID = "24011012"
STUDENT_2_NAME = "Yağmur Cüre"
STUDENT_2_ID = "24011026"


def fmt_p(p: float) -> str:
    if p == 0.0:
        return "< 1×10⁻³⁰⁰"
    if p < 1e-4:
        return f"{p:.2e}"
    return f"{p:.4f}".replace(".", ",")


def fmt_tr(val: float, decimals: int = 3) -> str:
    return f"{val:.{decimals}f}".replace(".", ",")


def save_fig(fig: plt.Figure, name: str) -> str:
    path = ASSETS / name
    fig.savefig(path, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return f"../assets/{name}"


def generate_all_assets(df, results) -> dict[str, str]:
    ASSETS.mkdir(parents=True, exist_ok=True)
    paths: dict[str, str] = {}

    paths["hist_grid"] = save_fig(plot_all_histograms_grid(df), "hist_grid.png")
    paths["boxplots"] = save_fig(plot_all_boxplots(df), "boxplots_all.png")
    paths["categorical"] = save_fig(plot_categorical_overview(df), "categorical_overview.png")
    cov = compute_covariance_matrix(df)
    corr = compute_correlation_matrix(df)
    paths["cov_corr"] = save_fig(plot_covariance_and_correlation(cov, corr), "cov_corr_heatmap.png")

    for r in results:
        paths[f"{r.test_id}_ctx"] = save_fig(plot_test_context(df, r.test_id), f"{r.test_id}_context.png")
        paths[f"{r.test_id}_dist"] = save_fig(plot_theoretical_distribution(r, alpha=0.05), f"{r.test_id}_dist_005.png")

    # α duyarlılık şeridi için T2 ve T4 (0.01, 0.05, 0.10)
    for r in (results[1], results[3]):
        for a in ALPHA_LEVELS:
            tag = f"{int(a * 100):02d}"
            paths[f"{r.test_id}_a{tag}"] = save_fig(plot_theoretical_distribution(r, alpha=a), f"{r.test_id}_alpha_{tag}.png")

    return paths


def build_formula_html(test_id: str) -> str:
    formulas = {
        "T1": "t = (x̄ − μ₀) / (s / √n), &nbsp;&nbsp; df = n − 1",
        "T2": "z = (p̂ − p₀) / √[ p₀ · (1 − p₀) / n ]",
        "T3": "t = (x̄₁ − x̄₂) / √( s₁²/n₁ + s₂²/n₂ ), &nbsp;&nbsp; df = Welch–Satterthwaite",
        "T4": "dᵢ = x₁ᵢ − x₂ᵢ, &nbsp;&nbsp; t = (d̄ − 0) / (s<sub>d</sub> / √n), &nbsp;&nbsp; df = n − 1",
        "T5": "z = (p̂₁ − p̂₂) / √[ p̂<sub>p</sub>(1 − p̂<sub>p</sub>)(1/n₁ + 1/n₂) ], &nbsp;&nbsp; p̂<sub>p</sub> = (x₁+x₂)/(n₁+n₂)",
    }
    return f'<div class="formula">{formulas[test_id]}</div>'


def build_calc_details_html(r) -> str:
    s = r.summary_stats
    if r.test_id == "T1":
        return (
            f"n = {s['n']}, x̄ = {fmt_tr(s['x_bar'], 3)}, μ₀ = {s['mu0']:g}, "
            f"s² = {fmt_tr(s['s2'], 3)}, s = {fmt_tr(s['s'], 3)}, SE = {fmt_tr(s['se'], 4)}, df = {s['df']} "
            f"→ <b>t = {fmt_tr(r.test_stat_manual, 4)}</b> | %95 GA: [{fmt_tr(s['ci95_lo'], 2)}, {fmt_tr(s['ci95_hi'], 2)}]"
        )
    if r.test_id == "T2":
        return (
            f"n = {s['n']}, x = {s['x']}, p̂ = {fmt_tr(s['p_hat'], 5)} (%{fmt_tr(s['p_hat']*100, 2)}), p₀ = {fmt_tr(s['p0'], 2)}, "
            f"SE₀ = {fmt_tr(s['se0'], 5)} → <b>z = {fmt_tr(r.test_stat_manual, 4)}</b>"
        )
    if r.test_id == "T3":
        return (
            f"n₁ = {s['n1']}, x̄₁ = {fmt_tr(s['m1'], 2)}, s₁ = {fmt_tr(s['s1'], 2)} | "
            f"n₂ = {s['n2']}, x̄₂ = {fmt_tr(s['m2'], 2)}, s₂ = {fmt_tr(s['s2'], 2)} | "
            f"SE = {fmt_tr(s['se'], 4)}, df = {fmt_tr(s['df'], 2)}, Cohen’s d = {fmt_tr(s['cohens_d'], 2)} "
            f"→ <b>t = {fmt_tr(r.test_stat_manual, 4)}</b>"
        )
    if r.test_id == "T4":
        return (
            f"n = {s['n']}, x̄<sub>Def</sub> = {fmt_tr(s['mean1'], 2)}, x̄<sub>Sp.Def</sub> = {fmt_tr(s['mean2'], 2)}, "
            f"d̄ = {fmt_tr(s['d_bar'], 3)}, s<sub>d</sub> = {fmt_tr(s['s_d'], 3)}, SE<sub>d</sub> = {fmt_tr(s['se_d'], 4)}, "
            f"df = {s['df']}, r = {fmt_tr(s['corr_r'], 3)} → <b>t = {fmt_tr(r.test_stat_manual, 4)}</b>"
        )
    return (
        f"n₁ = {s['n1']}, x₁ = {s['x1']} (p̂₁ = {fmt_tr(s['p1_hat'], 4)}) | "
        f"n₂ = {s['n2']}, x₂ = {s['x2']} (p̂₂ = {fmt_tr(s['p2_hat'], 4)}) | "
        f"p̂<sub>p</sub> = {fmt_tr(s['p_pool'], 4)}, SE<sub>p</sub> = {fmt_tr(s['se_pool'], 5)} "
        f"→ <b>z = {fmt_tr(r.test_stat_manual, 4)}</b>"
    )


def render_test_section(r, paths: dict[str, str]) -> str:
    sym = "t" if r.distribution == "t" else "z"
    a05 = next(row for row in r.alpha_decisions if abs(row["alpha"] - 0.05) < 1e-9)
    dec_class = "badge-reject" if a05["reject_by_p"] else "badge-keep"

    assump_rows = "".join(
        f"<tr><td>{html.escape(a['Varsayım'])}</td><td><b>{html.escape(a['Sonuç'])}</b></td><td>{html.escape(a['Açıklama'])}</td></tr>"
        for a in r.assumptions
    )
    alpha_rows = "".join(
        f"<tr><td><b>α = {fmt_tr(row['alpha'], 2)}</b></td><td>{html.escape(row['crit_text'])}</td>"
        f"<td>{html.escape(row['region_text'])}</td><td>{fmt_p(r.p_value_manual)}</td>"
        f"<td>{'Red' if row['reject_by_crit'] else 'Reddedilemez'}</td>"
        f"<td>{'Red' if row['reject_by_p'] else 'Reddedilemez'}</td>"
        f"<td class=\"{'txt-reject' if row['reject_by_p'] else 'txt-keep'}\"><b>{row['decision']}</b></td></tr>"
        for row in r.alpha_decisions
    )

    return f"""
    <div class="test-card page-break-before">
      <div class="test-header">
        <div>
          <span class="test-id">{r.test_id}</span>
          <span class="test-title">{html.escape(r.short_name)} — {html.escape(r.title)}</span>
        </div>
        <span class="badge {dec_class}">α = 0,05: {a05['decision']}</span>
      </div>

      <table class="kv-table">
        <tr><th>1. Araştırma Sorusu</th><td>{html.escape(r.research_question)}</td></tr>
        <tr><th>2. Hipotezler</th><td><b>{html.escape(r.h0)}</b> &nbsp;&nbsp;|&nbsp;&nbsp; <b>{html.escape(r.h1)}</b></td></tr>
        <tr><th>3. Test Yönü</th><td>{html.escape(r.tail_label)}</td></tr>
        <tr><th>4. Test Seçimi ve Gerekçesi</th><td>{html.escape(r.justification)}</td></tr>
      </table>

      <h4>5. Varsayımların İncelenmesi</h4>
      <table class="data-table compact">
        <thead><tr><th style="width:24%">Varsayım</th><th style="width:18%">Durum</th><th>Değerlendirme</th></tr></thead>
        <tbody>{assump_rows}</tbody>
      </table>

      <h4>6–7. Anlamlılık Düzeyi, Formül ve Hesaplama (Elle Kodlama + Kütüphane Doğrulaması)</h4>
      <p class="small">Testler <b>α ∈ {{0,01; 0,05; 0,10}}</b> düzeylerinde ayrı ayrı değerlendirilmiştir; ana grafikler α = 0,05 için gösterilmiştir.</p>
      {build_formula_html(r.test_id)}
      <p class="calc-line">{build_calc_details_html(r)}</p>
      <div class="verify-box">
        <b>Doğrulama ({html.escape(r.lib_name)}):</b>
        Elle {sym} = <b>{fmt_tr(r.test_stat_manual, 4)}</b> | Kütüphane {sym} = <b>{fmt_tr(r.test_stat_lib, 4)}</b> |
        |Δ{sym}| = {abs(r.test_stat_manual - r.test_stat_lib):.2e} | p = <b>{fmt_p(r.p_value_manual)}</b>.
        <br><span class="muted">{html.escape(r.lib_note)}</span>
      </div>

      <h4>8–10. Kritik Değerler, Ret Bölgeleri, p-değeri ve İki Yöntemli Karar</h4>
      <table class="data-table compact center-cells">
        <thead>
          <tr><th>α</th><th>Kritik Değer</th><th>Ret Bölgesi</th><th>p-değeri</th><th>Kritik Yöntem</th><th>p-değeri Yöntemi</th><th>Sonuç</th></tr>
        </thead>
        <tbody>{alpha_rows}</tbody>
      </table>

      <div class="fig-row">
        <figure style="flex:0.88">
          <img src="{paths[f'{r.test_id}_ctx']}" alt="{r.test_id} bağlam grafiği">
          <figcaption>Şekil: {r.test_id} veri dağılımı ve grup/referans kıyaslaması.</figcaption>
        </figure>
        <figure style="flex:1.12">
          <img src="{paths[f'{r.test_id}_dist']}" alt="{r.test_id} teorik dağılım">
          <figcaption>Şekil: {r.test_id} teorik {sym}-dağılımı (α = 0,05 ret bölgesi, test istatistiği ve p-değeri alanı).</figcaption>
        </figure>
      </div>

      <div class="interp-box">
        <b>11. Araştırma Sorusu Kapsamında Yorum:</b> {html.escape(r.general_interpretation)}
        <br><span class="sens-note"><b>Duyarlılık:</b> {html.escape(r.sensitivity_note)}</span>
      </div>
    </div>
    """


def build_html(df, prep, desc_df, cov_df, corr_df, ver_df, results, paths: dict[str, str]) -> str:
    desc_rows = "".join(
        f"<tr><td><b>{r['Değişken']}</b></td><td>{int(r['n'])}</td>"
        f"<td>{fmt_tr(r['Ortalama'], 2)}</td><td>{fmt_tr(r['Medyan (Q2)'], 1)}</td>"
        f"<td>{fmt_tr(r['Varyans (s²)'], 2)}</td><td>{fmt_tr(r['Std. Sapma (s)'], 2)}</td>"
        f"<td>{int(r['Min'])}</td><td>{fmt_tr(r['Q1'], 1)}</td><td>{fmt_tr(r['Q3'], 1)}</td>"
        f"<td>{int(r['Max'])}</td><td>{fmt_tr(r['IQR'], 1)}</td><td>{int(r['Aykırı Sayısı'])}</td>"
        f"<td>{fmt_tr(r['Çarpıklık'], 2)}</td></tr>"
        for _, r in desc_df.iterrows()
    )

    cov_header = "<tr><th></th>" + "".join(f"<th>{c}</th>" for c in cov_df.columns) + "</tr>"
    cov_rows = "".join(
        "<tr><th>" + idx + "</th>" + "".join(f"<td>{fmt_tr(cov_df.loc[idx, col], 1)}</td>" for col in cov_df.columns) + "</tr>"
        for idx in cov_df.index
    )

    ver_max_err = float(ver_df.drop(columns=["Değişken"]).to_numpy().max())

    # HP en uç aykırı örneklerinden kısa tablo
    hp_out = get_outlier_records(df, "HP").head(6)
    hp_out_rows = "".join(
        f"<tr><td>{int(r['#'])}</td><td>{html.escape(str(r['Name']))}</td><td>{html.escape(str(r['Type 1']))}</td>"
        f"<td>{int(r['Generation'])}</td><td>{html.escape(str(r['Legendary_Label']))}</td><td><b>{int(r['HP'])}</b></td></tr>"
        for _, r in hp_out.iterrows()
    )

    comp_df = build_comparative_table(results)
    comp_rows = "".join(
        f"<tr><td><b>{r['ID']}</b></td><td>{html.escape(r['Test'])}</td><td>{html.escape(r['Yön'])}</td>"
        f"<td>{fmt_tr(r['Test İst. (Elle)'], 4)}</td><td>{fmt_tr(r['Test İst. (Küt.)'], 4)}</td>"
        f"<td>{r['|Δ İst.|']}</td><td>{r['p-değeri']}</td>"
        f"<td class=\"{'txt-reject' if r['α = 0,01']=='H₀ Reddedilir' else 'txt-keep'}\"><b>{r['α = 0,01']}</b></td>"
        f"<td class=\"{'txt-reject' if r['α = 0,05']=='H₀ Reddedilir' else 'txt-keep'}\"><b>{r['α = 0,05']}</b></td>"
        f"<td class=\"{'txt-reject' if r['α = 0,10']=='H₀ Reddedilir' else 'txt-keep'}\"><b>{r['α = 0,10']}</b></td></tr>"
        for _, r in comp_df.iterrows()
    )

    test_sections = "".join(render_test_section(r, paths) for r in results)

    return f"""<!DOCTYPE html>
<html lang="tr">
<head>
<meta charset="UTF-8">
<title>BLM2011 Proje Raporu — Pokémon Hipotez Testleri</title>
<style>
  @page {{
    size: A4 portrait;
    margin: 9mm 10mm 10mm 10mm;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    font-family: "Segoe UI", "DejaVu Sans", Arial, sans-serif;
    color: #1E293B;
    font-size: 8.5pt;
    line-height: 1.34;
    margin: 0;
  }}
  /* Kapak */
  .cover {{
    height: 274mm;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
    border: 2.5px solid #1D4E89;
    padding: 22mm 18mm;
    background: linear-gradient(160deg, #F8FAFC 0%, #EFF6FF 100%);
    page-break-after: always;
  }}
  .cover-top {{ border-bottom: 3px solid #1D4E89; padding-bottom: 10mm; }}
  .univ {{ font-size: 13pt; font-weight: 700; color: #1D4E89; letter-spacing: 0.6px; text-transform: uppercase; }}
  .course {{ font-size: 11pt; color: #475569; margin-top: 3mm; }}
  .cover-mid {{ text-align: center; padding: 14mm 0; }}
  .cover-mid h1 {{ font-size: 26pt; color: #0F172A; margin: 0 0 5mm 0; line-height: 1.22; }}
  .cover-mid h2 {{ font-size: 15pt; color: #1D4E89; font-weight: 600; margin: 0 0 7mm 0; }}
  .cover-badge {{
    display: inline-block; background: #1D4E89; color: #fff; padding: 3mm 7mm;
    border-radius: 999px; font-size: 10pt; font-weight: 600;
  }}
  .cover-box {{
    background: #FFFFFF; border: 1px solid #CBD5E1; border-left: 5px solid #E63946;
    padding: 6mm 8mm; border-radius: 4px; font-size: 10pt;
  }}
  .cover-members {{ width: 100%; border-collapse: collapse; margin-top: 4mm; }}
  .cover-members th, .cover-members td {{ border: 1px solid #CBD5E1; padding: 2.6mm 4mm; text-align: left; }}
  .cover-members th {{ background: #1D4E89; color: white; }}
  .cover-footer {{ text-align: center; color: #64748B; font-size: 9.5pt; border-top: 1px solid #CBD5E1; padding-top: 5mm; }}

  /* Bölümler */
  h2.sec-title {{
    color: #1D4E89; font-size: 14pt; border-bottom: 2.2px solid #1D4E89;
    padding-bottom: 1.8mm; margin: 5mm 0 3mm 0;
  }}
  h3 {{ color: #0F172A; font-size: 10.6pt; margin: 3.5mm 0 1.8mm 0; }}
  h4 {{ color: #1E3A5F; font-size: 9pt; margin: 1.8mm 0 0.8mm 0; }}
  p {{ margin: 1.4mm 0 2.2mm 0; text-align: justify; }}
  ul {{ margin: 1mm 0 2mm 4.5mm; padding: 0; }}
  li {{ margin-bottom: 0.9mm; }}
  .page-break-before {{ page-break-before: always; }}
  .page-break-after {{ page-break-after: always; }}

  /* Tablolar */
  table.data-table {{ width: 100%; border-collapse: collapse; font-size: 7.9pt; margin: 2mm 0 3mm 0; }}
  table.data-table th, table.data-table td {{ border: 1px solid #CBD5E1; padding: 1.15mm 1.7mm; vertical-align: top; }}
  table.data-table thead th {{ background: #1D4E89; color: #FFFFFF; font-weight: 600; text-align: center; }}
  table.data-table tbody tr:nth-child(even) {{ background: #F8FAFC; }}
  table.data-table.compact {{ font-size: 7.8pt; }}
  table.center-cells td {{ text-align: center; }}
  table.kv-table {{ width: 100%; border-collapse: collapse; font-size: 8.6pt; margin-bottom: 2.5mm; }}
  table.kv-table th {{ width: 24%; background: #EFF6FF; color: #1E3A8A; border: 1px solid #CBD5E1; padding: 1.2mm 2.2mm; text-align: left; vertical-align: top; }}
  table.kv-table td {{ border: 1px solid #CBD5E1; padding: 1.2mm 2.2mm; background: #FFFFFF; }}

  /* KPI & Kutular */
  .kpi-row {{ display: flex; gap: 3mm; margin: 2.5mm 0 3.5mm 0; }}
  .kpi {{ flex: 1; background: #EFF6FF; border: 1px solid #BFDBFE; border-top: 3.5px solid #1D4E89; border-radius: 4px; padding: 2.6mm; text-align: center; }}
  .kpi .val {{ font-size: 13.5pt; font-weight: 800; color: #1D4E89; }}
  .kpi .lbl {{ font-size: 7.6pt; color: #475569; }}

  .note-box {{ background: #FFFBEB; border: 1px solid #FCD34D; border-left: 4px solid #D97706; padding: 2.4mm 3.4mm; font-size: 8.3pt; border-radius: 3px; margin: 2.5mm 0; }}
  .verify-box {{ background: #ECFDF5; border: 1px solid #6EE7B7; border-left: 4px solid #059669; padding: 2mm 3mm; font-size: 8pt; border-radius: 3px; margin: 1.5mm 0 2.5mm 0; }}
  .formula {{ background: #F1F5F9; border: 1px solid #CBD5E1; text-align: center; padding: 2mm; font-family: "Cambria Math", "DejaVu Serif", Georgia, serif; font-size: 9.8pt; font-weight: 600; border-radius: 4px; margin: 1.2mm 0; }}
  .calc-line {{ font-size: 8.2pt; background: #FAFBFD; padding: 1.5mm 2.5mm; border-radius: 3px; border: 1px dashed #CBD5E1; }}
  .interp-box {{ background: #F8FAFC; border: 1px solid #CBD5E1; border-left: 4px solid #1D4E89; padding: 2.4mm 3.2mm; font-size: 8.3pt; border-radius: 3px; margin-top: 2mm; }}
  .sens-note {{ display: inline-block; margin-top: 1.2mm; color: #0F766E; font-size: 7.8pt; }}
  .muted {{ color: #475569; font-size: 7.6pt; }}
  .small {{ font-size: 8pt; color: #475569; }}

  /* Test kartı */
  .test-header {{ display: flex; justify-content: space-between; align-items: center; border-bottom: 2px solid #1D4E89; padding-bottom: 1.2mm; margin-bottom: 1.8mm; }}
  .test-id {{ background: #1D4E89; color: #fff; font-weight: 800; padding: 0.9mm 2.8mm; border-radius: 4px; margin-right: 2mm; font-size: 9.5pt; }}
  .test-title {{ font-size: 11.4pt; font-weight: 700; color: #0F172A; }}
  .badge {{ padding: 1mm 3mm; border-radius: 999px; font-size: 8pt; font-weight: 700; }}
  .badge-reject {{ background: #FEE2E2; color: #991B1B; border: 1px solid #FCA5A5; }}
  .badge-keep {{ background: #CCFBF1; color: #115E59; border: 1px solid #5EEAD4; }}
  .txt-reject {{ color: #991B1B; }}
  .txt-keep {{ color: #0F766E; }}

  /* Görseller */
  figure {{ margin: 1.5mm 0 2mm 0; text-align: center; }}
  figure img {{ max-width: 100%; max-height: 76mm; width: auto; height: auto; border: 1px solid #E2E8F0; border-radius: 3px; }}
  figcaption {{ font-size: 7.2pt; color: #475569; margin-top: 0.8mm; font-style: italic; }}
  .fig-row {{ display: flex; gap: 2.5mm; align-items: flex-start; margin: 1.5mm 0; }}
  .fig-row figure img {{ max-height: 55mm; }}
  .tri-row {{ display: flex; gap: 2mm; margin: 1.5mm 0; }}
  .tri-row figure {{ flex: 1; margin: 0; }}
  .tri-row figure img {{ max-height: 38mm; }}
</style>
</head>
<body>

<!-- KAPAK SAYFASI -->
<div class="cover">
  <div class="cover-top">
    <div class="univ">Yıldız Teknik Üniversitesi — Bilgisayar Mühendisliği Bölümü</div>
    <div class="course">BLM2011 İstatistik ve Olasılık Hesapları Dersi • Proje Ödevi</div>
  </div>

  <div class="cover-mid">
    <div class="cover-badge">Hipotez Testleri Uygulama Raporu</div>
    <h1 style="margin-top:6mm;">Veri Setleri Üzerinde<br>Hipotez Testlerinin Uygulanması</h1>
    <h2>Pokémon Veri Seti (n = 800) İstatistiksel Analizi</h2>
    <p style="text-align:center; color:#475569; font-size:10.5pt; margin-top:4mm;">
      Betimsel İstatistikler • Dağılım ve Kutu Grafikleri • Kovaryans Analizi<br>
      5 Temel Hipotez Testi (Elle Formül + Kütüphane Doğrulaması) • α = 0,01 / 0,05 / 0,10 Karşılaştırması
    </p>
  </div>

  <div class="cover-box">
    <b>Grup Üyeleri</b>
    <table class="cover-members">
      <thead><tr><th>Ad Soyad</th><th>Öğrenci Numarası</th><th>Grup Rolü</th></tr></thead>
      <tbody>
        <tr><td>{html.escape(STUDENT_1_NAME)}</td><td>{html.escape(STUDENT_1_ID)}</td><td>Üye 1</td></tr>
        <tr><td>{html.escape(STUDENT_2_NAME)}</td><td>{html.escape(STUDENT_2_ID)}</td><td>Üye 2</td></tr>
      </tbody>
    </table>
    <p style="margin-top:4mm; font-size:9pt;"><b>Veri Seti Kaynağı:</b> <a href="{DATASET_URL}">{DATASET_URL}</a></p>
  </div>

  <div class="cover-footer">
    Teslim Tarihi: 27 Aralık 2026 &nbsp;|&nbsp; Programlama & Arayüz: Python, SciPy, Statsmodels, Matplotlib, Streamlit
  </div>
</div>

<!-- BÖLÜM 1: VERİ SETİNİN TANITIMI -->
<h2 class="sec-title">1. Kullanılan Veri Setinin Tanıtımı ve Ön İşleme</h2>
<p>
  Bu çalışmada Kaggle platformunda açık erişimli olarak sunulan <b>Pokémon with stats</b> (<code>abcsds/pokemon</code>,
  Alberto Barradas) veri seti kullanılmıştır. Veri seti 1. nesilden 6. nesle kadar olan Pokémon karakterlerinin savaş
  istatistiklerini, tip bilgilerini ve efsanevi (Legendary) statülerini içermektedir.
  Erişim bağlantısı: <a href="{DATASET_URL}">{DATASET_URL}</a>
</p>

<div class="kpi-row">
  <div class="kpi"><div class="val">{prep['n_rows']}</div><div class="lbl">Toplam Gözlem (≥100 şartı sağlanır)</div></div>
  <div class="kpi"><div class="val">{prep['n_unique_pokedex']}</div><div class="lbl">Benzersiz Pokédex (#)</div></div>
  <div class="kpi"><div class="val">{prep['n_cols_raw']}</div><div class="lbl">Ham Özellik (Sütun)</div></div>
  <div class="kpi"><div class="val">{prep['n_alt_forms']}</div><div class="lbl">Mega / Alternatif Form ({prep['n_mega']} Mega)</div></div>
</div>

<h3>1.1 Değişkenler ve Değişken Türleri</h3>
<table class="data-table compact">
  <thead><tr><th style="width:18%">Sütun Adı</th><th style="width:20%">Değişken Türü</th><th>Açıklama / Değer Aralığı</th></tr></thead>
  <tbody>
    <tr><td><b>#</b></td><td>Ayrık Sayısal (Kimlik)</td><td>Pokédex kimlik numarası (1–721). Aynı # numarasına sahip Mega/alternatif formlar mevcuttur.</td></tr>
    <tr><td><b>Name</b></td><td>Kategorik (Nominal)</td><td>Pokémon veya form adı (800 benzersiz kayıt).</td></tr>
    <tr><td><b>Type 1</b></td><td>Kategorik (Nominal)</td><td>Birincil element tipi (18 sınıf: Water, Normal, Grass, Bug, Psychic, Fire, vb.).</td></tr>
    <tr><td><b>Type 2</b></td><td>Kategorik (Nominal)</td><td>İkincil element tipi (414 dolu, 386 boş → tek tipli Pokémon).</td></tr>
    <tr><td><b>Total</b></td><td>Nicel (Oran)</td><td>6 temel savaş özelliğinin toplamı (180–780).</td></tr>
    <tr><td><b>HP, Attack, Defense, Sp. Atk, Sp. Def, Speed</b></td><td>Nicel (Oran)</td><td>Can puanı, fiziksel/özel saldırı ve savunma, hız istatistikleri.</td></tr>
    <tr><td><b>Generation</b></td><td>Kategorik (Ordinal)</td><td>Tanıtıldığı nesil (1–6).</td></tr>
    <tr><td><b>Legendary</b></td><td>Kategorik (İkili)</td><td>Efsanevi olma durumu (True: 65 [%8,13], False: 735 [%91,88]).</td></tr>
    <tr><td><b>Has_Type2 / Gen_Group</b></td><td>Kategorik (Türetilmiş)</td><td>Hipotez testleri için türetilen çift tiplilik ve Gen 1–3 / Gen 4–6 grupları.</td></tr>
  </tbody>
</table>

<h3>1.2 Veri Ön İşleme ve Veri Kalitesi Kontrolleri</h3>
<ul>
  <li><b>Eksik değer yönetimi:</b> <code>Type 2</code> dışında hiçbir sütunda eksik değer yoktur (0). <code>Type 2</code> içindeki 386 boş değer kayıp veri olmayıp karakterin tek tipli olduğunu gösterdiğinden <code>"Yok (Tek Tipli)"</code> etiketi atanmış ve <code>Has_Type2</code> ikili değişkeni türetilmiştir.</li>
  <li><b>Alt/Mega formların tespiti:</b> İsim tekrarı bulunmamaktadır (0); ancak 79 satır aynı Pokédex numarasına ait Mega (48) veya alternatif formlardır (Deoxys, Rotom, Pumpkaboo vb.). Tüm testler 800 satırla gerçekleştirilmiş, ayrıca <b>721 benzersiz temel form</b> üzerinde duyarlılık kontrolü eklenmiştir.</li>
  <li><b>Tutarlılık (checksum) kontrolü:</b> 800 satırın 799’unda <code>Total = HP + Attack + Defense + Sp. Atk + Sp. Def + Speed</code> eşitliği doğrulanmıştır. Yalnızca Kaggle kaynaklı <code>GengarMega Gengar</code> (#94) kaydında <code>Total = 600</code> iken bileşen toplamı 580 çıkmaktadır (kaynak verideki <code>Sp. Def = 75</code> yazımı nedeniyle). Kaynağa sadık kalmak amacıyla veri manipüle edilmemiştir.</li>
</ul>

<div class="note-box">
  <b>Yöntemsel Not (Örneklem Yapısı):</b> Veri seti 1–6. nesillerdeki mevcut Pokémon havuzunu (800 form) kapsamaktadır.
  Hipotez testleri bu havuzu daha geniş Pokémon evreninden/tasarım sürecinden elde edilmiş bir örneklem olarak yorumlayarak
  uygulanmıştır; alternatif formların bağımsızlık varsayımı üzerindeki etkisi ise her test altında 721 benzersiz form duyarlılık kontrolüyle raporlanmıştır.
</div>

<!-- BÖLÜM 2: BETİMSEL İSTATİSTİKLER -->
<h2 class="sec-title page-break-before">2. Betimsel İstatistikler ve Veri Görselleştirme</h2>
<p>
  Tüm betimsel istatistikler (ortalama, medyan, örneklem varyansı <code>ddof = 1</code>, standart sapma, çeyrekler, IQR, aykırı değer
  sınırları, çarpıklık ve kovaryans matrisi) doğrudan matematiksel formüller kodlanarak hesaplanmış ve <code>pandas</code>
  kütüphanesiyle doğrulanmıştır (en büyük mutlak fark: <b>{ver_max_err:.2e}</b>).
</p>

<h3>2.1 Nicel Değişkenlerin Betimsel İstatistik Özeti</h3>
<table class="data-table center-cells">
  <thead>
    <tr>
      <th>Değişken</th><th>n</th><th>Ortalama</th><th>Medyan (Q2)</th><th>Varyans (s²)</th>
      <th>Std. (s)</th><th>Min</th><th>Q1</th><th>Q3</th><th>Max</th><th>IQR</th><th>Aykırı</th><th>Çarpıklık</th>
    </tr>
  </thead>
  <tbody>{desc_rows}</tbody>
</table>

<figure>
  <img src="{paths['hist_grid']}" alt="Histogram ızgarası">
  <figcaption>Şekil 1: Tüm nicel değişkenlerin histogram, yoğunluk eğrisi, ortalama (x̄), medyan (M) ve çarpıklık (g₁) özeti.</figcaption>
</figure>

<figure>
  <img src="{paths['boxplots']}" alt="Kutu grafikleri">
  <figcaption>Şekil 2: Total ve 6 temel savaş özelliğinin kutu grafikleri (1,5 × IQR yöntemiyle aykırı değerler kırmızı noktalarla gösterilmiştir).</figcaption>
</figure>

<p>
  <b>Dağılım ve Aykırı Değer Yorumu:</b> <code>Total</code> değişkeni oldukça simetriktir (g₁ = 0,15) ve hiç aykırı değer içermez.
  <code>Speed</code> hafif sağa çarpıktır (g₁ = 0,36; 2 aykırı değer). Buna karşılık <code>HP</code> (g₁ = 1,57; 19 aykırı değer) ve
  <code>Defense</code> (g₁ = 1,16; 13 aykırı değer) belirgin biçimde <b>sağa çarpıktır</b>; bu durum Blissey (HP = 255),
  Chansey (HP = 250), SteelixMega (Defense = 230) ve Shuckle (Defense = 230) gibi uzmanlaşmış uç karakterlerden kaynaklanır.
  <code>Attack</code>, <code>Sp. Atk</code> ve <code>Sp. Def</code> orta düzeyde sağa çarpık yapıdadır (7–10 aykırı değer).
</p>

<h3>2.2 En Uç HP Aykırı Değerlerinden Örnekler (Üst Sınır = 125,0)</h3>
<table class="data-table compact center-cells" style="width:82%; margin:1mm auto 2.5mm auto;">
  <thead><tr><th>#</th><th>İsim</th><th>Type 1</th><th>Nesil</th><th>Sınıf</th><th>HP</th></tr></thead>
  <tbody>{hp_out_rows}</tbody>
</table>

<h2 class="sec-title page-break-before">2.3 Değişkenler Arası Kovaryans ve Korelasyon</h2>
<table class="data-table compact center-cells">
  <thead>{cov_header}</thead>
  <tbody>{cov_rows}</tbody>
</table>

<figure>
  <img src="{paths['cov_corr']}" alt="Kovaryans ve korelasyon">
  <figcaption>Şekil 3: Örneklem kovaryans matrisi (sol) ve Pearson korelasyon matrisi (sağ).</figcaption>
</figure>
<p>
  <b>Kovaryans ve Korelasyon Yorumu:</b> Tüm değişken çiftleri arasında <b>pozitif kovaryans</b> gözlenmektedir; yani bir istatistik
  yüksek olduğunda diğer istatistikler de ortalama olarak yükselme eğilimindedir. <code>Total</code> ile en güçlü doğrusal ilişki
  <code>Sp. Atk</code> (Cov = 2933,3; r = 0,75) ve <code>Attack</code> (Cov = 2866,6; r = 0,74) arasındadır.
  En zayıf ilişki ise <code>Defense</code> ile <code>Speed</code> arasındadır (Cov = 13,8; r = 0,02) — oyun dengesinde yüksek savunmalı
  tank Pokémon’ların genelde yavaş tasarlandığını doğrulamaktadır. Ayrıca <code>Defense</code> ve <code>Sp. Def</code> arasındaki
  pozitif korelasyon (r = 0,51) <b>T4 bağımlı t-testinin</b> seçim gerekçesini sayısal olarak destekler.
</p>

<h3>2.4 Kategorik Değişkenlerin Görselleştirilmesi</h3>
<figure>
  <img src="{paths['categorical']}" alt="Kategorik grafikler">
  <figcaption>Şekil 4: Type 1 dağılımı, nesillere göre tek/çift tipli Pokémon sayıları, Efsanevi oranı ve Gen 1–3 vs Gen 4–6 çift tip yüzdeleri.</figcaption>
</figure>
<p>
  En kalabalık birincil tip <b>Water (112)</b>, ardından <b>Normal (98)</b>, <b>Grass (70)</b> ve <b>Bug (69)</b> gelmektedir;
  en az temsil edilen birincil tip ise <b>Flying (4)</b>’tür. 800 Pokémon’un <b>65’i (%8,13)</b> efsanevidir.
  Erken nesillerde (Gen 1–3) çift tipli oranı <b>%49,8</b> iken geç nesillerde (Gen 4–6) <b>%54,1</b>’e yükselmiştir;
  bu farkın rastlantısal olup olmadığı T5 testiyle sınanmıştır.
</p>

<!-- BÖLÜM 3: ARAŞTIRMA SORULARI VE YÖNTEMLER -->
<h2 class="sec-title page-break-before">3. Araştırma Soruları ve Kullanılan İstatistiksel Yöntemler</h2>
<p>
  Proje kapsamında ödev yönergesinde istenen <b>5 hipotez testinin her biri</b> için bir araştırma sorusu belirlenmiş;
  hem <b>çift yönlü</b> (T1, T4, T5) hem de <b>tek yönlü sol kuyruk</b> (T2) ve <b>tek yönlü sağ kuyruk</b> (T3) testlere yer verilmiştir.
</p>

<table class="data-table compact">
  <thead><tr><th style="width:6%">ID</th><th style="width:22%">Hipotez Testi</th><th style="width:16%">Yön</th><th>Araştırma Sorusu</th><th style="width:18%">Hipotezler</th></tr></thead>
  <tbody>
    <tr><td><b>T1</b></td><td>Tek Örneklem Ortalama t-testi</td><td>Çift Yönlü</td><td>Pokémon’ların ortalama HP değeri 70’ten farklı mıdır?</td><td>H₀: μ = 70<br>H₁: μ ≠ 70</td></tr>
    <tr><td><b>T2</b></td><td>Tek Örneklem Oran z-testi</td><td>Tek Yönlü (Sol)</td><td>Efsanevi Pokémon oranı %10’dan düşük müdür?</td><td>H₀: p ≥ 0,10<br>H₁: p &lt; 0,10</td></tr>
    <tr><td><b>T3</b></td><td>Bağımsız İki Örneklem t-testi (Welch)</td><td>Tek Yönlü (Sağ)</td><td>Efsanevi Pokémon’ların ortalama Total gücü normal olanlardan yüksek midir?</td><td>H₀: μ₁ ≤ μ₂<br>H₁: μ₁ &gt; μ₂</td></tr>
    <tr><td><b>T4</b></td><td>Bağımlı İki Örneklem t-testi</td><td>Çift Yönlü</td><td>Aynı Pokémon’un Defense ve Sp. Def ortalamaları farklı mıdır?</td><td>H₀: μ<sub>d</sub> = 0<br>H₁: μ<sub>d</sub> ≠ 0</td></tr>
    <tr><td><b>T5</b></td><td>İki Örneklem Oran z-testi</td><td>Çift Yönlü</td><td>Gen 1–3 ve Gen 4–6 arasında çift tipli Pokémon oranı farklı mıdır?</td><td>H₀: p₁ = p₂<br>H₁: p₁ ≠ p₂</td></tr>
  </tbody>
</table>

<h3>3.1 Hesaplama ve Kütüphane Doğrulama İlkeleri</h3>
<ul>
  <li><b>Elle Formül Kodlama:</b> Tüm örneklem ortalamaları, varyanslar (<code>n − 1</code> Bessel düzeltmesi), standart hatalar, serbestlik dereceleri (Welch–Satterthwaite dahil), test istatistikleri, kritik değerler ve p-değerleri <code>stats_core.py</code> içinde açık matematiksel formüllerle kodlanmıştır.</li>
  <li><b>Kütüphane Eşleştirme &amp; Parametre Kontrolü:</b> PDF Bölüm 12’deki uyarıya uygun olarak hazır fonksiyonların varsayılan parametreleri kontrol edilmiştir. Özellikle <code>statsmodels.proportions_ztest</code> tek örneklemde varsayılan olarak <code>prop_var=False</code> (p̂(1−p̂)) kullandığından ders formülüyle birebir örtüşmesi için <b><code>prop_var=0.10</code></b> (p₀(1−p₀)) parametresi verilmiştir. Bağımsız t-testinde ise Levene varyans testi p &lt; 0,001 verdiği için <code>equal_var=False</code> (Welch) tercih edilmiştir.</li>
  <li><b>Normallik ve CLT:</b> Örneklem büyüklükleri tüm testlerde 30’un çok üzerinde olduğundan (<code>n₁ = 65</code>, <code>n₂ = 735</code>, <code>n = 800</code>), ham dağılımlar çarpık olsa dahi <b>Merkezi Limit Teoremi (CLT)</b> gereği örneklem ortalamaları yaklaşık normal kabul edilmiştir.</li>
</ul>

<!-- BÖLÜM 4: 5 HİPOTEZ TESTİ (HER BİRİ AYRI SAYFADA) -->
{test_sections}

<!-- BÖLÜM 5: KARŞILAŞTIRMALI ANALİZ -->
<h2 class="sec-title page-break-before">5. Karşılaştırmalı Analiz (α = 0,01; 0,05; 0,10) ve Genel Değerlendirme</h2>
<p>
  Tablo aşağıda beş hipotez testinin tamamı için elle hesaplanan değerler, kütüphane doğrulama farkları ve üç farklı anlamlılık
  düzeyindeki kararları özetlemektedir:
</p>

<table class="data-table center-cells">
  <thead>
    <tr>
      <th>ID</th><th>Test</th><th>Yön</th><th>Elle İst.</th><th>Küt. İst.</th><th>|Δ İst.|</th><th>p-değeri</th>
      <th>α = 0,01</th><th>α = 0,05</th><th>α = 0,10</th>
    </tr>
  </thead>
  <tbody>{comp_rows}</tbody>
</table>

<h3>5.1 Anlamlılık Düzeyindeki Değişimin Karara Etkisi</h3>
<ul>
  <li><b>Genel İlke:</b> α büyüdükçe (0,01 → 0,05 → 0,10) ret bölgesi genişler, kritik değer sıfıra yaklaşır ve H₀’ı reddetmek kolaylaşır. Bu esneklik <b>Tip I hata</b> (doğru H₀’ı reddetme) olasılığını yükseltirken Tip II hata olasılığını düşürür.</li>
  <li><b>T2 — Tek Örneklem Oran z-testi (p = 0,0385):</b> Sınırda bir p-değeri ürettiği için α seçimi kararı doğrudan çevirir. Katı α = 0,01 düzeyinde H₀ reddedilemezken; α = 0,05 ve α = 0,10 düzeylerinde H₀ reddedilir.</li>
  <li><b>T4 — Bağımlı İki Örneklem t-testi (p = 0,0584):</b> Geleneksel α = 0,05 ve katı α = 0,01 düzeylerinde fiziksel–özel savunma farkı anlamlı bulunmaz; yalnızca esnek α = 0,10 düzeyinde H₀ reddedilir. Bu durum istatistiksel anlamlılık ile pratik etki büyüklüğünün (Cohen’s d = 0,067) aynı şey olmadığını açıkça gösterir.</li>
  <li><b>Karar Değişmeyen Testler (T1, T3, T5):</b> T3’te kanıt son derece güçlü (p = 4,68×10⁻⁴⁷), T1 (p = 0,4119) ve T5’te (p = 0,2243) ise zayıf olduğundan α’yı 0,01–0,10 arasında değiştirmek sonucu etkilememiştir.</li>
</ul>

<h3>5.2 Sınırda Testler (T2 ve T4) İçin α = 0,01 / 0,05 / 0,10 Teorik Dağılım Karşılaştırması</h3>
<div class="tri-row">
  <figure><img src="{paths['T2_a01']}" alt="T2 a=0.01"><figcaption>T2 — α = 0,01 (Reddedilemez)</figcaption></figure>
  <figure><img src="{paths['T2_a05']}" alt="T2 a=0.05"><figcaption>T2 — α = 0,05 (Reddedilir)</figcaption></figure>
  <figure><img src="{paths['T2_a10']}" alt="T2 a=0.10"><figcaption>T2 — α = 0,10 (Reddedilir)</figcaption></figure>
</div>
<div class="tri-row">
  <figure><img src="{paths['T4_a01']}" alt="T4 a=0.01"><figcaption>T4 — α = 0,01 (Reddedilemez)</figcaption></figure>
  <figure><img src="{paths['T4_a05']}" alt="T4 a=0.05"><figcaption>T4 — α = 0,05 (Reddedilemez)</figcaption></figure>
  <figure><img src="{paths['T4_a10']}" alt="T4 a=0.10"><figcaption>T4 — α = 0,10 (Reddedilir)</figcaption></figure>
</div>

<h3>5.3 Bulguların Genel Özeti ve Kısıtlar</h3>
<p>
  Araştırma bulguları Pokémon tasarımında <b>efsanevi karakterlerin açık bir toplam güç üstünlüğüne</b> sahip olduğunu (T3, +220,2 puan),
  efsanevi oranının %95 güvende %10’un altında tutulduğunu (T2, %8,13), ortalama HP’nin 70 ile uyumlu olduğunu (T1),
  fiziksel ve özel savunma dengesinin oldukça yakın olup sadece α = 0,10’da marjinal farklılık gösterdiğini (T4) ve
  nesiller ilerledikçe çift tipli oranının istatistiksel olarak anlamlı biçimde değişmediğini (T5) ortaya koymuştur.
  Tüm elle hesaplamalar <code>scipy.stats</code> ve <code>statsmodels</code> ile makine hassasiyetinde doğrulanmıştır.
</p>

<!-- BÖLÜM 6 & 7: KAYNAKÇA VE KATKILAR -->
<h2 class="sec-title">6. Kaynakça</h2>
<ol style="font-size:8.6pt; margin:1.5mm 0 4mm 5mm;">
  <li>Barradas, A. (2016). <i>Pokémon with stats</i> [Veri seti]. Kaggle. Erişim: <a href="{DATASET_URL}">{DATASET_URL}</a></li>
  <li>BLM2011 İstatistik ve Olasılık Hesapları Ders Notları (Yıldız Teknik Üniversitesi, 2026).</li>
  <li>Montgomery, D. C., &amp; Runger, G. C. (2018). <i>Applied Statistics and Probability for Engineers</i> (7th ed.). Wiley.</li>
  <li>Virtanen, P. et al. (2020). SciPy 1.0: Fundamental Algorithms for Scientific Computing in Python. <i>Nature Methods</i>, 17, 261–272.</li>
  <li>Seabold, S., &amp; Perktold, J. (2010). Statsmodels: Econometric and Statistical Modeling with Python. <i>Proceedings of the 9th Python in Science Conference</i>.</li>
  <li>Streamlit Documentation — <a href="https://docs.streamlit.io">https://docs.streamlit.io</a></li>
</ol>

<h2 class="sec-title">7. Grup Üyelerinin Projeye Katkıları</h2>
<table class="data-table compact">
  <thead><tr><th style="width:26%">Grup Üyesi</th><th style="width:16%">Katkı (%)</th><th>Sorumluluklar</th></tr></thead>
  <tbody>
    <tr>
      <td><b>{html.escape(STUDENT_1_NAME)}</b><br><span class="muted">{html.escape(STUDENT_1_ID)}</span></td>
      <td style="text-align:center;">%50</td>
      <td>Veri seti seçimi ve ön işleme, betimsel istatistikler, T1–T3 hipotez testlerinin elle formül kodlaması, rapor ve video sunumu.</td>
    </tr>
    <tr>
      <td><b>{html.escape(STUDENT_2_NAME)}</b><br><span class="muted">{html.escape(STUDENT_2_ID)}</span></td>
      <td style="text-align:center;">%50</td>
      <td>Veri görselleştirmeleri, T4–T5 testleri ve kütüphane doğrulamaları, PokéStat Lab arayüzü, rapor düzenleme ve video sunumu.</td>
    </tr>
  </tbody>
</table>

<p class="small" style="margin-top:4mm; text-align:center;">
  <b>Ek Teslim Bilgisi:</b> Kaynak kodlar (<code>app.py</code>, <code>stats_core.py</code>, <code>charts.py</code>, <code>build_report.py</code>,
  <code>data/Pokemon.csv</code>, <code>requirements.txt</code>, <code>README.md</code>) proje arşivi içinde sunulmuştur.
</p>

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

    print("1) Grafikler üretiliyor...")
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
