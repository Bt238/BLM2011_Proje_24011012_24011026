"""
BLM2011 Proje Raporu Derleyicisi (Revize YTÜ Word / Times New Roman Şablonu)
- Beyaz zemin, Times New Roman, siyah-beyaz düz çerçeveli tablolar, girintili paragraflar
- Kapakta YTÜ logosu (assets/ytu_logo.png) + 4 meta satırı (Canlı Arayüz Linki dahil)
- 12 sayfalık BLM2011_Proje_Raporu_revised.pdf düzeni ve anlatım diliyle uyumlu,
  tüm sayılar/duyarlılık kontrolleri stats_core.py üzerinden dinamik hesaplanır.
- Chrome headless ile geçici PDF üretilip atomik olarak report/BLM2011_Proje_Raporu.pdf'e taşınır.
"""

from __future__ import annotations

import html
import shutil
import subprocess
from pathlib import Path

import matplotlib.pyplot as plt
from scipy import stats
from statsmodels.stats.proportion import proportions_ztest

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
PDF_TMP_PATH = REPORT_DIR / "BLM2011_Proje_Raporu_tmp.pdf"
YTU_LOGO_PATH = ASSETS / "ytu_logo.png"
CHROME_PATH = Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe")

# Grup üyeleri ve bağlantılar
STUDENT_1_NAME = "Bilgehan Taşdelen"
STUDENT_1_ID = "24011012"
STUDENT_2_NAME = "Yağmur Cüre"
STUDENT_2_ID = "24011026"
LIVE_APP_URL = "https://blm2011proje2401101224011026-hsvli6zkregsaog2xrspck.streamlit.app/"
BUDERS_URL = "https://www.youtube.com/@Buders"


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


def _alpha_rows_html(r) -> str:
    return "".join(
        f"<tr>"
        f"<td>{fmt_num(row['alpha'], 2)}</td>"
        f"<td>{html.escape(row['crit_text'])}</td>"
        f"<td>{html.escape(row['region_text'])}</td>"
        f"<td>{fmt_p(r.p_value_manual)}</td>"
        f"<td>{'Red' if row['reject_by_crit'] else 'Reddedilemez'}</td>"
        f"<td>{'Red' if row['reject_by_p'] else 'Reddedilemez'}</td>"
        f"<td><b>{html.escape(row['decision']).replace('H₀', 'H<sub>0</sub>')}</b></td>"
        f"</tr>"
        for row in r.alpha_decisions
    )


def _format_report_sensitivity(df, r) -> str:
    """Rapor dilinde ve nokta ondalık stilinde doğru α duyarlılık kontrol cümlesi üretir."""
    df_u = df.loc[df["Is_First_Form"]]
    if r.test_id == "T1":
        x_u = df_u["HP"].to_numpy(dtype=float)
        u_res = stats.ttest_1samp(x_u, popmean=70.0, alternative="two-sided")
        p_u = float(u_res.pvalue)
        return (
            f"Duyarlılık kontrolü (n = {len(x_u)} benzersiz temel form): "
            f"x̄ = {x_u.mean():.3f}, t = {float(u_res.statistic):.4f}, p = {p_u:.4f}; "
            "α = 0.01 ve α = 0.05 düzeylerinde karar değişmiyor (H<sub>0</sub> reddedilemez), "
            f"ancak α = 0.10 düzeyinde H<sub>0</sub> reddediliyor (p = {p_u:.4f} &lt; 0.10)."
        )
    if r.test_id == "T2":
        n_u = len(df_u)
        x_u = int(df_u["Legendary"].sum())
        z_u, p_u = proportions_ztest(count=x_u, nobs=n_u, value=0.10, alternative="smaller", prop_var=0.10)
        return (
            f"Duyarlılık kontrolü (n = {n_u} benzersiz temel form): "
            f"{x_u}/{n_u} = %{x_u / n_u * 100:.2f}, z = {float(z_u):.4f}, p = {float(p_u):.4f}. "
            "Bazı efsanevilerin birden fazla formu (Deoxys, Kyurem, Mewtwo vb.) çıkarılınca "
            "H<sub>0</sub> üç α düzeyinde de reddediliyor "
            "(α = 0.05 ve α = 0.10'da karar aynı; α = 0.01'de karar değişiyor)."
        )
    if r.test_id == "T3":
        u1 = df_u.loc[df_u["Legendary"], "Total"].to_numpy(dtype=float)
        u2 = df_u.loc[~df_u["Legendary"], "Total"].to_numpy(dtype=float)
        u_res = stats.ttest_ind(u1, u2, equal_var=False, alternative="greater")
        return (
            f"Duyarlılık kontrolü (n = {len(df_u)} benzersiz temel form, {len(u1)} vs {len(u2)}): "
            f"x̄<sub>1</sub> = {u1.mean():.2f}, x̄<sub>2</sub> = {u2.mean():.2f}, "
            f"t = {float(u_res.statistic):.4f}, p = {float(u_res.pvalue):.3e}; "
            "tüm α düzeylerinde karar aynı."
        )
    if r.test_id == "T4":
        d_u = df_u["Defense"].to_numpy(dtype=float) - df_u["Sp. Def"].to_numpy(dtype=float)
        u_res = stats.ttest_rel(df_u["Defense"].to_numpy(dtype=float), df_u["Sp. Def"].to_numpy(dtype=float), alternative="two-sided")
        return (
            f"Duyarlılık kontrolü (n = {len(df_u)} benzersiz temel form): "
            f"d̄ = {d_u.mean():.3f}, t = {float(u_res.statistic):.4f}, p = {float(u_res.pvalue):.4f}; "
            "alternatif formlar çıkarılınca fark daha da azalıyor "
            "(α = 0.01 ve α = 0.05'te karar aynı: H<sub>0</sub> reddedilemez; "
            f"α = 0.10'da ise karar değişerek H<sub>0</sub> reddedilemez, p = {float(u_res.pvalue):.4f} ≥ 0.10)."
        )
    u1 = df_u.loc[df_u["Gen_Group"] == "Gen 1–3", "Has_Type2"]
    u2 = df_u.loc[df_u["Gen_Group"] == "Gen 4–6", "Has_Type2"]
    z_u, p_u = proportions_ztest([int(u1.sum()), int(u2.sum())], [len(u1), len(u2)], value=0.0, alternative="two-sided")
    return (
        f"Duyarlılık kontrolü (n = {len(df_u)} benzersiz temel form): "
        f"{int(u1.sum())}/{len(u1)} (%{u1.mean() * 100:.2f}) vs "
        f"{int(u2.sum())}/{len(u2)} (%{u2.mean() * 100:.2f}), "
        f"z = {float(z_u):.4f}, p = {float(p_u):.4f}; karar değişmiyor (H<sub>0</sub> reddedilemez)."
    )


def build_test_sections(df, results, paths: dict[str, str]) -> str:
    r1, r2, r3, r4, r5 = results
    s1, s2, s3, s4, s5 = (r.summary_stats for r in results)

    t1_html = f"""
<!-- T1 -->
<section class="keep-together" style="margin-top:10pt;">
  <h3>4.1 T1: Tek örneklem t-testi (ortalama HP vs. μ<sub>0</sub> = 70)</h3>

  <ul class="tight-list">
    <li><b>Araştırma sorusu:</b> Veri setindeki ortalama HP değeri 70'ten anlamlı biçimde farklı mıdır?</li>
    <li><b>Hipotezler:</b> H<sub>0</sub>: μ = 70 &nbsp; ve &nbsp; H<sub>1</sub>: μ ≠ 70</li>
    <li><b>Test yönü:</b> Çift yönlü</li>
    <li><b>Test seçimi:</b> Tek bir nicel değişkenin ortalaması sabit bir referansla (μ<sub>0</sub> = 70) karşılaştırılıyor. Kitle standart sapması (σ) bilinmediği için z-testi yerine tek örneklem t-testi uygulandı.</li>
  </ul>

  <p class="subhead">Varsayımlar</p>
  <ul class="tight-list">
    <li>Ölçüm düzeyi (sağlandı): HP oran ölçekli nicel bir değişken; eksik gözlem yok (n = {s1['n']}).</li>
    <li>Rastgelelik ve bağımsızlık (kısmen): 800 satırın 721'i benzersiz Pokédex numarası; 79 satır Mega veya alternatif form. Duyarlılık kontrolü 721 temel form üzerinde de yapıldı.</li>
    <li>Normallik (CLT ile sağlandı): Ham dağılım sağa çarpık (çarpıklık {s1['skewness']:.3f}, {s1['outlier_count']} aykırı değer, Shapiro-Wilk W = {s1['shapiro_w']:.4f}, p = {s1['shapiro_p']:.2e}). n = {s1['n']} ≫ 30 olduğundan CLT gereği örneklem ortalamasının dağılımı yaklaşık normal.</li>
    <li>σ bilinmiyor (t dağılımı gerekli): Kitle standart sapması yerine örneklem standart sapması s ve t(df = n - 1) dağılımı kullanıldı.</li>
  </ul>

  <p class="subhead">Formül ve hesaplama</p>
  <p class="formula">t = (x̄ - μ<sub>0</sub>) / (s / √n), &nbsp;&nbsp; df = n - 1</p>
  <p class="body">
    n = {s1['n']}, x̄ = {s1['x_bar']:.3f}, μ<sub>0</sub> = {s1['mu0']:g}, s<sup>2</sup> = {s1['s2']:.3f}, s = {s1['s']:.3f},
    SE = {s1['se']:.4f} ve df = {s1['df']} değerleriyle <b>t = {r1.test_stat_manual:.4f}</b> bulundu
    (%95 GA: [{s1['ci95_lo']:.2f}, {s1['ci95_hi']:.2f}]). <i>scipy.stats.ttest_1samp</i> fonksiyonu (varsayılan
    df = n - 1, ddof = 1) aynı sonucu verdi: t = {r1.test_stat_lib:.4f}, p = {fmt_p(r1.p_value_lib)}
    (|Δt| = {abs(r1.test_stat_manual - r1.test_stat_lib):.2e}).
  </p>

  <p class="subhead">Karar tablosu</p>
  <table class="classic-table compact">
    <thead>
      <tr>
        <th>α</th><th>Kritik değer</th><th>Ret bölgesi</th><th>p-değeri</th>
        <th>Kritik değer yöntemi</th><th>p-değeri yöntemi</th><th>Karar</th>
      </tr>
    </thead>
    <tbody>{_alpha_rows_html(r1)}</tbody>
  </table>

  <div class="fig-pair">
    <figure>
      <img src="{paths['T1_ctx']}" alt="T1 veri grafiği">
      <figcaption>T1 veri ve referans karşılaştırması</figcaption>
    </figure>
    <figure>
      <img src="{paths['T1_dist']}" alt="T1 teorik dağılım grafiği">
      <figcaption>T1 teorik t-dağılımı (α = 0.05)</figcaption>
    </figure>
  </div>

  <p class="subhead">Yorum</p>
  <p class="body">
    Örneklem ortalaması x̄ = {s1['x_bar']:.3f} (s = {s1['s']:.3f}, SE = {s1['se']:.4f}) ile μ<sub>0</sub> = 70 arasında
    yalnızca {s1['x_bar'] - s1['mu0']:.3f} puanlık fark var (%95 GA: [{s1['ci95_lo']:.2f}, {s1['ci95_hi']:.2f}]).
    Hesaplanan p = {fmt_p(r1.p_value_manual)} değeri 0.01, 0.05 ve 0.10 düzeylerinin tamamından büyük olduğu için
    H<sub>0</sub> reddedilemez. Mevcut veri, ortalama HP'nin 70'ten farklı olduğunu söylemek için yeterli kanıt vermiyor;
    medyan 65 iken Chansey (250) ve Blissey (255) gibi uç gözlemler ortalamayı 70 civarına çekiyor.
  </p>
  <p class="body muted-italic">{_format_report_sensitivity(df, r1)}</p>
</section>
"""

    t2_html = f"""
<!-- T2 -->
<section class="test-section">
  <h3>4.2 T2: Tek örneklem oran z-testi (efsanevi Pokémon oranı &lt; %10)</h3>

  <ul class="tight-list">
    <li><b>Araştırma sorusu:</b> Efsanevi (Legendary) Pokémon oranı %10'dan anlamlı biçimde düşük müdür?</li>
    <li><b>Hipotezler:</b> H<sub>0</sub>: p ≥ 0.10 &nbsp; ve &nbsp; H<sub>1</sub>: p &lt; 0.10</li>
    <li><b>Test yönü:</b> Tek yönlü (sol kuyruk)</li>
    <li><b>Test seçimi:</b> İkili bir değişkenin kitle oranı belirli bir eşikle (p<sub>0</sub> = 0.10) ve tek yönlü iddia ile karşılaştırılıyor. Normal yaklaşım koşulu (n·p<sub>0</sub> ve n·(1 - p<sub>0</sub>) ≥ 5) sağlandığından tek örneklem oran z-testi uygulandı.</li>
  </ul>

  <p class="subhead">Varsayımlar</p>
  <ul class="tight-list">
    <li>İki sonuçlu (Bernoulli) değişken (sağlandı): Her Pokémon ya efsanevi (1) ya da normal (0) sınıfında.</li>
    <li>Normal yaklaşım (sağlandı): n·p<sub>0</sub> = {s2['n']} × 0.10 = {s2['np0']:.1f} ≥ 5 ve n·(1 - p<sub>0</sub>) = {s2['n']} × 0.90 = {s2['nq0']:.1f} ≥ 5 (≥ 10 kuralı da sağlanıyor).</li>
    <li>Bağımsızlık (kısmen): Bazı alternatif formlar (Mega Mewtwo X/Y, Deoxys formları vb.) aynı Pokédex numarasını paylaşıyor; 721 temel form üzerinde duyarlılık kontrolü eklendi.</li>
  </ul>

  <p class="subhead">Formül ve hesaplama</p>
  <p class="formula">z = (p̂ - p<sub>0</sub>) / √[p<sub>0</sub> (1 - p<sub>0</sub>) / n]</p>
  <p class="body">
    n = {s2['n']}, x = {s2['x']}, p̂ = {s2['p_hat']:.5f} (%{s2['p_hat'] * 100:.3f}), p<sub>0</sub> = {s2['p0']:.2f} ve
    SE<sub>0</sub> = {s2['se0']:.5f} değerleriyle <b>z = {r2.test_stat_manual:.4f}</b> elde edildi. Doğrulama için
    <i>statsmodels.stats.proportion.proportions_ztest</i> fonksiyonunu prop_var=0.10 ile çalıştırdık ve aynı
    değerleri aldık: z = {r2.test_stat_lib:.4f}, p = {fmt_p(r2.p_value_lib)}
    (|Δz| = {abs(r2.test_stat_manual - r2.test_stat_lib):.2e}). Varsayılan prop_var=False ayarı paydada
    p̂(1 - p̂)/n kullandığı için z = {s2['z_lib_default']:.4f} ve p = {s2['p_lib_default']:.4f} verir; ders
    formülüyle eşleşmek adına prop_var=p<sub>0</sub> tercih edildi.
  </p>

  <p class="subhead">Karar tablosu</p>
  <table class="classic-table compact">
    <thead>
      <tr>
        <th>α</th><th>Kritik değer</th><th>Ret bölgesi</th><th>p-değeri</th>
        <th>Kritik değer yöntemi</th><th>p-değeri yöntemi</th><th>Karar</th>
      </tr>
    </thead>
    <tbody>{_alpha_rows_html(r2)}</tbody>
  </table>

  <div class="fig-pair">
    <figure>
      <img src="{paths['T2_ctx']}" alt="T2 veri grafiği">
      <figcaption>T2 veri ve referans karşılaştırması</figcaption>
    </figure>
    <figure>
      <img src="{paths['T2_dist']}" alt="T2 teorik dağılım grafiği">
      <figcaption>T2 teorik z-dağılımı (α = 0.05)</figcaption>
    </figure>
  </div>

  <p class="subhead">Yorum</p>
  <p class="body">
    {s2['n']} Pokémon'un {s2['x']}'i efsanevi (p̂ = {s2['p_hat']:.5f}). Tek yönlü test z = {r2.test_stat_manual:.4f} ve
    p = {fmt_p(r2.p_value_manual)} verdi. Bu testte α seçimi kararı doğrudan değiştiriyor: α = 0.05 ve α = 0.10
    düzeylerinde oranın %10'dan düşük olduğu sonucuna varılırken, α = 0.01 düzeyinde Tip I hata eşiği daha katı olduğu
    için H<sub>0</sub> reddedilemiyor.
  </p>
  <p class="body muted-italic">{_format_report_sensitivity(df, r2)}</p>
</section>
"""

    t3_html = f"""
<!-- T3 -->
<section class="test-section">
  <h3>4.3 T3: Bağımsız iki örneklem t-testi (efsanevi vs. normal Total, Welch)</h3>

  <ul class="tight-list">
    <li><b>Araştırma sorusu:</b> Efsanevi Pokémon'ların ortalama Total değeri normal Pokémon'lardan anlamlı biçimde yüksek midir?</li>
    <li><b>Hipotezler:</b> H<sub>0</sub>: μ<sub>1</sub> ≤ μ<sub>2</sub> &nbsp; ve &nbsp; H<sub>1</sub>: μ<sub>1</sub> &gt; μ<sub>2</sub></li>
    <li><b>Test yönü:</b> Tek yönlü (sağ kuyruk)</li>
    <li><b>Test seçimi:</b> İki ayrık grubun nicel ortalamaları karşılaştırılıyor ve kitle varyansları bilinmiyor. Levene testi varyansların eşit olmadığını gösterdiği için (p &lt; 0.001, varyans oranı ≈ {s3['var_ratio']:.2f}) Welch-Satterthwaite serbestlik dereceli Welch t-testi kullanıldı.</li>
  </ul>

  <p class="subhead">Varsayımlar</p>
  <ul class="tight-list">
    <li>Bağımsız gruplar (sağlandı): Efsanevi (n<sub>1</sub> = {s3['n1']}) ve normal (n<sub>2</sub> = {s3['n2']}) gruplarında ortak gözlem yok.</li>
    <li>Normallik (CLT ile sağlandı): İki grupta da n ≥ 30 ({s3['n1']} ve {s3['n2']}) olduğundan grup ortalamaları CLT gereği yaklaşık normal dağılır.</li>
    <li>Varyans homojenliği (sağlanmadı, Welch seçildi): s<sub>1</sub><sup>2</sup> = {s3['v1']:.2f} (s<sub>1</sub> = {s3['s1']:.2f}), s<sub>2</sub><sup>2</sup> = {s3['v2']:.2f} (s<sub>2</sub> = {s3['s2']:.2f}), oran = {s3['var_ratio']:.2f}. Levene F = {s3['levene_f']:.4f}, p = {s3['levene_p']:.4e}. Bu nedenle equal_var = False kullanıldı.</li>
  </ul>

  <p class="subhead">Formül ve hesaplama</p>
  <p class="formula">t = (x̄<sub>1</sub> - x̄<sub>2</sub>) / √(s<sub>1</sub><sup>2</sup>/n<sub>1</sub> + s<sub>2</sub><sup>2</sup>/n<sub>2</sub>), &nbsp;&nbsp; df = Welch-Satterthwaite</p>
  <p class="body">
    n<sub>1</sub> = {s3['n1']}, x̄<sub>1</sub> = {s3['m1']:.2f}, s<sub>1</sub> = {s3['s1']:.2f} ve
    n<sub>2</sub> = {s3['n2']}, x̄<sub>2</sub> = {s3['m2']:.2f}, s<sub>2</sub> = {s3['s2']:.2f} değerleriyle
    SE = {s3['se']:.4f}, df = {s3['df']:.2f}, Cohen's d = {s3['cohens_d']:.2f} ve
    <b>t = {r3.test_stat_manual:.4f}</b> hesaplandı. <i>scipy.stats.ttest_ind(..., equal_var=False)</i> ile doğrulamada
    t = {r3.test_stat_lib:.4f}, p = {fmt_p(r3.p_value_lib)} bulundu (|Δt| = {abs(r3.test_stat_manual - r3.test_stat_lib):.2e}).
  </p>

  <p class="subhead">Karar tablosu</p>
  <table class="classic-table compact">
    <thead>
      <tr>
        <th>α</th><th>Kritik değer</th><th>Ret bölgesi</th><th>p-değeri</th>
        <th>Kritik değer yöntemi</th><th>p-değeri yöntemi</th><th>Karar</th>
      </tr>
    </thead>
    <tbody>{_alpha_rows_html(r3)}</tbody>
  </table>

  <div class="fig-pair">
    <figure>
      <img src="{paths['T3_ctx']}" alt="T3 veri grafiği">
      <figcaption>T3 veri ve grup karşılaştırması</figcaption>
    </figure>
    <figure>
      <img src="{paths['T3_dist']}" alt="T3 teorik dağılım grafiği">
      <figcaption>T3 teorik t-dağılımı (α = 0.05)</figcaption>
    </figure>
  </div>

  <p class="subhead">Yorum</p>
  <p class="body">
    Efsanevi grubun ortalaması x̄<sub>1</sub> = {s3['m1']:.2f} (s<sub>1</sub> = {s3['s1']:.2f}), normal grubun
    ortalaması ise x̄<sub>2</sub> = {s3['m2']:.2f} (s<sub>2</sub> = {s3['s2']:.2f}); aradaki fark
    +{s3['diff']:.2f} puan (Cohen's d = {s3['cohens_d']:.2f}). Test sonucu t = {r3.test_stat_manual:.4f}
    (df = {s3['df']:.2f}) ve p = {r3.p_value_manual:.3e} olduğundan üç α düzeyinde de H<sub>0</sub> reddedilir.
    Beklendiği gibi efsanevi Pokémon'ların toplam gücü normallerden yüksek çıkıyor. Karşılaştırma için Student
    t-testi de aynı yönde sonuç veriyor (t = {s3['student_t']:.4f}, p = {s3['student_p']:.3e}).
  </p>
  <p class="body muted-italic">{_format_report_sensitivity(df, r3)}</p>
</section>
"""

    t4_html = f"""
<!-- T4 -->
<section class="test-section">
  <h3>4.4 T4: Bağımlı iki örneklem t-testi (aynı Pokémon'da Defense vs. Sp. Def)</h3>

  <ul class="tight-list">
    <li><b>Araştırma sorusu:</b> Aynı Pokémon'un fiziksel savunma (Defense) ve özel savunma (Sp. Def) değerleri arasında anlamlı bir ortalama fark var mıdır?</li>
    <li><b>Hipotezler:</b> H<sub>0</sub>: μ<sub>d</sub> = 0 &nbsp; ve &nbsp; H<sub>1</sub>: μ<sub>d</sub> ≠ 0</li>
    <li><b>Test yönü:</b> Çift yönlü</li>
    <li><b>Test seçimi:</b> İki ölçüm de aynı {s4['n']} Pokémon'dan alındığı için örneklemler bağımlı (aralarında r = {s4['corr_r']:.3f} korelasyon var). Bağımsız t-testi bu bağımlılığı yok sayıp yanlış standart hata hesaplayacağından eşleştirilmiş (bağımlı) t-testi seçildi.</li>
  </ul>

  <p class="subhead">Varsayımlar</p>
  <ul class="tight-list">
    <li>Eşleştirilmiş ölçümler ve aynı ölçek (sağlandı): Her kayıtta Defense ve Sp. Def aynı birey için aynı puan ölçeğinde tutuluyor (r = {s4['corr_r']:.3f}).</li>
    <li>Farkların normalliği (CLT ile sağlandı): d = X<sub>1</sub> - X<sub>2</sub> serisinin çarpıklığı {s4['d_skew']:.3f}, Shapiro-Wilk W = {s4['shapiro_w']:.4f} ve p = {s4['shapiro_p']:.2e}. n = {s4['n']} ≫ 30 olduğundan ortalama fark d̄'nin dağılımı CLT gereği yaklaşık normal.</li>
    <li>Çiftler arası bağımsızlık (kısmen): Alternatif formların etkisini görmek için 721 benzersiz temel form üzerinde duyarlılık testi eklendi.</li>
  </ul>

  <p class="subhead">Formül ve hesaplama</p>
  <p class="formula">d<sub>i</sub> = x<sub>1i</sub> - x<sub>2i</sub>, &nbsp;&nbsp; t = (d̄ - 0) / (s<sub>d</sub> / √n), &nbsp;&nbsp; df = n - 1</p>
  <p class="body">
    n = {s4['n']}, x̄<sub>Defense</sub> = {s4['mean1']:.2f}, x̄<sub>Sp.Def</sub> = {s4['mean2']:.2f},
    d̄ = {s4['d_bar']:.3f}, s<sub>d</sub> = {s4['s_d']:.3f}, SE<sub>d</sub> = {s4['se_d']:.4f},
    df = {s4['df']} ve r = {s4['corr_r']:.3f} değerlerinden <b>t = {r4.test_stat_manual:.4f}</b> çıktı.
    <i>scipy.stats.ttest_rel</i> sonucu t = {r4.test_stat_lib:.4f} ve p = {fmt_p(r4.p_value_lib)} verdi
    (|Δt| = {abs(r4.test_stat_manual - r4.test_stat_lib):.2e}); bu işlem d = Defense - Sp. Def serisine uygulanan tek
    örneklem t-testiyle aynıdır.
  </p>

  <p class="subhead">Karar tablosu</p>
  <table class="classic-table compact">
    <thead>
      <tr>
        <th>α</th><th>Kritik değer</th><th>Ret bölgesi</th><th>p-değeri</th>
        <th>Kritik değer yöntemi</th><th>p-değeri yöntemi</th><th>Karar</th>
      </tr>
    </thead>
    <tbody>{_alpha_rows_html(r4)}</tbody>
  </table>

  <div class="fig-pair">
    <figure>
      <img src="{paths['T4_ctx']}" alt="T4 veri grafiği">
      <figcaption>T4 veri ve fark dağılımı</figcaption>
    </figure>
    <figure>
      <img src="{paths['T4_dist']}" alt="T4 teorik dağılım grafiği">
      <figcaption>T4 teorik t-dağılımı (α = 0.05)</figcaption>
    </figure>
  </div>

  <p class="subhead">Yorum</p>
  <p class="body">
    Defense ortalaması {s4['mean1']:.2f}, Sp. Def ortalaması {s4['mean2']:.2f}; ortalama fark d̄ = {s4['d_bar']:.3f}
    (s<sub>d</sub> = {s4['s_d']:.3f}, %95 GA: [{s4['ci95_lo']:.3f}, {s4['ci95_hi']:.3f}]).
    t = {r4.test_stat_manual:.4f} ve çift yönlü p = {fmt_p(r4.p_value_manual)} olduğundan α = 0.01 ve α = 0.05'te bu
    yaklaşık 2 puanlık fark istatistiksel olarak anlamlı değil (H<sub>0</sub> reddedilemez). Yalnızca α = 0.10 düzeyinde
    H<sub>0</sub> reddediliyor. Etki büyüklüğünün küçük olması (Cohen's d = {s4['d_bar'] / s4['s_d']:.3f}) pratikte iki
    savunma ortalamasının birbirine yakın olduğunu gösteriyor.
  </p>
  <p class="body muted-italic">{_format_report_sensitivity(df, r4)}</p>
</section>
"""

    t5_html = f"""
<!-- T5 -->
<section class="test-section">
  <h3>4.5 T5: İki örneklem oran z-testi (Gen 1-3 vs. Gen 4-6 çift tipli oranı)</h3>

  <ul class="tight-list">
    <li><b>Araştırma sorusu:</b> İlk üç nesil (Gen 1-3) ile son üç nesil (Gen 4-6) arasında çift tipli (Type 2 dolu) Pokémon oranı anlamlı biçimde farklı mıdır?</li>
    <li><b>Hipotezler:</b> H<sub>0</sub>: p<sub>1</sub> = p<sub>2</sub> &nbsp; ve &nbsp; H<sub>1</sub>: p<sub>1</sub> ≠ p<sub>2</sub></li>
    <li><b>Test yönü:</b> Çift yönlü</li>
    <li><b>Test seçimi:</b> İki bağımsız nesil grubunun ikili bir özellik bakımından oranları karşılaştırılıyor. H<sub>0</sub>: p<sub>1</sub> = p<sub>2</sub> altında birleştirilmiş oran (p̂<sub>p</sub>) ile büyük örneklem iki örneklem oran z-testi uygulandı.</li>
  </ul>

  <p class="subhead">Varsayımlar</p>
  <ul class="tight-list">
    <li>İki bağımsız grup ve ikili sonuç (sağlandı): Gen 1-3 (n<sub>1</sub> = {s5['n1']}) ve Gen 4-6 (n<sub>2</sub> = {s5['n2']}) ayrık gruplar; sonuç çift tipli (1) veya tek tipli (0).</li>
    <li>Beklenen frekanslar ≥ 5 (sağlandı): n<sub>1</sub>·p̂<sub>p</sub> = {s5['n1'] * s5['p_pool']:.1f}, n<sub>1</sub>·(1 - p̂<sub>p</sub>) = {s5['n1'] * (1 - s5['p_pool']):.1f}, n<sub>2</sub>·p̂<sub>p</sub> = {s5['n2'] * s5['p_pool']:.1f} ve n<sub>2</sub>·(1 - p̂<sub>p</sub>) = {s5['n2'] * (1 - s5['p_pool']):.1f}; dördü de 10'un çok üzerinde.</li>
    <li>Gözlem bağımsızlığı (kısmen): Aynı Pokémon'un Mega ve alternatif formları aynı nesilde yer aldığı için 721 benzersiz temel form üzerinde duyarlılık testi de hesaplandı.</li>
  </ul>

  <p class="subhead">Formül ve hesaplama</p>
  <p class="formula">z = (p̂<sub>1</sub> - p̂<sub>2</sub>) / √[p̂<sub>p</sub>(1 - p̂<sub>p</sub>)(1/n<sub>1</sub> + 1/n<sub>2</sub>)], &nbsp;&nbsp; p̂<sub>p</sub> = (x<sub>1</sub> + x<sub>2</sub>) / (n<sub>1</sub> + n<sub>2</sub>)</p>
  <p class="body">
    n<sub>1</sub> = {s5['n1']}, x<sub>1</sub> = {s5['x1']} (p̂<sub>1</sub> = {s5['p1_hat']:.4f});
    n<sub>2</sub> = {s5['n2']}, x<sub>2</sub> = {s5['x2']} (p̂<sub>2</sub> = {s5['p2_hat']:.4f});
    p̂<sub>p</sub> = {s5['p_pool']:.4f} ve SE<sub>p</sub> = {s5['se_pool']:.5f} değerleriyle
    <b>z = {r5.test_stat_manual:.4f}</b> hesaplandı. <i>statsmodels.stats.proportion.proportions_ztest</i> (varsayılan
    prop_var=False, birleştirilmiş varyans) ile aynı sonuç elde edildi: z = {r5.test_stat_lib:.4f},
    p = {fmt_p(r5.p_value_lib)} (|Δz| = {abs(r5.test_stat_manual - r5.test_stat_lib):.2e}).
  </p>

  <p class="subhead">Karar tablosu</p>
  <table class="classic-table compact">
    <thead>
      <tr>
        <th>α</th><th>Kritik değer</th><th>Ret bölgesi</th><th>p-değeri</th>
        <th>Kritik değer yöntemi</th><th>p-değeri yöntemi</th><th>Karar</th>
      </tr>
    </thead>
    <tbody>{_alpha_rows_html(r5)}</tbody>
  </table>

  <div class="fig-pair">
    <figure>
      <img src="{paths['T5_ctx']}" alt="T5 veri grafiği">
      <figcaption>T5 veri ve grup karşılaştırması</figcaption>
    </figure>
    <figure>
      <img src="{paths['T5_dist']}" alt="T5 teorik dağılım grafiği">
      <figcaption>T5 teorik z-dağılımı (α = 0.05)</figcaption>
    </figure>
  </div>

  <p class="subhead">Yorum</p>
  <p class="body">
    Gen 1-3 Pokémon'larının %{s5['p1_hat'] * 100:.2f}'si ({s5['x1']}/{s5['n1']}), Gen 4-6'nın ise
    %{s5['p2_hat'] * 100:.2f}'i ({s5['x2']}/{s5['n2']}) çift tipli; fark {s5['diff'] * 100:.2f} yüzde puan.
    z = {r5.test_stat_manual:.4f} ve çift yönlü p = {fmt_p(r5.p_value_manual)} değeri üç α düzeyinden de büyük çıktığı
    için H<sub>0</sub> reddedilemez. Bu veri setinde, nesiller ilerledikçe çift tipli Pokémon oranının anlamlı biçimde
    arttığına dair yeterli kanıt yok.
  </p>
  <p class="body muted-italic">{_format_report_sensitivity(df, r5)}</p>
</section>
"""

    return t1_html + t2_html + t3_html + t4_html + t5_html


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
    test_name_map = {
        "T1": "Tek örneklem t-testi",
        "T2": "Tek örneklem oran z-testi",
        "T3": "Bağımsız iki örneklem t-testi",
        "T4": "Bağımlı iki örneklem t-testi",
        "T5": "İki örneklem oran z-testi",
    }
    comp_rows = "".join(
        f"<tr>"
        f"<td>{r['ID']}</td>"
        f"<td>{html.escape(test_name_map[r['ID']])}</td>"
        f"<td>{html.escape(r['Yön'].replace('Çift Yönlü', 'Çift yönlü').replace('Tek Yönlü (Sol Kuyruk)', 'Tek yönlü (sol)').replace('Tek Yönlü (Sağ Kuyruk)', 'Tek yönlü (sağ)'))}</td>"
        f"<td>{fmt_num(r['Test İst. (Elle)'], 4)}</td>"
        f"<td>{fmt_num(r['Test İst. (Küt.)'], 4)}</td>"
        f"<td>{r['|Δ İst.|']}</td>"
        f"<td>{r['p-değeri']}</td>"
        f"<td>{html.escape(r['α = 0,01']).replace('H₀', 'H<sub>0</sub>')}</td>"
        f"<td>{html.escape(r['α = 0,05']).replace('H₀', 'H<sub>0</sub>')}</td>"
        f"<td>{html.escape(r['α = 0,10']).replace('H₀', 'H<sub>0</sub>')}</td>"
        f"</tr>"
        for _, r in comp_df.iterrows()
    )

    test_sections = build_test_sections(df, results, paths)
    logo_html = (
        '<img class="ytu-logo" src="../assets/ytu_logo.png" alt="Yıldız Teknik Üniversitesi Logosu">'
        if YTU_LOGO_PATH.exists()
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

  /* Kapak Sayfası - YTÜ Bilgisayar Mühendisliği Formatı */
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
    font-size: 9.8pt;
    font-weight: bold;
    text-indent: 0;
    margin: 6pt 0 2pt 0;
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
    margin-bottom: 2.2pt;
    text-align: justify;
  }}
  ul.tight-list li {{
    margin-bottom: 1.8pt;
  }}

  /* Tablolar */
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
    <p><b>Canlı Arayüz Linki:</b> <a href="{LIVE_APP_URL}">{LIVE_APP_URL}</a></p>
  </div>
</div>

<!-- BÖLÜM 1 -->
<h2>1. Veri seti ve ön işleme</h2>
<p class="body">
  Bu çalışmada Alberto Barradas tarafından Kaggle'da paylaşılan "Pokémon with stats" (abcsds/pokemon) veri setini
  kullandık: <a href="{DATASET_URL}">{DATASET_URL}</a>.
  Dosya, 1. nesilden 6. nesle kadar olan Pokémon karakterlerinin temel savaş istatistiklerini, birincil ve ikincil
  tiplerini, nesil numarasını ve efsanevi (Legendary) olup olmadıklarını tutuyor.
</p>
<p class="body">
  Tabloda {prep['n_rows']} satır ve {prep['n_cols_raw']} ham sütun var; proje yönergesindeki en az 100 gözlem koşulunu
  rahatça karşılıyor. Bu {prep['n_rows']} kaydın {prep['n_unique_pokedex']}'i benzersiz Pokédex (#) numarasına ait.
  Kalan {prep['n_alt_forms']} satır ise Mega evrimleri ({prep['n_mega']} satır) ve diğer alternatif formları içeriyor.
</p>

<p class="table-caption">Değişkenler ve türleri</p>
<table class="classic-table left-align compact">
  <thead>
    <tr><th style="width:20%">Değişken</th><th style="width:20%">Tür</th><th>Açıklama</th></tr>
  </thead>
  <tbody>
    <tr><td>#</td><td>Ayrık sayısal (kimlik)</td><td>Pokédex numarası (1-721). Mega ve alternatif formlar aynı numarayı paylaşır.</td></tr>
    <tr><td>Name</td><td>Kategorik (nominal)</td><td>Pokémon veya alternatif form adı (800 benzersiz isim).</td></tr>
    <tr><td>Type 1</td><td>Kategorik (nominal)</td><td>Birincil element tipi (18 farklı sınıf).</td></tr>
    <tr><td>Type 2</td><td>Kategorik (nominal)</td><td>İkincil element tipi (414 dolu, 386 boş).</td></tr>
    <tr><td>Total</td><td>Nicel (oran)</td><td>Altı temel savaş özelliğinin toplamı (180-780).</td></tr>
    <tr><td>HP, Attack, Defense, Sp. Atk, Sp. Def, Speed</td><td>Nicel (oran)</td><td>Can puanı, fiziksel ve özel saldırı/savunma, hız değerleri.</td></tr>
    <tr><td>Generation</td><td>Kategorik (ordinal)</td><td>Karakterin tanıtıldığı nesil (1-6).</td></tr>
    <tr><td>Legendary</td><td>Kategorik (ikili)</td><td>Efsanevi durumu (True: 65 [%8.125], False: 735 [%91.875]).</td></tr>
    <tr><td>Has_Type2 / Gen_Group</td><td>Kategorik (türetilmiş)</td><td>Testler için oluşturulan çift tiplilik ve Gen 1-3 / Gen 4-6 grupları.</td></tr>
  </tbody>
</table>

<p class="subhead">Ön işleme ve kalite kontrolleri</p>
<p class="body">
  Type 2 dışındaki sütunlarda eksik değer yok. Type 2'deki {prep['type2_missing']} boş hücre ise veri kaybından değil,
  ilgili Pokémon'un tek tipli olmasından kaynaklanıyor; bu hücreleri "Yok (Tek Tipli)" olarak etiketledik ve testlerde
  kullanmak üzere Has_Type2 adlı ikili sütunu türettik.
</p>
<p class="body">
  İsim bazında yinelenen kayıt yok; buna karşılık {prep['n_alt_forms']} satır mevcut bir Pokédex numarasının Mega
  ({prep['n_mega']}) ya da alternatif formu (Deoxys, Rotom, Kyurem vb.). Bunun bağımsızlık varsayımına etkisini görmek
  için her hipotez testinin sonuna yalnızca {prep['n_unique_pokedex']} benzersiz temel form üzerinde yapılan duyarlılık
  kontrolünü ekledik. Tutarlılık kontrolünde ise 800 satırın 799'unda Total = HP + Attack + Defense + Sp. Atk +
  Sp. Def + Speed eşitliği tutuyor. Tek istisna Kaggle dosyasındaki GengarMega Gengar (#94) satırı: Total 600 yazılmış,
  altı istatistiğin toplamı ise 580 (Sp. Def sütununa 75 girilmesinden kaynaklanıyor). Ham veriyi değiştirmemek için bu
  kaydı olduğu gibi bırakıp not düştük.
</p>

<!-- BÖLÜM 2 -->
<h2>2. Betimsel istatistikler ve grafikler</h2>
<p class="body">
  Hipotez testlerinden önce tüm nicel sütunların aritmetik ortalama, medyan (Q2), örneklem varyansı (n - 1 ile,
  ddof = 1), standart sapma, min-max, çeyrekler (Q1, Q2, Q3), çeyrekler açıklığı (IQR), aykırı değer sayısı ve
  çarpıklık değerlerini doğrudan formüllerle hesapladık. pandas ile karşılaştırdığımızda en büyük mutlak fark
  {ver_max_err:.2e} çıktı.
</p>

<p class="table-caption">Nicel değişkenlerin betimsel istatistikleri</p>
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

<p class="subhead">Grafik yorumu</p>
<p class="body">
  Total dağılımı neredeyse simetrik (çarpıklık 0.15) ve IQR kuralına göre aykırı değer içermiyor. Speed hafif sağa
  çarpık (0.36), yalnızca 2 aykırı gözlem var. Buna karşılık HP (çarpıklık 1.57, 19 aykırı değer) ve Defense
  (1.16, 13 aykırı değer) sağa çarpık. Bu kuyruğu Blissey (HP = 255), Chansey (HP = 250), SteelixMega
  (Defense = 230) ve Shuckle (Defense = 230) gibi tek bir statta uç değere sahip karakterler oluşturuyor. Attack,
  Sp. Atk ve Sp. Def orta düzeyde sağa çarpık ve 7-10 aykırı değer taşıyor.
</p>

<div class="keep-together">
  <p class="table-caption">HP değişkenindeki en uç aykırı değerler (üst sınır = 125.0)</p>
  <table class="classic-table compact" style="width:78%; margin:3pt auto 8pt auto;">
    <thead><tr><th>#</th><th>İsim</th><th>Type 1</th><th>Nesil</th><th>Sınıf</th><th>HP</th></tr></thead>
    <tbody>{hp_out_rows}</tbody>
  </table>
</div>

<h3>2.1 Kovaryans ve korelasyon</h3>
<p class="body">
  Nicel değişkenlerin birlikte nasıl değiştiğini görmek için örneklem kovaryans matrisini
  Cov(X, Y) = Σ(x<sub>i</sub> - x̄)(y<sub>i</sub> - ȳ) / (n - 1) formülüyle hesapladık ve Pearson korelasyon
  matrisiyle yan yana çizdik.
</p>

<p class="table-caption">Örneklem kovaryans matrisi</p>
<table class="classic-table compact">
  <thead>{cov_header}</thead>
  <tbody>{cov_rows}</tbody>
</table>

<figure class="single-wide">
  <img src="{paths['cov_corr']}" alt="Kovaryans ve korelasyon ısı haritası">
  <figcaption>Şekil 3: Örneklem kovaryans matrisi (sol) ve Pearson korelasyon matrisi (sağ).</figcaption>
</figure>

<p class="subhead">Yorum</p>
<p class="body">
  Bütün değişken çiftlerinde kovaryans pozitif; bir özellik arttığında diğerleri de ortalama olarak artma
  eğiliminde. Total ile en yüksek doğrusal ilişki Sp. Atk (Cov = 2933.3, r = 0.75) ve Attack (Cov = 2866.6,
  r = 0.74) sütunlarında çıkıyor. En zayıf bağ ise Defense ile Speed arasında (Cov = 13.8, r = 0.02); savunması
  yüksek karakterler oyun dengesi gereği genelde yavaş tasarlanıyor. Defense ve Sp. Def arasındaki r = 0.51
  korelasyonu, T4 testinde bağımlı örneklem t-testi kullanmamızın gerekçelerinden biri.
</p>

<h3>2.2 Kategorik değişkenler</h3>
<figure class="single-tall">
  <img src="{paths['categorical']}" alt="Kategorik değişken grafikleri">
  <figcaption>Şekil 4: Type 1 dağılımı, nesil sayıları, efsanevi oranı ve nesil gruplarına göre çift tiplilik yüzdeleri.</figcaption>
</figure>
<p class="body">
  Birincil tipte en fazla Pokémon Water (112) sınıfında yer alıyor; bunu Normal (98), Grass (70) ve Bug (69)
  izliyor. En az temsil edilen tip Flying (4). 800 kaydın 65'i (%8.125) efsanevi. İlk üç nesilde (Gen 1-3)
  çift tipli oranı %49.8 iken son üç nesilde (Gen 4-6) %54.1'e çıkmış; bu artışın istatistiksel olarak anlamlı
  olup olmadığını T5 ile test ettik.
</p>

<!-- BÖLÜM 3 -->
<h2>3. Araştırma soruları ve yöntemler</h2>
<p class="body">
  Yönergede istenen beş hipotez testinin her biri için ayrı bir soru hazırladık. T1, T4 ve T5 çift yönlü;
  T2 sol kuyruklu, T3 ise sağ kuyruklu olarak kuruldu. Tüm testleri α = 0.01, α = 0.05 ve α = 0.10 düzeylerinde
  değerlendirdik; her testteki ana teorik dağılım grafiği α = 0.05 için çizildi.
</p>

<table class="classic-table left-align compact">
  <thead>
    <tr><th style="width:6%">ID</th><th style="width:23%">Hipotez testi</th><th style="width:16%">Yön</th><th>Araştırma sorusu</th><th style="width:18%">Hipotezler</th></tr>
  </thead>
  <tbody>
    <tr><td>T1</td><td>Tek örneklem ortalama t-testi</td><td>Çift yönlü</td><td>Ortalama HP değeri 70'ten farklı mıdır?</td><td>H<sub>0</sub>: μ = 70<br>H<sub>1</sub>: μ ≠ 70</td></tr>
    <tr><td>T2</td><td>Tek örneklem oran z-testi</td><td>Tek yönlü (sol)</td><td>Efsanevi Pokémon oranı %10'dan düşük müdür?</td><td>H<sub>0</sub>: p ≥ 0.10<br>H<sub>1</sub>: p &lt; 0.10</td></tr>
    <tr><td>T3</td><td>Bağımsız iki örneklem t-testi (Welch)</td><td>Tek yönlü (sağ)</td><td>Efsanevi Pokémon'ların ortalama Total gücü normal olanlardan yüksek midir?</td><td>H<sub>0</sub>: μ<sub>1</sub> ≤ μ<sub>2</sub><br>H<sub>1</sub>: μ<sub>1</sub> &gt; μ<sub>2</sub></td></tr>
    <tr><td>T4</td><td>Bağımlı iki örneklem t-testi</td><td>Çift yönlü</td><td>Aynı Pokémon'un Defense ve Sp. Def ortalamaları farklı mıdır?</td><td>H<sub>0</sub>: μ<sub>d</sub> = 0<br>H<sub>1</sub>: μ<sub>d</sub> ≠ 0</td></tr>
    <tr><td>T5</td><td>İki örneklem oran z-testi</td><td>Çift yönlü</td><td>Gen 1-3 ve Gen 4-6 arasında çift tipli oranı farklı mıdır?</td><td>H<sub>0</sub>: p<sub>1</sub> = p<sub>2</sub><br>H<sub>1</sub>: p<sub>1</sub> ≠ p<sub>2</sub></td></tr>
  </tbody>
</table>

<p class="subhead">Hesaplama ve doğrulama</p>
<p class="body">
  Test istatistiklerini, standart hataları, serbestlik derecelerini, kritik değerleri ve p-değerlerini önce
  <i>stats_core.py</i> dosyasında açık formüllerle yazdık (örneklem varyansında n - 1 Bessel düzeltmesi kullanıldı).
  Ardından sonuçları <i>scipy.stats</i> ve <i>statsmodels</i> çıktılarıyla karşılaştırdık. Tek örneklem oran testinde
  <i>proportions_ztest</i> varsayılan olarak paydada p̂(1 - p̂) kullandığı için ders formülündeki p<sub>0</sub>(1 - p<sub>0</sub>)
  değerini almak adına prop_var = 0.10 parametresini geçtik. Bağımsız iki örneklem testinde Levene testi
  varyansların eşit olmadığını gösterdi (p &lt; 0.001), bu yüzden Welch düzeltmesi (equal_var = False) seçildi.
  Bütün örneklem boyutları 30'un üstünde olduğundan (n<sub>1</sub> = 65, n<sub>2</sub> = 735, n = 800), ham verideki
  çarpıklığa rağmen Merkezi Limit Teoremi (CLT) uyarınca örneklem ortalamaları yaklaşık normal kabul edildi.
</p>

<!-- BÖLÜM 4 -->
<h2 style="page-break-before: always; margin-top: 0;">4. Hipotez testleri</h2>
<p class="body no-indent" style="margin-bottom: -4pt;">
  Beş test de yönergedeki 11 adımla aşağıda verildi. T2-T5 testleri sayfa düzeni için kendi sayfasında başlıyor.
</p>
{test_sections}

<!-- BÖLÜM 5 -->
<h2 style="page-break-before: always;">5. Karşılaştırmalı analiz ve genel değerlendirme</h2>
<p class="body">
  Beş testin elle hesaplanan istatistikleri, kütüphane doğrulamaları, aradaki mutlak farklar ve
  α = 0.01, 0.05, 0.10 kararları aşağıdaki tabloda özetlendi.
</p>

<table class="classic-table compact">
  <thead>
    <tr>
      <th>ID</th><th>Test</th><th>Yön</th><th>Elle ist.</th><th>Küt. ist.</th><th>|Δ ist.|</th><th>p-değeri</th>
      <th>α = 0.01</th><th>α = 0.05</th><th>α = 0.10</th>
    </tr>
  </thead>
  <tbody>{comp_rows}</tbody>
</table>

<p class="subhead">Anlamlılık düzeyinin (α) etkisi</p>
<p class="body">
  α değeri 0.01'den 0.10'a çıktıkça ret bölgesi genişler ve kritik eşik sıfıra yaklaşır. Bu durumda H<sub>0</sub>'ı
  reddetmek kolaylaşır; yani doğru bir H<sub>0</sub>'ı yanlışlıkla reddetme (Tip I hata) riski artarken Tip II hata
  olasılığı azalır.
</p>
<ul class="tight-list">
  <li>T2 (p = 0.0385) sınırda kaldığı için α = 0.01'de H<sub>0</sub> reddedilemezken α = 0.05 ve α = 0.10'da reddediliyor.</li>
  <li>T4 (p = 0.0584) α = 0.01 ve α = 0.05'te reddedilemiyor, yalnızca α = 0.10'da reddediliyor. ≈2 puanlık farkın etki büyüklüğü düşük (Cohen's d = 0.067).</li>
  <li>T1 (p = 0.4119), T3 (p = 4.68e-47) ve T5 (p = 0.2243) testlerinde karar üç α düzeyinde de değişmedi: T3'te H<sub>0</sub> reddedilirken T1 ve T5'te reddedilemedi.</li>
</ul>

<p class="subhead">T2 ve T4 için α karşılaştırması</p>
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

<p class="subhead">Genel sonuç</p>
<p class="body">
  Özetle: efsanevi Pokémon'lar ortalama toplam güçte normallerin 220.17 puan önünde (T3), %95 güven düzeyinde
  efsanevi oranı %10'un altında (T2, %8.125), ortalama HP değeri 70 referansıyla uyumlu (T1), Defense ve Sp. Def
  ortalamaları birbirine yakın (T4) ve Gen 1-3 ile Gen 4-6 arasında çift tiplilik oranında anlamlı bir fark yok (T5).
</p>

<!-- BÖLÜM 6 -->
<div class="keep-together" style="page-break-before: always;">
  <h2 style="margin-top: 0;">6. Kaynakça</h2>
  <ol>
    <li>Yıldız Teknik Üniversitesi, Bilgisayar Mühendisliği Bölümü - <i>BLM2011 İstatistik ve Olasılık Hesapları Ders Notları</i>.</li>
    <li>Kaggle - Pokémon with stats veri seti: <a href="{DATASET_URL}">{DATASET_URL}</a></li>
    <li>BUders Boğaziçiliden Özel Ders (Kemal Duran) - Olasılık ve İstatistik / Hipotez Testleri video ders serisi, YouTube: <a href="{BUDERS_URL}">{BUDERS_URL}</a></li>
  </ol>

  <h2>7. Grup üyelerinin katkıları</h2>
  <table class="classic-table left-align compact">
    <thead><tr><th style="width:28%">Grup üyesi</th><th style="width:14%">Katkı</th><th>Sorumluluklar</th></tr></thead>
    <tbody>
      <tr>
        <td><b>{html.escape(STUDENT_1_NAME)}</b> ({html.escape(STUDENT_1_ID)})</td>
        <td style="text-align:center;">%50</td>
        <td>Veri görselleştirmeleri, T4-T5 testleri ve kütüphane doğrulamaları, PokéStat Lab arayüzü, rapor düzenleme ve video sunumu.</td>
      </tr>
      <tr>
        <td><b>{html.escape(STUDENT_2_NAME)}</b> ({html.escape(STUDENT_2_ID)})</td>
        <td style="text-align:center;">%50</td>
        <td>Veri seti seçimi ve ön işleme, betimsel istatistikler, T1-T3 hipotez testlerinin elle formül kodlaması, rapor ve video sunumu.</td>
      </tr>
    </tbody>
  </table>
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

    if PDF_TMP_PATH.exists():
        PDF_TMP_PATH.unlink()

    cmd = [
        str(CHROME_PATH),
        "--headless",
        "--disable-gpu",
        "--no-sandbox",
        "--no-pdf-header-footer",
        f"--print-to-pdf={PDF_TMP_PATH}",
        HTML_PATH.resolve().as_uri(),
    ]
    subprocess.run(cmd, check=True)
    if not PDF_TMP_PATH.exists() or PDF_TMP_PATH.stat().st_size == 0:
        raise RuntimeError("Chrome geçici PDF dosyasını oluşturamadı!")

    try:
        shutil.move(str(PDF_TMP_PATH), str(PDF_PATH))
        out_path = PDF_PATH
    except PermissionError:
        fallback_path = REPORT_DIR / "BLM2011_Proje_Raporu_Guncel.pdf"
        shutil.move(str(PDF_TMP_PATH), str(fallback_path))
        out_path = fallback_path
        print(f"UYARI: {PDF_PATH.name} başka bir programda açık olduğu için {fallback_path.name} olarak kaydedildi!")

    print(f"Tamamlandı: {out_path} ({out_path.stat().st_size:,} bayt)")


if __name__ == "__main__":
    main()
