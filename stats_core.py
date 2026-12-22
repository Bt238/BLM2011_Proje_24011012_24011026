"""
BLM2011 İstatistik ve Olasılık Hesapları Projesi
Veri ön işleme, betimsel istatistikler ve 5 temel hipotez testi modülü.

Not: Tüm test istatistikleri, kritik değerler ve p-değerleri önce ders
kapsamındaki matematiksel formüllerle elle kodlanır; ardından scipy.stats /
statsmodels hazır fonksiyonlarıyla doğrulanır.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.proportion import proportions_ztest

# --- Sabitler -----------------------------------------------------------------

DATA_PATH = Path(__file__).parent / "data" / "Pokemon.csv"
DATASET_URL = "https://www.kaggle.com/datasets/abcsds/pokemon"

QUANT_COLS = ["Total", "HP", "Attack", "Defense", "Sp. Atk", "Sp. Def", "Speed"]
BASE_STAT_COLS = ["HP", "Attack", "Defense", "Sp. Atk", "Sp. Def", "Speed"]
CAT_COLS = ["Type 1", "Type 2", "Generation", "Legendary", "Has_Type2", "Gen_Group"]
ALPHA_LEVELS = [0.01, 0.05, 0.10]

# --- Veri Yükleme ve Ön İşleme ------------------------------------------------


def load_data(path: Path | str = DATA_PATH) -> pd.DataFrame:
    """Ham Pokemon.csv dosyasını okur ve analiz için türetilmiş sütunları ekler."""
    df = pd.read_csv(path)

    # Tip dönüşümleri ve eksik değer yönetimi
    df["Type 2_Clean"] = df["Type 2"].fillna("Yok (Tek Tipli)")
    df["Has_Type2"] = df["Type 2"].notna()
    df["Type_Count_Label"] = np.where(df["Has_Type2"], "Çift Tipli", "Tek Tipli")
    df["Legendary_Label"] = np.where(df["Legendary"], "Efsanevi", "Normal")
    df["Gen_Group"] = np.where(df["Generation"] <= 3, "Gen 1–3", "Gen 4–6")
    df["Stat_Sum"] = df[BASE_STAT_COLS].sum(axis=1)
    df["Total_Matches_Sum"] = df["Total"] == df["Stat_Sum"]
    df["Is_Mega"] = df["Name"].str.contains("Mega ", na=False)
    df["Is_First_Form"] = ~df.duplicated(subset=["#"], keep="first")

    return df


def get_preprocessing_summary(df: pd.DataFrame) -> dict[str, Any]:
    """Veri ön işleme ve veri kalitesi özetini döndürür."""
    mismatches = df[~df["Total_Matches_Sum"]][
        ["#", "Name", "Total", "Stat_Sum", "HP", "Attack", "Defense", "Sp. Atk", "Sp. Def", "Speed"]
    ]
    return {
        "n_rows": int(len(df)),
        "n_cols_raw": 13,
        "n_unique_pokedex": int(df["#"].nunique()),
        "n_alt_forms": int(len(df) - df["#"].nunique()),
        "n_mega": int(df["Is_Mega"].sum()),
        "type2_missing": int(df["Type 2"].isna().sum()),
        "type2_filled": int(df["Type 2"].notna().sum()),
        "other_missing": int(df.drop(columns=["Type 2"]).isna().sum().sum()),
        "duplicate_names": int(df["Name"].duplicated().sum()),
        "mismatches": mismatches,
        "generation_counts": df["Generation"].value_counts().sort_index().to_dict(),
        "legendary_counts": df["Legendary_Label"].value_counts().to_dict(),
    }


# --- Betimsel İstatistikler (Matematiksel Formüllerle) -----------------------


def _manual_quantile(sorted_vals: np.ndarray, q: float) -> float:
    """Doğrusal interpolasyonla (numpy/pandas 'linear' yöntemi) çeyrek/yüzdelik hesaplar."""
    n = len(sorted_vals)
    pos = q * (n - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    frac = pos - lo
    return float(sorted_vals[lo] + frac * (sorted_vals[hi] - sorted_vals[lo]))


def compute_manual_descriptive(series: pd.Series) -> dict[str, Any]:
    """Bir nicel değişken için tüm betimsel istatistikleri elle formülle hesaplar."""
    vals = np.asarray(series.dropna(), dtype=float)
    n = len(vals)
    sorted_vals = np.sort(vals)

    mean = float(sum(vals) / n)
    variance = float(sum((x - mean) ** 2 for x in vals) / (n - 1))  # Örneklem varyansı (ddof=1)
    std = float(math.sqrt(variance))

    q1 = _manual_quantile(sorted_vals, 0.25)
    q2 = _manual_quantile(sorted_vals, 0.50)  # Medyan
    q3 = _manual_quantile(sorted_vals, 0.75)
    iqr = q3 - q1

    lower_fence = q1 - 1.5 * iqr
    upper_fence = q3 + 1.5 * iqr
    outliers = vals[(vals < lower_fence) | (vals > upper_fence)]

    # Düzeltilmiş Fisher-Pearson çarpıklık katsayısı (G1)
    m3 = sum(((x - mean) / std) ** 3 for x in vals)
    skewness = float((n / ((n - 1) * (n - 2))) * m3)

    # Aşırı basıklık (excess kurtosis, pandas .kurt() ile uyumlu)
    m4 = sum(((x - mean) / std) ** 4 for x in vals)
    kurtosis = float(
        (n * (n + 1) / ((n - 1) * (n - 2) * (n - 3))) * m4
        - (3 * (n - 1) ** 2) / ((n - 2) * (n - 3))
    )

    return {
        "n": n,
        "mean": mean,
        "median": q2,
        "variance": variance,
        "std": std,
        "min": float(sorted_vals[0]),
        "max": float(sorted_vals[-1]),
        "q1": q1,
        "q2": q2,
        "q3": q3,
        "iqr": iqr,
        "lower_fence": lower_fence,
        "upper_fence": upper_fence,
        "outlier_count": int(len(outliers)),
        "outlier_values": sorted([float(v) for v in outliers]),
        "skewness": skewness,
        "kurtosis": kurtosis,
    }


def descriptive_table(df: pd.DataFrame, cols: list[str] = QUANT_COLS) -> pd.DataFrame:
    """Tüm nicel değişkenlerin betimsel istatistik tablosunu oluşturur."""
    rows = []
    for col in cols:
        st = compute_manual_descriptive(df[col])
        rows.append(
            {
                "Değişken": col,
                "n": st["n"],
                "Ortalama": st["mean"],
                "Medyan (Q2)": st["median"],
                "Varyans (s²)": st["variance"],
                "Std. Sapma (s)": st["std"],
                "Min": st["min"],
                "Q1": st["q1"],
                "Q3": st["q3"],
                "Max": st["max"],
                "IQR": st["iqr"],
                "Alt Sınır": st["lower_fence"],
                "Üst Sınır": st["upper_fence"],
                "Aykırı Sayısı": st["outlier_count"],
                "Çarpıklık": st["skewness"],
            }
        )
    return pd.DataFrame(rows)


def compute_covariance_matrix(df: pd.DataFrame, cols: list[str] = QUANT_COLS) -> pd.DataFrame:
    """Örneklem kovaryans matrisini Cov(X,Y) = Σ(xi-x̄)(yi-ȳ)/(n-1) formülüyle hesaplar."""
    data = df[cols].to_numpy(dtype=float)
    n, k = data.shape
    means = data.sum(axis=0) / n
    centered = data - means
    cov_mat = (centered.T @ centered) / (n - 1)
    return pd.DataFrame(cov_mat, index=cols, columns=cols)


def compute_correlation_matrix(df: pd.DataFrame, cols: list[str] = QUANT_COLS) -> pd.DataFrame:
    """Pearson korelasyon matrisini ρ = Cov(X,Y) / (sX · sY) formülüyle hesaplar."""
    cov = compute_covariance_matrix(df, cols)
    stds = np.sqrt(np.diag(cov.to_numpy()))
    corr = cov.to_numpy() / np.outer(stds, stds)
    return pd.DataFrame(corr, index=cols, columns=cols)


def get_outlier_records(df: pd.DataFrame, col: str) -> pd.DataFrame:
    """Verilen nicel sütundaki IQR aykırı değer satırlarını döndürür."""
    st = compute_manual_descriptive(df[col])
    mask = (df[col] < st["lower_fence"]) | (df[col] > st["upper_fence"])
    return df.loc[mask, ["#", "Name", "Type 1", "Generation", "Legendary_Label", col]].sort_values(
        by=col, ascending=False
    )


def verify_descriptive_against_pandas(df: pd.DataFrame, cols: list[str] = QUANT_COLS) -> pd.DataFrame:
    """Elle hesaplanan betimsel istatistikleri pandas ile doğrular."""
    checks = []
    for col in cols:
        m = compute_manual_descriptive(df[col])
        s = df[col]
        checks.append(
            {
                "Değişken": col,
                "Δ Ortalama": abs(m["mean"] - float(s.mean())),
                "Δ Varyans": abs(m["variance"] - float(s.var(ddof=1))),
                "Δ Std": abs(m["std"] - float(s.std(ddof=1))),
                "Δ Medyan": abs(m["median"] - float(s.median())),
                "Δ IQR": abs(m["iqr"] - float(s.quantile(0.75) - s.quantile(0.25))),
                "Δ Çarpıklık": abs(m["skewness"] - float(s.skew())),
            }
        )
    return pd.DataFrame(checks)


# --- Hipotez Testi Veri Yapısı ------------------------------------------------


@dataclass
class HypothesisTestResult:
    test_id: str
    short_name: str
    title: str
    distribution: str  # "t" veya "z"
    tail: str  # "two-sided", "less", "greater"
    tail_label: str  # "Çift Yönlü", "Tek Yönlü (Sol Kuyruk)", "Tek Yönlü (Sağ Kuyruk)"
    research_question: str
    h0: str
    h1: str
    formula_latex: str
    justification: str
    assumptions: list[dict[str, str]]
    summary_stats: dict[str, Any]
    test_stat_manual: float
    p_value_manual: float
    df: float | None  # z-testi için None
    test_stat_lib: float
    p_value_lib: float
    lib_name: str
    lib_note: str
    alpha_decisions: list[dict[str, Any]] = field(default_factory=list)
    interpretation_by_alpha: dict[float, str] = field(default_factory=dict)
    general_interpretation: str = ""
    sensitivity_note: str = ""


def _critical_values(distribution: str, tail: str, alpha: float, df: float | None) -> tuple[float | None, float | None]:
    """Verilen dağılım, yön ve α için (alt_kritik, üst_kritik) değerlerini döndürür."""
    dist = stats.t(df) if distribution == "t" else stats.norm
    if tail == "two-sided":
        c = float(dist.ppf(1.0 - alpha / 2.0))
        return (-c, c)
    if tail == "less":
        return (float(dist.ppf(alpha)), None)
    if tail == "greater":
        return (None, float(dist.ppf(1.0 - alpha)))
    raise ValueError(f"Geçersiz yön: {tail}")


def _p_value(distribution: str, tail: str, stat_val: float, df: float | None) -> float:
    """Dağılım, yön ve test istatistiğine göre p-değerini hesaplar (sf ile yüksek hassasiyet)."""
    dist = stats.t(df) if distribution == "t" else stats.norm
    if tail == "two-sided":
        return float(2.0 * dist.sf(abs(stat_val)))
    if tail == "less":
        return float(dist.cdf(stat_val))
    if tail == "greater":
        return float(dist.sf(stat_val))
    raise ValueError(f"Geçersiz yön: {tail}")


def _rejection_region_text(stat_symbol: str, tail: str, crit_lo: float | None, crit_hi: float | None) -> str:
    if tail == "two-sided":
        return f"{stat_symbol} < {crit_lo:.4f} veya {stat_symbol} > {crit_hi:.4f}"
    if tail == "less":
        return f"{stat_symbol} < {crit_lo:.4f}"
    return f"{stat_symbol} > {crit_hi:.4f}"


def _fmt_p(p_val: float) -> str:
    """p-değerini okunabilir biçimde formatlar."""
    return f"{p_val:.4f}" if p_val >= 1e-4 else f"{p_val:.3e}"


def _format_alpha_list(alphas: list[float]) -> str:
    labels = [f"{a:.2f}".replace(".", ",") for a in alphas]
    if len(labels) == 1:
        return labels[0]
    return ", ".join(labels[:-1]) + " ve " + labels[-1]


def _skew_label_sentence(skew: float) -> str:
    if abs(skew) < 0.5:
        return "yaklaşık simetriktir"
    return "sağa çarpıktır" if skew > 0 else "sola çarpıktır"


def _skew_label(skew: float) -> str:
    if abs(skew) < 0.5:
        return "yaklaşık simetrik"
    return "sağa çarpık" if skew > 0 else "sola çarpık"


def _tail_q_word(tail: str) -> str:
    return {"two-sided": "farklı mıdır", "less": "düşük müdür", "greater": "yüksek midir"}[tail]


def _tail_pred_word(tail: str) -> str:
    return {"two-sided": "farklıdır", "less": "düşüktür", "greater": "yüksektir"}[tail]


def _effect_size_label(abs_d: float) -> str:
    if abs_d < 0.2:
        return "çok küçük etki"
    if abs_d < 0.5:
        return "küçük etki"
    if abs_d < 0.8:
        return "orta etki"
    if abs_d < 1.2:
        return "büyük etki"
    return "çok büyük etki"


def _alpha_decision_summary(p_val: float, alpha_decisions: list[dict[str, Any]]) -> str:
    """p-değeri ve α kararlarına göre dinamik özet cümlesi üretir."""
    rejected = [d["alpha"] for d in alpha_decisions if d["reject_by_p"]]
    kept = [d["alpha"] for d in alpha_decisions if not d["reject_by_p"]]
    p_txt = _fmt_p(p_val)

    if not kept:
        return (
            f"Hesaplanan p = {p_txt} değeri 0,01, 0,05 ve 0,10 anlamlılık düzeylerinin tamamından "
            "küçük olduğu için H₀ tüm α düzeylerinde reddedilir."
        )
    if not rejected:
        return (
            f"Hesaplanan p = {p_txt} değeri 0,01, 0,05 ve 0,10 anlamlılık düzeylerinin tamamından "
            "büyük veya eşit olduğu için H₀ hiçbir α düzeyinde reddedilemez."
        )

    kept_lbl = "düzeyinde" if len(kept) == 1 else "düzeylerinde"
    rej_lbl = "düzeyinde" if len(rejected) == 1 else "düzeylerinde"
    return (
        f"Hesaplanan p = {p_txt} değeri sınırda kaldığı için α = {_format_alpha_list(kept)} {kept_lbl} "
        f"H₀ reddedilemezken, α = {_format_alpha_list(rejected)} {rej_lbl} H₀ reddedilir."
    )


def _build_sensitivity_note(
    full_p: float,
    uniq_p: float,
    stats_prefix: str,
    extra_note: str = "",
) -> str:
    """n = 800 ve n = 721 benzersiz temel form kararlarını tüm α düzeylerinde karşılaştırır."""
    same_reject = [a for a in ALPHA_LEVELS if full_p < a and uniq_p < a]
    same_keep = [a for a in ALPHA_LEVELS if full_p >= a and uniq_p >= a]
    to_reject = [a for a in ALPHA_LEVELS if full_p >= a and uniq_p < a]
    to_keep = [a for a in ALPHA_LEVELS if full_p < a and uniq_p >= a]

    parts: list[str] = []
    if len(same_reject) == len(ALPHA_LEVELS):
        parts.append("tüm α düzeylerinde (0,01, 0,05 ve 0,10) karar aynı (H₀ reddedilir)")
    elif len(same_keep) == len(ALPHA_LEVELS):
        parts.append("tüm α düzeylerinde (0,01, 0,05 ve 0,10) karar aynı (H₀ reddedilemez)")
    else:
        if same_keep:
            lbl = "düzeyinde" if len(same_keep) == 1 else "düzeylerinde"
            parts.append(f"α = {_format_alpha_list(same_keep)} {lbl} karar aynı (H₀ reddedilemez)")
        if same_reject:
            lbl = "düzeyinde" if len(same_reject) == 1 else "düzeylerinde"
            parts.append(f"α = {_format_alpha_list(same_reject)} {lbl} karar aynı (H₀ reddedilir)")
        if to_reject:
            lbl = "düzeyinde" if len(to_reject) == 1 else "düzeylerinde"
            parts.append(
                f"α = {_format_alpha_list(to_reject)} {lbl} karar değişir "
                "(n = 800'de H₀ reddedilemezken n = 721'de H₀ reddedilir)"
            )
        if to_keep:
            lbl = "düzeyinde" if len(to_keep) == 1 else "düzeylerinde"
            parts.append(
                f"α = {_format_alpha_list(to_keep)} {lbl} karar değişir "
                "(n = 800'de H₀ reddedilirken n = 721'de H₀ reddedilemez)"
            )

    summary = "; ".join(parts)
    if summary and not summary.startswith("α"):
        summary = summary[0].upper() + summary[1:]
    suffix = f" ({extra_note})" if extra_note else ""
    return f"{stats_prefix} → {summary}{suffix}."


def _build_alpha_decisions(
    distribution: str,
    tail: str,
    stat_val: float,
    p_val: float,
    df: float | None,
    alphas: list[float] = ALPHA_LEVELS,
) -> list[dict[str, Any]]:
    stat_symbol = "t" if distribution == "t" else "z"
    rows = []
    for alpha in alphas:
        crit_lo, crit_hi = _critical_values(distribution, tail, alpha, df)
        if tail == "two-sided":
            reject_crit = (stat_val < crit_lo) or (stat_val > crit_hi)
            crit_text = f"±{crit_hi:.4f}"
        elif tail == "less":
            reject_crit = stat_val < crit_lo
            crit_text = f"{crit_lo:.4f}"
        else:
            reject_crit = stat_val > crit_hi
            crit_text = f"{crit_hi:.4f}"

        reject_p = p_val < alpha
        assert reject_crit == reject_p, "Kritik değer ve p-değeri kararları uyuşmalıdır!"

        rows.append(
            {
                "alpha": alpha,
                "crit_lo": crit_lo,
                "crit_hi": crit_hi,
                "crit_text": crit_text,
                "region_text": _rejection_region_text(stat_symbol, tail, crit_lo, crit_hi),
                "reject_by_crit": reject_crit,
                "reject_by_p": reject_p,
                "decision": "H₀ Reddedilir" if reject_p else "H₀ Reddedilemez",
            }
        )
    return rows


# --- 5 Temel Hipotez Testi ----------------------------------------------------


def run_test_1_one_sample_t(
    df: pd.DataFrame, col: str = "HP", mu0: float = 70.0, tail: str = "two-sided"
) -> HypothesisTestResult:
    """Test 1: Tek Örneklem Ortalama t-testi (varsayılan: HP, μ₀ = 70, çift yönlü)."""
    x = df[col].to_numpy(dtype=float)
    n = len(x)
    x_bar = float(np.sum(x) / n)
    s2 = float(np.sum((x - x_bar) ** 2) / (n - 1))
    s = math.sqrt(s2)
    se = s / math.sqrt(n)
    df_val = float(n - 1)

    t_manual = (x_bar - mu0) / se
    p_manual = _p_value("t", tail, t_manual, df_val)

    lib_res = stats.ttest_1samp(x, popmean=mu0, alternative=tail)
    t_lib = float(lib_res.statistic)
    p_lib = float(lib_res.pvalue)

    st_desc = compute_manual_descriptive(df[col])
    shapiro_stat, shapiro_p = stats.shapiro(x)

    # Duyarlılık: sadece 721 benzersiz Pokémon (ilk form)
    x_uniq = df.loc[df["Is_First_Form"], col].to_numpy(dtype=float)
    u_res = stats.ttest_1samp(x_uniq, popmean=mu0, alternative=tail)

    tail_map = {
        "two-sided": ("Çift Yönlü", f"H₀: μ = {mu0:g}", f"H₁: μ ≠ {mu0:g}", "farklı"),
        "less": ("Tek Yönlü (Sol Kuyruk)", f"H₀: μ ≥ {mu0:g}", f"H₁: μ < {mu0:g}", "düşük"),
        "greater": ("Tek Yönlü (Sağ Kuyruk)", f"H₀: μ ≤ {mu0:g}", f"H₁: μ > {mu0:g}", "yüksek"),
    }
    tail_label, h0_txt, h1_txt, tail_word = tail_map[tail]
    alpha_decisions = _build_alpha_decisions("t", tail, t_manual, p_manual, df_val)
    ci95_lo = float(x_bar - stats.t.ppf(0.975, df_val) * se)
    ci95_hi = float(x_bar + stats.t.ppf(0.975, df_val) * se)
    skew_txt = _skew_label_sentence(st_desc["skewness"])
    p_u = float(u_res.pvalue)
    t_u = float(u_res.statistic)

    is_default_hp = col == "HP" and abs(mu0 - 70.0) < 1e-9 and tail == "two-sided"
    domain_note = (
        " (Medyan 65 iken Chansey = 250 ve Blissey = 255 gibi uç değerler ortalamayı 70 civarına çekmektedir.)"
        if is_default_hp
        else ""
    )
    rejected_cnt = sum(1 for d in alpha_decisions if d["reject_by_p"])
    if rejected_cnt == len(alpha_decisions):
        conclusion_txt = (
            f"Mevcut veri, Pokémon'ların ortalama {col} değerinin {mu0:g} değerinden anlamlı biçimde {tail_word} "
            f"olduğuna dair güçlü kanıt sunmaktadır.{domain_note}"
        )
    elif rejected_cnt == 0:
        conclusion_txt = (
            f"Mevcut veri, Pokémon'ların ortalama {col} değerinin {mu0:g} değerinden anlamlı biçimde {tail_word} "
            f"olduğuna dair yeterli kanıt sunmamaktadır.{domain_note}"
        )
    else:
        conclusion_txt = (
            f"Bu nedenle ortalama {col} değerinin {mu0:g} değerinden anlamlı biçimde {tail_word} olup olmadığı "
            f"sonucu seçilen α düzeyine göre değişmektedir.{domain_note}"
        )

    assumptions = [
        {
            "Varsayım": "Ölçüm düzeyi ve veri türü",
            "Sonuç": "Sağlandı",
            "Açıklama": f"{col} sürekli/oran ölçekli nicel değişkendir (eksik gözlem yok, n = {n}).",
        },
        {
            "Varsayım": "Rastgelelik ve bağımsızlık",
            "Sonuç": "Kısmen (Notlandı)",
            "Açıklama": (
                "800 satırın 721'i benzersiz Pokédex numarasıdır; 79 satır Mega/alternatif formdur. "
                "Sonuç duyarlılığı ayrıca 721 benzersiz form üzerinde doğrulanmıştır."
            ),
        },
        {
            "Varsayım": "Normallik / Merkezi Limit Teoremi",
            "Sonuç": "CLT ile Sağlandı",
            "Açıklama": (
                f"Ham dağılım {skew_txt} (çarpıklık = {st_desc['skewness']:.3f}, "
                f"{st_desc['outlier_count']} aykırı değer, Shapiro-Wilk W = {shapiro_stat:.4f}, p = {shapiro_p:.2e}). "
                f"Ancak örneklem çok büyük olduğundan (n = {n} ≫ 30) Merkezi Limit Teoremi gereği "
                "örneklem ortalamasının dağılımı yaklaşık normaldir."
            ),
        },
        {
            "Varsayım": "Kitle standart sapmasının (σ) bilinmemesi",
            "Sonuç": "t-testi Gerekli",
            "Açıklama": "σ bilinmediğinden örneklem standart sapması s kullanılır ve dağılım t(df = n - 1) olur.",
        },
    ]

    result = HypothesisTestResult(
        test_id="T1",
        short_name="Tek Örneklem t-Testi",
        title=f"Pokémon Ortalama {col} Değeri vs. μ₀ = {mu0:g}",
        distribution="t",
        tail=tail,
        tail_label=tail_label,
        research_question=f"Pokémon veri setindeki ortalama {col} değeri {mu0:g} değerinden anlamlı biçimde {_tail_q_word(tail)}?",
        h0=h0_txt,
        h1=h1_txt,
        formula_latex=r"t = \frac{\bar{x} - \mu_0}{s / \sqrt{n}}, \quad df = n - 1",
        justification=(
            f"Tek bir nicel değişkenin ({col}) ortalaması sabit bir referans değerle (μ₀ = {mu0:g}) "
            "karşılaştırılmaktadır. Kitle standart sapması (σ) bilinmediğinden z-testi yerine tek örneklem t-testi seçilmiştir."
        ),
        assumptions=assumptions,
        summary_stats={
            "n": n,
            "x_bar": x_bar,
            "mu0": mu0,
            "s2": s2,
            "s": s,
            "se": se,
            "df": int(df_val),
            "skewness": st_desc["skewness"],
            "outlier_count": st_desc["outlier_count"],
            "shapiro_w": float(shapiro_stat),
            "shapiro_p": float(shapiro_p),
            "ci95_lo": ci95_lo,
            "ci95_hi": ci95_hi,
        },
        test_stat_manual=t_manual,
        p_value_manual=p_manual,
        df=df_val,
        test_stat_lib=t_lib,
        p_value_lib=p_lib,
        lib_name="scipy.stats.ttest_1samp",
        lib_note="Varsayılan df = n - 1 ve ddof = 1 ile elle formüle birebir eşdeğerdir.",
        alpha_decisions=alpha_decisions,
        general_interpretation=(
            f"Örneklem ortalama {col} değeri x̄ = {x_bar:.3f} (s = {s:.3f}, SE = {se:.4f}) olarak hesaplanmıştır. "
            f"Referans μ₀ = {mu0:g} değerine olan fark {x_bar - mu0:+.3f} birimdir "
            f"(%95 GA: [{ci95_lo:.2f}, {ci95_hi:.2f}]). "
            f"{_alpha_decision_summary(p_manual, alpha_decisions)} {conclusion_txt}"
        ),
        sensitivity_note=_build_sensitivity_note(
            full_p=p_manual,
            uniq_p=p_u,
            stats_prefix=(
                f"Duyarlılık kontrolü (n = {len(x_uniq)} benzersiz temel form): "
                f"x̄ = {x_uniq.mean():.3f}, t = {t_u:.4f}, p = {_fmt_p(p_u)}"
            ),
        ),
    )
    for row in result.alpha_decisions:
        a = row["alpha"]
        if row["reject_by_p"]:
            result.interpretation_by_alpha[a] = (
                f"α = {a:.2f} düzeyinde p = {_fmt_p(p_manual)} < {a:.2f} olduğundan H₀ reddedilir; "
                f"ortalama {col} değerinin {mu0:g} değerinden anlamlı biçimde {tail_word} olduğuna dair yeterli kanıt vardır."
            )
        else:
            result.interpretation_by_alpha[a] = (
                f"α = {a:.2f} düzeyinde p = {_fmt_p(p_manual)} ≥ {a:.2f} olduğundan H₀ reddedilemez; "
                f"bu düzeyde ortalama {col} değerinin {mu0:g} değerinden anlamlı biçimde {tail_word} olduğu söylenemez."
            )
    return result


def run_test_2_one_prop_z(
    df: pd.DataFrame, col: str = "Legendary", p0: float = 0.10, tail: str = "less"
) -> HypothesisTestResult:
    """Test 2: Tek Örneklem Oran z-testi (varsayılan: Legendary, p₀ = 0.10, sol kuyruk)."""
    n = len(df)
    x = int(df[col].sum())
    p_hat = x / n
    se0 = math.sqrt(p0 * (1.0 - p0) / n)
    z_manual = (p_hat - p0) / se0
    p_manual = _p_value("z", tail, z_manual, None)

    alt_map = {"two-sided": "two-sided", "less": "smaller", "greater": "larger"}
    # DİKKAT: Ders formülünde payda p0*(1-p0)/n olduğu için prop_var=p0 verilir!
    z_lib, p_lib = proportions_ztest(count=x, nobs=n, value=p0, alternative=alt_map[tail], prop_var=p0)
    z_lib, p_lib = float(z_lib), float(p_lib)

    # Varsayılan prop_var=False farkını da göstermek için kaydet
    z_lib_default, p_lib_default = proportions_ztest(count=x, nobs=n, value=p0, alternative=alt_map[tail])

    # Duyarlılık: 721 benzersiz form
    df_uniq = df.loc[df["Is_First_Form"]]
    n_u = len(df_uniq)
    x_u = int(df_uniq[col].sum())
    z_u, p_u = proportions_ztest(count=x_u, nobs=n_u, value=p0, alternative=alt_map[tail], prop_var=p0)

    prop_meta = {
        "Legendary": ("Efsanevi Pokémon", "efsanevi (Legendary)", "efsanevi", "Efsanevi (1)", "Normal (0)"),
        "Has_Type2": ("Çift Tipli Pokémon", "çift tipli (Type 2 dolu)", "çift tipli", "Çift Tipli (1)", "Tek Tipli (0)"),
    }
    disp_title, desc_noun, short_noun, pos_lbl, neg_lbl = prop_meta.get(
        col, (f"{col}", col, col, f"{col} (1)", "Diğer (0)")
    )

    tail_map = {
        "two-sided": ("Çift Yönlü", f"H₀: p = {p0:.2f}", f"H₁: p ≠ {p0:.2f}", "≠", "farklı"),
        "less": ("Tek Yönlü (Sol Kuyruk)", f"H₀: p ≥ {p0:.2f}", f"H₁: p < {p0:.2f}", "<", "düşük"),
        "greater": ("Tek Yönlü (Sağ Kuyruk)", f"H₀: p ≤ {p0:.2f}", f"H₁: p > {p0:.2f}", ">", "yüksek"),
    }
    tail_label, h0_txt, h1_txt, op_sym, tail_word = tail_map[tail]
    alpha_decisions = _build_alpha_decisions("z", tail, z_manual, p_manual, None)
    np0 = n * p0
    nq0 = n * (1.0 - p0)
    norm_ok = np0 >= 5 and nq0 >= 5
    p_u_val = float(p_u)
    z_u_val = float(z_u)

    norm_note = (
        f"n·p₀ = {n} × {p0:.2f} = {np0:.1f} ≥ 5 ve n·(1-p₀) = {n} × {1-p0:.2f} = {nq0:.1f} ≥ 5. "
        + ("(Daha sıkı ≥ 10 kuralı da sağlanır.)" if (np0 >= 10 and nq0 >= 10) else "(≥ 5 koşulu sağlanıyor.)")
        if norm_ok
        else f"n·p₀ = {np0:.1f} veya n·(1-p₀) = {nq0:.1f} değeri 5'in altındadır; normal yaklaşım zayıflar."
    )

    assumptions = [
        {
            "Varsayım": "İki sonuçlu (Bernoulli) değişken",
            "Sonuç": "Sağlandı",
            "Açıklama": f"Her Pokémon ya {pos_lbl} ya da {neg_lbl} sınıfındadır.",
        },
        {
            "Varsayım": "Normal yaklaşım koşulu (n·p₀ ≥ 5 ve n·(1-p₀) ≥ 5)",
            "Sonuç": "Sağlandı" if norm_ok else "Kısmen (Dikkat)",
            "Açıklama": norm_note,
        },
        {
            "Varsayım": "Gözlemlerin bağımsızlığı",
            "Sonuç": "Kısmen (Notlandı)",
            "Açıklama": (
                "Alternatif formlar (Mega Mewtwo X/Y, Deoxys formları vb.) aynı Pokédex ID'sine sahiptir. "
                "Duyarlılık kontrolü 721 benzersiz temel form üzerinde de ayrıca verilmiştir."
            ),
        },
    ]

    extra_sens = (
        "bazı efsanevilerin birden fazla formu çıkarılınca kanıt güçlenir"
        if col == "Legendary"
        else "alternatif formlar çıkarılınca oran yeniden hesaplanmıştır"
    )
    mixed_note = (
        " Bu sonuç, anlamlılık düzeyi (α) seçiminin kararı doğrudan değiştirdiğini ve daha düşük α'da Tip I hata riskinin azaldığını gösterir."
        if 0 < sum(1 for d in alpha_decisions if d["reject_by_p"]) < len(alpha_decisions)
        else ""
    )

    result = HypothesisTestResult(
        test_id="T2",
        short_name="Tek Örneklem Oran z-Testi",
        title=f"{disp_title} Oranı {op_sym} %{p0*100:g} Testi",
        distribution="z",
        tail=tail,
        tail_label=tail_label,
        research_question=f"Veri setindeki {desc_noun} Pokémon oranı %{p0*100:g} değerinden anlamlı biçimde {_tail_q_word(tail)}?",
        h0=h0_txt,
        h1=h1_txt,
        formula_latex=r"z = \frac{\hat{p} - p_0}{\sqrt{\dfrac{p_0 (1 - p_0)}{n}}}",
        justification=(
            f"Tek bir kategorik (ikili) değişkenin kitle oranı belirli bir eşik değerle (p₀ = {p0:.2f}) "
            f"karşılaştırılmaktadır ve {tail_label.lower()} hipotez ('%{p0*100:g} değerinden {tail_word}') sınanmaktadır. "
            "Normal yaklaşım koşulu altında Binom dağılımına normal yaklaşım ile tek örneklem oran z-testi uygulanır."
        ),
        assumptions=assumptions,
        summary_stats={
            "n": n,
            "x": x,
            "p_hat": p_hat,
            "p0": p0,
            "se0": se0,
            "np0": np0,
            "nq0": nq0,
            "z_lib_default": float(z_lib_default),
            "p_lib_default": float(p_lib_default),
        },
        test_stat_manual=z_manual,
        p_value_manual=p_manual,
        df=None,
        test_stat_lib=z_lib,
        p_value_lib=p_lib,
        lib_name="statsmodels...proportions_ztest (prop_var=p₀)",
        lib_note=(
            f"Dikkat (PDF Bölüm 12): proportions_ztest varsayılan prop_var=False kullandığında "
            f"paydada p̂(1-p̂)/n alır ve z = {z_lib_default:.4f}, p = {p_lib_default:.4f} verir. "
            f"Ders formülüne uymak için prop_var={p0:.2f} ayarlanarak birebir eşleşme sağlanmıştır."
        ),
        alpha_decisions=alpha_decisions,
        general_interpretation=(
            f"{n} Pokémon'un {x} tanesi {short_noun} sınıfındadır (p̂ = {p_hat:.5f}, yani %{p_hat*100:.3f}). "
            f"{tail_label} test sonucunda z = {z_manual:.4f} ve p = {_fmt_p(p_manual)} bulunmuştur. "
            f"{_alpha_decision_summary(p_manual, alpha_decisions)}{mixed_note}"
        ),
        sensitivity_note=_build_sensitivity_note(
            full_p=p_manual,
            uniq_p=p_u_val,
            stats_prefix=(
                f"Duyarlılık kontrolü (n = {n_u} benzersiz temel form): "
                f"{x_u}/{n_u} = %{x_u/n_u*100:.2f}, z = {z_u_val:.4f}, p = {_fmt_p(p_u_val)}"
            ),
            extra_note=extra_sens,
        ),
    )
    for row in result.alpha_decisions:
        a = row["alpha"]
        if row["reject_by_p"]:
            result.interpretation_by_alpha[a] = (
                f"α = {a:.2f} düzeyinde p = {_fmt_p(p_manual)} < {a:.2f} olduğu için H₀ reddedilir; "
                f"{short_noun} oranının %{p0*100:g} değerinden anlamlı biçimde {tail_word} olduğuna dair yeterli kanıt vardır."
            )
        else:
            result.interpretation_by_alpha[a] = (
                f"α = {a:.2f} düzeyinde p = {_fmt_p(p_manual)} ≥ {a:.2f} olduğu için H₀ reddedilemez; "
                f"bu katılık düzeyinde {short_noun} oranının %{p0*100:g} değerinden {tail_word} olduğu kanıtlanamamıştır."
            )
    return result


def run_test_3_indep_two_sample_t(
    df: pd.DataFrame,
    group_col: str = "Legendary",
    g1_val: Any = True,
    g2_val: Any = False,
    g1_label: str = "Efsanevi",
    g2_label: str = "Normal",
    value_col: str = "Total",
    tail: str = "greater",
    welch: bool = True,
) -> HypothesisTestResult:
    """Test 3: Bağımsız İki Örneklem Ortalama t-testi (varsayılan: Welch, Legendary > Normal, Total)."""
    x1 = df.loc[df[group_col] == g1_val, value_col].to_numpy(dtype=float)
    x2 = df.loc[df[group_col] == g2_val, value_col].to_numpy(dtype=float)
    n1, n2 = len(x1), len(x2)
    m1, m2 = float(np.sum(x1) / n1), float(np.sum(x2) / n2)
    v1 = float(np.sum((x1 - m1) ** 2) / (n1 - 1))
    v2 = float(np.sum((x2 - m2) ** 2) / (n2 - 1))
    s1, s2 = math.sqrt(v1), math.sqrt(v2)

    # Levene varyans homojenliği testi
    lev_stat, lev_p = stats.levene(x1, x2)
    var_ratio = max(v1, v2) / min(v1, v2)

    if welch:
        se = math.sqrt(v1 / n1 + v2 / n2)
        t_manual = (m1 - m2) / se
        num = (v1 / n1 + v2 / n2) ** 2
        den = ((v1 / n1) ** 2) / (n1 - 1) + ((v2 / n2) ** 2) / (n2 - 1)
        df_val = float(num / den)
        formula = (
            r"t = \frac{\bar{x}_1 - \bar{x}_2}{\sqrt{\dfrac{s_1^2}{n_1} + \dfrac{s_2^2}{n_2}}}, \quad "
            r"df = \frac{(s_1^2/n_1 + s_2^2/n_2)^2}{\frac{(s_1^2/n_1)^2}{n_1-1} + \frac{(s_2^2/n_2)^2}{n_2-1}}"
        )
        lib_note = "Varyanslar homojen olmadığından scipy.stats.ttest_ind(..., equal_var=False) (Welch) ile doğrulanmıştır."
    else:
        sp2 = ((n1 - 1) * v1 + (n2 - 1) * v2) / (n1 + n2 - 2)
        se = math.sqrt(sp2 * (1.0 / n1 + 1.0 / n2))
        t_manual = (m1 - m2) / se
        df_val = float(n1 + n2 - 2)
        formula = (
            r"t = \frac{\bar{x}_1 - \bar{x}_2}{s_p \sqrt{\frac{1}{n_1} + \frac{1}{n_2}}}, \quad "
            r"s_p^2 = \frac{(n_1-1)s_1^2 + (n_2-1)s_2^2}{n_1+n_2-2}"
        )
        lib_note = "Eşit varyans varsayımıyla scipy.stats.ttest_ind(..., equal_var=True) (Student) ile doğrulanmıştır."

    p_manual = _p_value("t", tail, t_manual, df_val)
    lib_res = stats.ttest_ind(x1, x2, equal_var=not welch, alternative=tail)
    t_lib, p_lib = float(lib_res.statistic), float(lib_res.pvalue)

    # Karşılaştırma için alternatif (Student / Welch) sonucunu da tut
    alt_res = stats.ttest_ind(x1, x2, equal_var=welch, alternative=tail)
    student_res = stats.ttest_ind(x1, x2, equal_var=True, alternative=tail)

    # Etki büyüklüğü (Cohen's d — pooled sd ile)
    sp_effect = math.sqrt(((n1 - 1) * v1 + (n2 - 1) * v2) / (n1 + n2 - 2))
    cohens_d = (m1 - m2) / sp_effect

    # Duyarlılık: 721 benzersiz form
    df_u = df.loc[df["Is_First_Form"]]
    u1 = df_u.loc[df_u[group_col] == g1_val, value_col].to_numpy(dtype=float)
    u2 = df_u.loc[df_u[group_col] == g2_val, value_col].to_numpy(dtype=float)
    u_res = stats.ttest_ind(u1, u2, equal_var=not welch, alternative=tail)

    tail_map = {
        "two-sided": ("Çift Yönlü", "H₀: μ₁ = μ₂", "H₁: μ₁ ≠ μ₂", "farklı"),
        "less": ("Tek Yönlü (Sol Kuyruk)", "H₀: μ₁ ≥ μ₂", "H₁: μ₁ < μ₂", "düşük"),
        "greater": ("Tek Yönlü (Sağ Kuyruk)", "H₀: μ₁ ≤ μ₂", "H₁: μ₁ > μ₂", "yüksek"),
    }
    tail_label, h0_txt, h1_txt, tail_word = tail_map[tail]
    alpha_decisions = _build_alpha_decisions("t", tail, t_manual, p_manual, df_val)
    method_tag = "Welch" if welch else "Student"
    lev_p_val = float(lev_p)
    p_u_val = float(u_res.pvalue)
    t_u_val = float(u_res.statistic)

    if lev_p_val < 0.05:
        lev_status = "Sağlanmadı → Welch Seçildi" if welch else "Sağlanmadı (Student seçili)"
        lev_action = (
            "Varyanslar anlamlı biçimde farklı olduğundan Welch t-testi (equal_var=False) tercih edilmiştir."
            if welch
            else "Varyanslar anlamlı biçimde farklı çıkmıştır; Welch (equal_var=False) seçeneği daha uygundur."
        )
        just_var_note = (
            f"Levene testi varyansların eşit olmadığını gösterdiği için (p = {_fmt_p(lev_p_val)}, varyans oranı ≈ {var_ratio:.2f}) "
            + (
                "serbestlik derecesi Welch-Satterthwaite formülüyle düzeltilen Welch bağımsız iki örneklem t-testi uygulanmıştır."
                if welch
                else "eşit varyanslı Student t-testi yerine Welch seçeneğinin dikkate alınması önerilir."
            )
        )
    else:
        lev_status = "Sağlandı"
        lev_action = (
            "Varyans homojenliği sağlansa da Welch t-testi (equal_var=False) sağlam bir alternatif olarak kullanılmıştır."
            if welch
            else "Varyans homojenliği sağlandığından Student t-testi (equal_var=True) uygundur."
        )
        just_var_note = (
            f"Levene testi varyansların eşit olduğunu desteklemektedir (p = {_fmt_p(lev_p_val)}, varyans oranı ≈ {var_ratio:.2f}); "
            f"bu hesaplamada {method_tag} bağımsız iki örneklem t-testi uygulanmıştır."
        )

    assumptions = [
        {
            "Varsayım": "İki bağımsız grup",
            "Sonuç": "Sağlandı",
            "Açıklama": f"{g1_label} (n₁ = {n1}) ve {g2_label} (n₂ = {n2}) grupları birbirinden ayrık (ortak gözlem yok).",
        },
        {
            "Varsayım": "Normallik / Merkezi Limit Teoremi",
            "Sonuç": "CLT ile Sağlandı" if (n1 >= 30 and n2 >= 30) else "Kısmen (Küçük Grup)",
            "Açıklama": (
                f"Her iki grubun örneklem büyüklüğü 30'un üzerindedir (n₁ = {n1}, n₂ = {n2}). "
                "CLT gereği her iki örneklem ortalaması yaklaşık normal dağılır."
                if (n1 >= 30 and n2 >= 30)
                else f"Gruplardan en az biri 30'un altındadır (n₁ = {n1}, n₂ = {n2}); normallik varsayımı dikkatle incelenmelidir."
            ),
        },
        {
            "Varsayım": "Varyans homojenliği (Levene testi)",
            "Sonuç": lev_status,
            "Açıklama": (
                f"s₁² = {v1:.2f} (s₁ = {s1:.2f}), s₂² = {v2:.2f} (s₂ = {s2:.2f}), varyans oranı = {var_ratio:.2f}. "
                f"Levene F = {float(lev_stat):.4f}, p = {lev_p_val:.4e}. {lev_action}"
            ),
        },
    ]

    if welch:
        lib_note = "scipy.stats.ttest_ind(..., equal_var=False) (Welch) ile doğrulanmıştır."
    else:
        lib_note = "scipy.stats.ttest_ind(..., equal_var=True) (Student) ile doğrulanmıştır."

    diff = m1 - m2
    is_default_leg = group_col == "Legendary" and value_col == "Total" and tail == "greater"
    domain_note = (
        " Oyun tasarımına paralel olarak efsanevi Pokémon'lar istatistiksel açıdan açıkça daha yüksek toplam güce sahiptir."
        if is_default_leg
        else ""
    )
    alt_name = "Student" if welch else "Welch"

    result = HypothesisTestResult(
        test_id="T3",
        short_name="Bağımsız İki Örneklem t-Testi",
        title=f"{g1_label} vs. {g2_label} Pokémon Ortalama {value_col} ({method_tag})",
        distribution="t",
        tail=tail,
        tail_label=tail_label,
        research_question=f"{g1_label} Pokémon'ların ortalama {value_col} değeri {g2_label} Pokémon'lardan anlamlı biçimde {_tail_q_word(tail)}?",
        h0=h0_txt,
        h1=h1_txt,
        formula_latex=formula,
        justification=(
            "Ayrık iki bağımsız grubun nicel ortalamaları karşılaştırılmaktadır ve kitle varyansları bilinmemektedir. "
            + just_var_note
        ),
        assumptions=assumptions,
        summary_stats={
            "n1": n1,
            "n2": n2,
            "m1": m1,
            "m2": m2,
            "diff": diff,
            "v1": v1,
            "v2": v2,
            "s1": s1,
            "s2": s2,
            "se": se,
            "df": df_val,
            "levene_f": float(lev_stat),
            "levene_p": lev_p_val,
            "var_ratio": var_ratio,
            "cohens_d": cohens_d,
            "student_t": float(student_res.statistic),
            "student_p": float(student_res.pvalue),
        },
        test_stat_manual=t_manual,
        p_value_manual=p_manual,
        df=df_val,
        test_stat_lib=t_lib,
        p_value_lib=p_lib,
        lib_name="scipy.stats.ttest_ind (equal_var=False)" if welch else "scipy.stats.ttest_ind (equal_var=True)",
        lib_note=lib_note,
        alpha_decisions=alpha_decisions,
        general_interpretation=(
            f"{g1_label} grubun ortalama {value_col} değeri x̄₁ = {m1:.2f} (s₁ = {s1:.2f}), "
            f"{g2_label} grubun ortalaması x̄₂ = {m2:.2f} (s₂ = {s2:.2f}) olup fark {diff:+.2f} puandır "
            f"(Cohen's d = {cohens_d:.2f}, {_effect_size_label(abs(cohens_d))}). "
            f"Test istatistiği t = {t_manual:.4f} (df = {df_val:.2f}) ve p = {_fmt_p(p_manual)} bulunmuştur. "
            f"{_alpha_decision_summary(p_manual, alpha_decisions)}{domain_note} "
            f"(Karşılaştırma için {alt_name} t = {float(alt_res.statistic):.4f}, p = {_fmt_p(float(alt_res.pvalue))}.)"
        ),
        sensitivity_note=_build_sensitivity_note(
            full_p=p_manual,
            uniq_p=p_u_val,
            stats_prefix=(
                f"Duyarlılık kontrolü (n = {len(u1) + len(u2)} benzersiz temel form, {len(u1)} vs {len(u2)}): "
                f"x̄₁ = {u1.mean():.2f}, x̄₂ = {u2.mean():.2f}, t = {t_u_val:.4f}, p = {_fmt_p(p_u_val)}"
            ),
        ),
    )
    for row in result.alpha_decisions:
        a = row["alpha"]
        if row["reject_by_p"]:
            result.interpretation_by_alpha[a] = (
                f"α = {a:.2f} düzeyinde p = {_fmt_p(p_manual)} < {a:.2f} olduğundan H₀ reddedilir; "
                f"{g1_label} grubun ortalama {value_col} değeri {g2_label} gruptan anlamlı biçimde {_tail_pred_word(tail)}."
            )
        else:
            result.interpretation_by_alpha[a] = (
                f"α = {a:.2f} düzeyinde p = {_fmt_p(p_manual)} ≥ {a:.2f} olduğundan H₀ reddedilemez; "
                f"{g1_label} grubun ortalama {value_col} değerinin {g2_label} gruptan anlamlı biçimde {tail_word} olduğuna yeterli kanıt yoktur."
            )
    return result


def run_test_4_paired_t(
    df: pd.DataFrame, col1: str = "Defense", col2: str = "Sp. Def", tail: str = "two-sided"
) -> HypothesisTestResult:
    """Test 4: Bağımlı İki Örneklem Ortalama t-testi (varsayılan: Defense vs Sp. Def, çift yönlü)."""
    x1 = df[col1].to_numpy(dtype=float)
    x2 = df[col2].to_numpy(dtype=float)
    d = x1 - x2
    n = len(d)
    d_bar = float(np.sum(d) / n)
    s_d2 = float(np.sum((d - d_bar) ** 2) / (n - 1))
    s_d = math.sqrt(s_d2)
    se_d = s_d / math.sqrt(n)
    df_val = float(n - 1)

    t_manual = d_bar / se_d
    p_manual = _p_value("t", tail, t_manual, df_val)

    lib_res = stats.ttest_rel(x1, x2, alternative=tail)
    t_lib, p_lib = float(lib_res.statistic), float(lib_res.pvalue)

    d_desc = compute_manual_descriptive(pd.Series(d))
    shapiro_w, shapiro_p = stats.shapiro(d)
    corr_r = float(np.corrcoef(x1, x2)[0, 1])

    # Duyarlılık: 721 benzersiz temel form
    df_u = df.loc[df["Is_First_Form"]]
    u_res = stats.ttest_rel(df_u[col1].to_numpy(dtype=float), df_u[col2].to_numpy(dtype=float), alternative=tail)

    tail_map = {
        "two-sided": ("Çift Yönlü", "H₀: μ_d = 0", "H₁: μ_d ≠ 0", "farklı"),
        "less": ("Tek Yönlü (Sol Kuyruk)", "H₀: μ_d ≥ 0", "H₁: μ_d < 0", "düşük"),
        "greater": ("Tek Yönlü (Sağ Kuyruk)", "H₀: μ_d ≤ 0", "H₁: μ_d > 0", "yüksek"),
    }
    tail_label, h0_txt, h1_txt, tail_word = tail_map[tail]
    alpha_decisions = _build_alpha_decisions("t", tail, t_manual, p_manual, df_val)
    ci95_lo = float(d_bar - stats.t.ppf(0.975, df_val) * se_d)
    ci95_hi = float(d_bar + stats.t.ppf(0.975, df_val) * se_d)
    cohens_d = d_bar / s_d
    corr_strength = "güçlü" if abs(corr_r) >= 0.5 else ("orta" if abs(corr_r) >= 0.2 else "zayıf")
    corr_dir = "pozitif" if corr_r >= 0 else "negatif"
    d_skew_txt = _skew_label(d_desc["skewness"])
    p_u_val = float(u_res.pvalue)
    t_u_val = float(u_res.statistic)

    c1_lbl = f"fiziksel savunma ({col1})" if col1 == "Defense" else (f"özel savunma ({col1})" if col1 == "Sp. Def" else col1)
    c2_lbl = f"fiziksel savunma ({col2})" if col2 == "Defense" else (f"özel savunma ({col2})" if col2 == "Sp. Def" else col2)
    rq_txt = (
        f"Aynı Pokémon'un {c1_lbl} ile {c2_lbl} değerleri arasında anlamlı bir ortalama fark var mıdır?"
        if tail == "two-sided"
        else f"Aynı Pokémon'un {c1_lbl} değeri {c2_lbl} değerinden anlamlı biçimde {_tail_q_word(tail)}?"
    )

    assumptions = [
        {
            "Varsayım": "Eşleştirilmiş (bağımlı) ölçümler ve aynı ölçek",
            "Sonuç": "Sağlandı",
            "Açıklama": (
                f"Her Pokémon için hem {col1} hem {col2} aynı birey üzerinde, aynı puan ölçeğinde "
                f"ölçülmüştür (r = {corr_r:.3f}, {corr_strength} {corr_dir} korelasyon)."
            ),
        },
        {
            "Varsayım": "Farkların (d = X₁ - X₂) normalliği / CLT",
            "Sonuç": "CLT ile Sağlandı",
            "Açıklama": (
                f"Fark serisinin çarpıklığı = {d_desc['skewness']:.3f} ({d_skew_txt}), "
                f"Shapiro-Wilk W = {shapiro_w:.4f}, p = {shapiro_p:.2e}. Ancak n = {n} ≫ 30 "
                "olduğundan CLT gereği ortalama fark d̄'nin dağılımı yaklaşık normaldir."
            ),
        },
        {
            "Varsayım": "Çiftler arası bağımsızlık",
            "Sonuç": "Kısmen (Notlandı)",
            "Açıklama": "Alternatif formlar nedeniyle 721 benzersiz temel form üzerinde duyarlılık testi de eklenmiştir.",
        },
    ]

    result = HypothesisTestResult(
        test_id="T4",
        short_name="Bağımlı İki Örneklem t-Testi",
        title=f"Aynı Pokémon'da {col1} vs. {col2} Farkı",
        distribution="t",
        tail=tail,
        tail_label=tail_label,
        research_question=rq_txt,
        h0=h0_txt,
        h1=h1_txt,
        formula_latex=r"d_i = x_{1i} - x_{2i}, \quad t = \frac{\bar{d} - 0}{s_d / \sqrt{n}}, \quad df = n - 1",
        justification=(
            f"Karşılaştırılan {col1} ve {col2} değerleri aynı {n} Pokémon üzerinden alındığı için "
            f"iki örneklem birbirine bağımlıdır (aralarında r = {corr_r:.3f} korelasyon vardır). "
            "Bağımsız t-testi bu korelasyonu yok sayıp hatalı standart hata üreteceğinden "
            "bağımlı (eşleştirilmiş) iki örneklem t-testi seçilmiştir."
        ),
        assumptions=assumptions,
        summary_stats={
            "n": n,
            "mean1": float(np.mean(x1)),
            "mean2": float(np.mean(x2)),
            "d_bar": d_bar,
            "s_d2": s_d2,
            "s_d": s_d,
            "se_d": se_d,
            "df": int(df_val),
            "corr_r": corr_r,
            "d_skew": d_desc["skewness"],
            "d_outliers": d_desc["outlier_count"],
            "shapiro_w": float(shapiro_w),
            "shapiro_p": float(shapiro_p),
            "ci95_lo": ci95_lo,
            "ci95_hi": ci95_hi,
        },
        test_stat_manual=t_manual,
        p_value_manual=p_manual,
        df=df_val,
        test_stat_lib=t_lib,
        p_value_lib=p_lib,
        lib_name="scipy.stats.ttest_rel",
        lib_note=f"d = {col1} - {col2} üzerinde tek örneklem t-testiyle matematiksel olarak özdeştir.",
        alpha_decisions=alpha_decisions,
        general_interpretation=(
            f"Ortalama {col1} = {np.mean(x1):.2f} ve ortalama {col2} = {np.mean(x2):.2f} olup "
            f"ortalama fark d̄ = {d_bar:+.3f} (s_d = {s_d:.3f}) olarak bulunmuştur "
            f"(%95 GA: [{ci95_lo:.3f}, {ci95_hi:.3f}]). "
            f"Test istatistiği t = {t_manual:.4f} ve {tail_label.lower()} p = {_fmt_p(p_manual)} değeridir. "
            f"{_alpha_decision_summary(p_manual, alpha_decisions)} "
            f"(Etki büyüklüğü: Cohen's d = {cohens_d:.3f}, {_effect_size_label(abs(cohens_d))}.)"
        ),
        sensitivity_note=_build_sensitivity_note(
            full_p=p_manual,
            uniq_p=p_u_val,
            stats_prefix=(
                f"Duyarlılık kontrolü (n = {len(df_u)} benzersiz temel form): "
                f"d̄ = {(df_u[col1] - df_u[col2]).mean():.3f}, t = {t_u_val:.4f}, p = {_fmt_p(p_u_val)}"
            ),
            extra_note="alternatif formlar çıkarılınca fark yeniden hesaplanmıştır"
            if not (col1 == "Defense" and col2 == "Sp. Def")
            else "alternatif formlar çıkarılınca fark daha da küçülür",
        ),
    )
    for row in result.alpha_decisions:
        a = row["alpha"]
        if row["reject_by_p"]:
            result.interpretation_by_alpha[a] = (
                f"α = {a:.2f} düzeyinde p = {_fmt_p(p_manual)} < {a:.2f} olduğundan H₀ reddedilir; "
                f"{col1} ve {col2} ortalamaları arasındaki fark ({tail_word}) istatistiksel olarak anlamlıdır."
            )
        else:
            result.interpretation_by_alpha[a] = (
                f"α = {a:.2f} düzeyinde p = {_fmt_p(p_manual)} ≥ {a:.2f} olduğundan H₀ reddedilemez; "
                f"{col1} ve {col2} ortalamaları arasındaki fark istatistiksel olarak anlamlı değildir."
            )
    return result


def run_test_5_two_prop_z(
    df: pd.DataFrame,
    group_col: str = "Gen_Group",
    g1_val: str = "Gen 1–3",
    g2_val: str = "Gen 4–6",
    target_col: str = "Has_Type2",
    tail: str = "two-sided",
) -> HypothesisTestResult:
    """Test 5: İki Örneklem Oran z-testi (varsayılan: Gen 1–3 vs Gen 4–6, çift tipli oranı, çift yönlü)."""
    sub1 = df.loc[df[group_col] == g1_val, target_col]
    sub2 = df.loc[df[group_col] == g2_val, target_col]
    n1, n2 = len(sub1), len(sub2)
    x1, x2 = int(sub1.sum()), int(sub2.sum())
    p1_hat, p2_hat = x1 / n1, x2 / n2

    # Birleştirilmiş (pooled) oran: H0: p1 = p2 altında ortak oran tahmini
    p_pool = (x1 + x2) / (n1 + n2)
    se_pool = math.sqrt(p_pool * (1.0 - p_pool) * (1.0 / n1 + 1.0 / n2))
    z_manual = (p1_hat - p2_hat) / se_pool
    p_manual = _p_value("z", tail, z_manual, None)

    alt_map = {"two-sided": "two-sided", "less": "smaller", "greater": "larger"}
    # prop_var=False (varsayılan) -> iki örneklemde pooled oran varyansı kullanır!
    z_lib, p_lib = proportions_ztest([x1, x2], [n1, n2], value=0.0, alternative=alt_map[tail])
    z_lib, p_lib = float(z_lib), float(p_lib)

    # Duyarlılık: 721 benzersiz form
    df_u = df.loc[df["Is_First_Form"]]
    u1 = df_u.loc[df_u[group_col] == g1_val, target_col]
    u2 = df_u.loc[df_u[group_col] == g2_val, target_col]
    z_u, p_u = proportions_ztest([int(u1.sum()), int(u2.sum())], [len(u1), len(u2)], value=0.0, alternative=alt_map[tail])

    target_meta = {
        "Has_Type2": ("Çift Tipli Pokémon Oranı", "çift tipli (Type 2 dolu)", "çift tipli", "Çift Tipli", "Tek Tipli"),
        "Legendary": ("Efsanevi Pokémon Oranı", "efsanevi (Legendary)", "efsanevi", "Efsanevi", "Normal"),
    }
    t_title, t_desc, t_short, t_pos, t_neg = target_meta.get(
        target_col, (f"{target_col} Oranı", target_col, target_col, f"{target_col} (1)", "Diğer (0)")
    )

    tail_map = {
        "two-sided": ("Çift Yönlü", "H₀: p₁ = p₂", "H₁: p₁ ≠ p₂", "farklı"),
        "less": ("Tek Yönlü (Sol Kuyruk)", "H₀: p₁ ≥ p₂", "H₁: p₁ < p₂", "düşük"),
        "greater": ("Tek Yönlü (Sağ Kuyruk)", "H₀: p₁ ≤ p₂", "H₁: p₁ > p₂", "yüksek"),
    }
    tail_label, h0_txt, h1_txt, tail_word = tail_map[tail]
    alpha_decisions = _build_alpha_decisions("z", tail, z_manual, p_manual, None)
    min_exp = min(n1 * p_pool, n1 * (1 - p_pool), n2 * p_pool, n2 * (1 - p_pool))
    exp_ok = min_exp >= 5
    p_u_val = float(p_u)
    z_u_val = float(z_u)

    grp_prefix = (
        f"İlk üç nesil ({g1_val}) ile son üç nesil ({g2_val})"
        if group_col == "Gen_Group"
        else f"{g1_val} ile {g2_val}"
    )

    assumptions = [
        {
            "Varsayım": "İki bağımsız grup ve ikili sonuç",
            "Sonuç": "Sağlandı",
            "Açıklama": (
                f"{g1_val} (n₁ = {n1}) ve {g2_val} (n₂ = {n2}) ayrık gruplardır; "
                f"sonuç '{t_pos}' (1) / '{t_neg}' (0) şeklindedir."
            ),
        },
        {
            "Varsayım": "Birleştirilmiş normal yaklaşım (beklenen frekanslar ≥ 5)",
            "Sonuç": "Sağlandı" if exp_ok else "Kısmen (Dikkat)",
            "Açıklama": (
                f"n₁·p̂_p = {n1*p_pool:.1f}, n₁·(1-p̂_p) = {n1*(1-p_pool):.1f}, "
                f"n₂·p̂_p = {n2*p_pool:.1f}, n₂·(1-p̂_p) = {n2*(1-p_pool):.1f}."
                + (" Dördü de 5'ten büyüktür." if exp_ok else " En az biri 5'in altındadır; normal yaklaşım zayıflar.")
            ),
        },
        {
            "Varsayım": "Gözlem bağımsızlığı",
            "Sonuç": "Kısmen (Notlandı)",
            "Açıklama": "Aynı Pokémon'un Mega/alternatif formları aynı nesilde yer alır; 721 benzersiz form kontrolü eklenmiştir.",
        },
    ]

    rejected_cnt = sum(1 for d in alpha_decisions if d["reject_by_p"])
    if rejected_cnt == len(alpha_decisions):
        conclusion_txt = (
            f"Dolayısıyla {g1_val} grubunun {t_short} oranı {g2_val} grubundan anlamlı biçimde {_tail_pred_word(tail)}."
        )
    elif rejected_cnt == 0:
        conclusion_txt = (
            f"Dolayısıyla {g1_val} ile {g2_val} grupları arasında {t_short} oranının {tail_word} olduğuna dair yeterli kanıt bulunmamaktadır."
        )
    else:
        conclusion_txt = (
            f"Dolayısıyla {t_short} oranının {tail_word} olduğu sonucu seçilen α düzeyine göre değişmektedir."
        )

    result = HypothesisTestResult(
        test_id="T5",
        short_name="İki Örneklem Oran z-Testi",
        title=f"{g1_val} vs. {g2_val} {t_title}",
        distribution="z",
        tail=tail,
        tail_label=tail_label,
        research_question=f"{grp_prefix} arasında {t_desc} Pokémon oranı anlamlı biçimde {_tail_q_word(tail)}?",
        h0=h0_txt,
        h1=h1_txt,
        formula_latex=r"z = \frac{\hat{p}_1 - \hat{p}_2}{\sqrt{\hat{p}_p(1-\hat{p}_p)\left(\frac{1}{n_1}+\frac{1}{n_2}\right)}}, \quad \hat{p}_p = \frac{x_1+x_2}{n_1+n_2}",
        justification=(
            f"Birbirinden bağımsız iki grubun ikili bir özellik ('{t_short} olma') bakımından "
            "oranları karşılaştırılmaktadır. H₀: p₁ = p₂ altında ortak birleştirilmiş oran (p̂_p) "
            "kullanılarak büyük örneklem normal yaklaşımıyla iki örneklem oran z-testi uygulanır."
        ),
        assumptions=assumptions,
        summary_stats={
            "n1": n1,
            "n2": n2,
            "x1": x1,
            "x2": x2,
            "p1_hat": p1_hat,
            "p2_hat": p2_hat,
            "diff": p1_hat - p2_hat,
            "p_pool": p_pool,
            "se_pool": se_pool,
        },
        test_stat_manual=z_manual,
        p_value_manual=p_manual,
        df=None,
        test_stat_lib=z_lib,
        p_value_lib=p_lib,
        lib_name="statsmodels...proportions_ztest (pooled)",
        lib_note="İki örneklemde prop_var=False (varsayılan) birleştirilmiş p̂_p varyansını kullanır ve elle formülle birebir örtüşür.",
        alpha_decisions=alpha_decisions,
        general_interpretation=(
            f"{g1_val} Pokémon'larında {t_short} oranı %{p1_hat*100:.2f} ({x1}/{n1}), "
            f"{g2_val} Pokémon'larında ise %{p2_hat*100:.2f} ({x2}/{n2}) "
            f"(fark = {(p1_hat - p2_hat)*100:+.2f} yüzde puan). "
            f"Test istatistiği z = {z_manual:.4f} ve {tail_label.lower()} p = {_fmt_p(p_manual)} çıkmıştır. "
            f"{_alpha_decision_summary(p_manual, alpha_decisions)} {conclusion_txt}"
        ),
        sensitivity_note=_build_sensitivity_note(
            full_p=p_manual,
            uniq_p=p_u_val,
            stats_prefix=(
                f"Duyarlılık kontrolü (n = {len(u1) + len(u2)} benzersiz temel form): "
                f"{int(u1.sum())}/{len(u1)} (%{u1.mean()*100:.2f}) vs {int(u2.sum())}/{len(u2)} (%{u2.mean()*100:.2f}), "
                f"z = {z_u_val:.4f}, p = {_fmt_p(p_u_val)}"
            ),
        ),
    )
    for row in result.alpha_decisions:
        a = row["alpha"]
        if row["reject_by_p"]:
            result.interpretation_by_alpha[a] = (
                f"α = {a:.2f} düzeyinde p = {_fmt_p(p_manual)} < {a:.2f} olduğundan H₀ reddedilir; "
                f"{g1_val} ve {g2_val} {t_short} oranları arasındaki fark ({tail_word}) anlamlıdır."
            )
        else:
            result.interpretation_by_alpha[a] = (
                f"α = {a:.2f} düzeyinde p = {_fmt_p(p_manual)} ≥ {a:.2f} olduğundan H₀ reddedilemez; "
                f"{g1_val} ve {g2_val} {t_short} oranları arasında bu düzeyde anlamlı fark yoktur."
            )
    return result


def run_all_tests(df: pd.DataFrame) -> list[HypothesisTestResult]:
    """Projenin 5 temel hipotez testini sırayla çalıştırıp liste olarak döndürür."""
    return [
        run_test_1_one_sample_t(df),
        run_test_2_one_prop_z(df),
        run_test_3_indep_two_sample_t(df),
        run_test_4_paired_t(df),
        run_test_5_two_prop_z(df),
    ]


def build_comparative_table(results: list[HypothesisTestResult]) -> pd.DataFrame:
    """Tüm testler için elle/kütüphane doğrulaması ve α=0.01/0.05/0.10 karar tablosunu döndürür."""
    rows = []
    for r in results:
        d_map = {d["alpha"]: d["decision"] for d in r.alpha_decisions}
        rows.append(
            {
                "ID": r.test_id,
                "Test": r.short_name,
                "Yön": r.tail_label,
                "Test İst. (Elle)": round(r.test_stat_manual, 4),
                "Test İst. (Küt.)": round(r.test_stat_lib, 4),
                "|Δ İst.|": f"{abs(r.test_stat_manual - r.test_stat_lib):.2e}",
                "p-değeri": f"{r.p_value_manual:.4f}" if r.p_value_manual >= 1e-4 else f"{r.p_value_manual:.2e}",
                "α = 0,01": d_map[0.01],
                "α = 0,05": d_map[0.05],
                "α = 0,10": d_map[0.10],
            }
        )
    return pd.DataFrame(rows)


if __name__ == "__main__":
    pokemon_df = load_data()
    print("=== DOĞRULAMA: BETİMSEL İSTATİSTİKLER ===")
    print(verify_descriptive_against_pandas(pokemon_df).to_string(index=False))
    print("\n=== DOĞRULAMA: 5 HİPOTEZ TESTİ ===")
    all_res = run_all_tests(pokemon_df)
    print(build_comparative_table(all_res).to_string(index=False))
