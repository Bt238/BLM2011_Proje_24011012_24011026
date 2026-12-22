"""
BLM2011 Projesi Görselleştirme Modülü (matplotlib / seaborn).
Tüm grafikler Türkçe etiketli, yüksek okunaklılıkta ve hem Streamlit hem PDF raporu için ortaktır.
"""

from __future__ import annotations

from contextlib import contextmanager

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats

from stats_core import HypothesisTestResult, QUANT_COLS, compute_manual_descriptive

# Temiz, modern akademik renk paleti
PALETTE = {
    "primary": "#1D4E89",
    "secondary": "#2E86AB",
    "accent": "#E63946",
    "gold": "#F4A261",
    "teal": "#2A9D8F",
    "purple": "#6D597A",
    "muted": "#6C757D",
    "bg": "#FFFFFF",
    "grid": "#E9ECEF",
}

sns.set_theme(style="whitegrid", font="DejaVu Sans")
plt.rcParams.update(
    {
        "axes.facecolor": "#FAFBFD",
        "figure.facecolor": "#FFFFFF",
        "axes.edgecolor": "#CBD5E1",
        "grid.color": "#E2E8F0",
        "grid.linestyle": "--",
        "grid.alpha": 0.7,
        "axes.titleweight": "bold",
        "axes.titlesize": 11.5,
        "axes.labelsize": 10,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
    }
)


DARK_BG = "#111B2E"
DARK_AX = "#0D1526"
DARK_TEXT = "#E2E8F0"
DARK_GRID = "#22324B"
DARK_EDGE = "#334155"


@contextmanager
def _theme_ctx(dark: bool):
    """Koyu Pokédex UI için koyu, PDF raporu için aydınlık matplotlib stili uygular."""
    if not dark:
        yield
        return
    with plt.rc_context(
        {
            "figure.facecolor": DARK_BG,
            "axes.facecolor": DARK_AX,
            "axes.edgecolor": DARK_EDGE,
            "axes.labelcolor": DARK_TEXT,
            "axes.titlecolor": "#F8FAFC",
            "text.color": DARK_TEXT,
            "xtick.color": "#CBD5E1",
            "ytick.color": "#CBD5E1",
            "grid.color": DARK_GRID,
            "grid.alpha": 0.75,
            "legend.facecolor": "#0F172A",
            "legend.edgecolor": DARK_EDGE,
            "legend.labelcolor": DARK_TEXT,
            "savefig.facecolor": DARK_BG,
        }
    ):
        yield


def plot_pokemon_radar(row: pd.Series, df: pd.DataFrame, accent: str = "#38BDF8", dark: bool = True) -> plt.Figure:
    """Seçilen Pokémon'un 6 temel istatistiğini veri seti ortalamasıyla karşılaştıran radar grafiği."""
    labels = ["HP", "Attack", "Defense", "Sp. Atk", "Sp. Def", "Speed"]
    vals = [float(row[c]) for c in labels]
    means = [float(df[c].mean()) for c in labels]
    max_val = max(max(vals), max(means), 130) * 1.12

    angles = np.linspace(0, 2 * np.pi, len(labels), endpoint=False).tolist()
    vals_c = vals + vals[:1]
    means_c = means + means[:1]
    angles_c = angles + angles[:1]

    with _theme_ctx(dark):
        fig, ax = plt.subplots(figsize=(4.4, 3.9), subplot_kw={"polar": True})
        if dark:
            ax.set_facecolor(DARK_AX)
            ax.spines["polar"].set_color(DARK_EDGE)
        ax.set_theta_offset(np.pi / 2)
        ax.set_theta_direction(-1)
        ax.set_xticks(angles)
        ax.set_xticklabels(labels, fontsize=9.2, fontweight="bold")
        ax.set_ylim(0, max_val)
        ax.set_yticks([50, 100, 150])
        ax.set_yticklabels(["50", "100", "150"], fontsize=7.2, color="#94A3B8")
        ax.grid(color=DARK_GRID if dark else "#CBD5E1", linestyle="--", alpha=0.8)

        ax.plot(angles_c, means_c, color="#94A3B8", linewidth=1.6, linestyle="--", label="Veri Seti Ort.")
        ax.fill(angles_c, means_c, color="#94A3B8", alpha=0.14)

        ax.plot(angles_c, vals_c, color=accent, linewidth=2.4, marker="o", markersize=5, label=row["Name"])
        ax.fill(angles_c, vals_c, color=accent, alpha=0.28)

        ax.set_title(f"{row['Name']} vs. Ortalama", fontsize=10.8, fontweight="bold", pad=16)
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2, frameon=True, fontsize=8)
        plt.tight_layout()
        return fig


def plot_histogram_and_boxplot(df: pd.DataFrame, col: str, dark: bool = False) -> plt.Figure:
    """Seçilen nicel değişken için yan yana Histogram (+KDE/ortalama/medyan) ve Boxplot üretir."""
    st = compute_manual_descriptive(df[col])
    vals = df[col].dropna()
    box_fc = "#1E293B" if dark else "#FFFFFF"
    box_ec = "#475569" if dark else "#CBD5E1"
    hist_col = "#38BDF8" if dark else PALETTE["secondary"]
    mean_col = "#F87171" if dark else PALETTE["accent"]
    med_col = "#FACC15" if dark else PALETTE["teal"]
    edge_col = DARK_AX if dark else "white"

    with _theme_ctx(dark):
        fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.9), gridspec_kw={"width_ratios": [1.55, 1]})
        fig.suptitle(f"{col} Değişkeni — Dağılım ve Kutu Grafiği (n = {st['n']})", fontsize=13, fontweight="bold", y=1.01)

        ax = axes[0]
        sns.histplot(vals, bins=24, kde=True, color=hist_col, edgecolor=edge_col, alpha=0.72, ax=ax)
        ax.axvline(st["mean"], color=mean_col, linestyle="--", linewidth=2, label=f"Ortalama = {st['mean']:.2f}")
        ax.axvline(st["median"], color=med_col, linestyle="-.", linewidth=2, label=f"Medyan = {st['median']:.2f}")
        ax.set_title(f"Histogram ve Yoğunluk (Çarpıklık = {st['skewness']:.2f})")
        ax.set_xlabel(col)
        ax.set_ylabel("Frekans")
        ax.legend(frameon=True, fontsize=8.5)

        ax2 = axes[1]
        sns.boxplot(
            y=vals,
            color="#1E4B6E" if dark else "#A8DADC",
            width=0.45,
            flierprops={"marker": "o", "markerfacecolor": mean_col, "markeredgecolor": "none", "markersize": 5, "alpha": 0.85},
            medianprops={"color": med_col, "linewidth": 2.3},
            whiskerprops={"color": "#CBD5E1"} if dark else {},
            capprops={"color": "#CBD5E1"} if dark else {},
            ax=ax2,
        )
        ax2.set_title(f"Kutu Grafiği (Aykırı Sayısı = {st['outlier_count']})")
        ax2.set_ylabel(col)
        ax2.annotate(
            f"Q3: {st['q3']:.1f}\nQ2: {st['q2']:.1f}\nQ1: {st['q1']:.1f}\nIQR: {st['iqr']:.1f}",
            xy=(0.24, st["median"]),
            xytext=(0.30, st["median"]),
            fontsize=8.2,
            color=DARK_TEXT if dark else "#1E293B",
            bbox={"boxstyle": "round,pad=0.35", "fc": box_fc, "ec": box_ec},
            va="center",
        )
        ax2.set_xlim(-0.5, 0.72)

        plt.tight_layout()
        return fig


def plot_all_histograms_grid(df: pd.DataFrame) -> plt.Figure:
    """7 nicel değişkenin histogram özet ızgarası (rapor için kompakt genel bakış)."""
    fig, axes = plt.subplots(2, 4, figsize=(13.5, 6.2))
    axes_flat = axes.flatten()
    for idx, col in enumerate(QUANT_COLS):
        ax = axes_flat[idx]
        st = compute_manual_descriptive(df[col])
        sns.histplot(df[col], bins=20, kde=True, color=PALETTE["secondary"], alpha=0.75, edgecolor="white", ax=ax)
        ax.axvline(st["mean"], color=PALETTE["accent"], ls="--", lw=1.4, label=f"x̄={st['mean']:.1f}")
        ax.axvline(st["median"], color=PALETTE["teal"], ls=":", lw=1.6, label=f"M={st['median']:.1f}")
        ax.set_title(f"{col} (g₁={st['skewness']:.2f})", fontsize=10.5)
        ax.set_xlabel("")
        ax.set_ylabel("Frekans" if idx % 4 == 0 else "")
        ax.legend(fontsize=7.3, frameon=True, loc="upper right")
    # Son boş eksene özet kutu grafiği karşılaştırması ekle
    ax_last = axes_flat[-1]
    base_cols = QUANT_COLS[1:]
    sns.boxplot(data=df[base_cols], orient="h", palette="Blues", fliersize=2.2, ax=ax_last)
    ax_last.set_title("Temel 6 Özelliğin Boxplot Karşılaştırması", fontsize=9.8)
    ax_last.tick_params(labelsize=7.5)

    fig.suptitle("Nicel Değişkenlerin Dağılımları (Histogram, Ortalama/Medyan ve Çarpıklık)", fontsize=13.5, fontweight="bold")
    plt.tight_layout()
    return fig


def plot_all_boxplots(df: pd.DataFrame, dark: bool = False) -> plt.Figure:
    """6 temel stat + Total ayrı ölçekte kutu grafiği."""
    line_props = {"color": "#CBD5E1"} if dark else {}
    with _theme_ctx(dark):
        fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3), gridspec_kw={"width_ratios": [1, 2.6]})
        sns.boxplot(
            y=df["Total"],
            color="#FACC15" if dark else PALETTE["gold"],
            width=0.45,
            flierprops={"markerfacecolor": "#F87171" if dark else PALETTE["accent"]},
            whiskerprops=line_props,
            capprops=line_props,
            medianprops={"color": "#0F172A"} if dark else {},
            ax=axes[0],
        )
        axes[0].set_title("Total (Toplam Güç)")
        axes[0].set_ylabel("Puan")

        base_cols = QUANT_COLS[1:]
        sns.boxplot(
            data=df[base_cols],
            palette=["#EF4444", "#F59E0B", "#10B981", "#38BDF8", "#A78BFA", "#F472B6"] if dark else ["#E63946", "#F4A261", "#2A9D8F", "#2E86AB", "#6D597A", "#457B9D"],
            flierprops={"marker": "o", "markersize": 3.5, "alpha": 0.65, "markeredgecolor": "none"},
            whiskerprops=line_props,
            capprops=line_props,
            medianprops={"color": "#FFFFFF"} if dark else {},
            ax=axes[1],
        )
        axes[1].set_title("Temel 6 Özelliğin Kutu Grafikleri ve Aykırı Değerler")
        axes[1].set_ylabel("Puan")
        fig.suptitle("Nicel Değişkenlerin Kutu Grafikleri (IQR Aykırı Değer Tespiti)", fontsize=13, fontweight="bold")
        plt.tight_layout()
        return fig


def plot_categorical_overview(df: pd.DataFrame, dark: bool = False) -> plt.Figure:
    """Kategorik değişkenler için 2x2 görselleştirme paneli."""
    edge = DARK_AX if dark else "white"
    txt_col = DARK_TEXT if dark else "#1E293B"
    with _theme_ctx(dark):
        fig, axes = plt.subplots(2, 2, figsize=(12.2, 8.2))

        ax = axes[0, 0]
        type_counts = df["Type 1"].value_counts().sort_values(ascending=True)
        bars = ax.barh(type_counts.index, type_counts.values, color="#38BDF8" if dark else PALETTE["secondary"], edgecolor=edge)
        ax.set_title("Birincil Tip (Type 1) Dağılımı")
        ax.set_xlabel("Pokémon Sayısı")
        for bar in bars:
            w = bar.get_width()
            ax.text(w + 1.2, bar.get_y() + bar.get_height() / 2, f"{int(w)}", va="center", fontsize=8, color=txt_col)

        ax = axes[0, 1]
        gen_dual = pd.crosstab(df["Generation"], df["Type_Count_Label"])
        gen_dual = gen_dual[["Tek Tipli", "Çift Tipli"]]
        gen_dual.plot(
            kind="bar",
            stacked=True,
            color=["#FACC15", "#3B82F6"] if dark else [PALETTE["gold"], PALETTE["primary"]],
            edgecolor=edge,
            ax=ax,
        )
        ax.set_title("Nesillere Göre Pokémon Sayısı ve Tip Yapısı")
        ax.set_xlabel("Nesil (Generation)")
        ax.set_ylabel("Pokémon Sayısı")
        ax.tick_params(axis="x", rotation=0)
        ax.set_ylim(0, 208)
        ax.legend(title="", frameon=True, ncol=2, loc="upper right")
        for idx, total in enumerate(gen_dual.sum(axis=1)):
            ax.text(idx, total + 3, str(int(total)), ha="center", fontsize=8.5, fontweight="bold", color=txt_col)

        ax = axes[1, 0]
        leg_counts = df["Legendary_Label"].value_counts()
        wedges, texts, autotexts = ax.pie(
            leg_counts.values,
            labels=[f"{k}\n({v} adet)" for k, v in leg_counts.items()],
            autopct="%1.3f%%",
            startangle=140,
            colors=["#2563EB", "#EF4444"] if dark else [PALETTE["primary"], PALETTE["accent"]],
            pctdistance=0.72,
            wedgeprops={"width": 0.48, "edgecolor": DARK_BG if dark else "white", "linewidth": 2},
            textprops={"color": txt_col},
        )
        for at in autotexts:
            at.set_color("white")
            at.set_fontweight("bold")
        ax.set_title("Efsanevi (Legendary) Pokémon Oranı")

        ax = axes[1, 1]
        ct_pct = pd.crosstab(df["Gen_Group"], df["Type_Count_Label"], normalize="index") * 100
        ct_pct = ct_pct[["Tek Tipli", "Çift Tipli"]]
        ct_pct.plot(
            kind="bar",
            color=["#F59E0B", "#14B8A6"] if dark else [PALETTE["gold"], PALETTE["teal"]],
            edgecolor=edge,
            ax=ax,
            width=0.58,
        )
        ax.set_title("Erken vs. Geç Nesillerde Tek / Çift Tipli Oranları (%)")
        ax.set_xlabel("Nesil Grubu")
        ax.set_ylabel("Yüzde (%)")
        ax.set_ylim(0, 74)
        ax.tick_params(axis="x", rotation=0)
        ax.legend(title="", frameon=True)
        for container in ax.containers:
            ax.bar_label(container, fmt="%.1f%%", padding=3, fontsize=8.5, fontweight="bold", color=txt_col)

        fig.suptitle("Kategorik Değişkenlerin Dağılımları", fontsize=13.5, fontweight="bold")
        plt.tight_layout()
        return fig


def plot_covariance_and_correlation(cov_df: pd.DataFrame, corr_df: pd.DataFrame, dark: bool = False) -> plt.Figure:
    """Kovaryans ve Pearson korelasyon ısı haritalarını yan yana gösterir."""
    line_c = DARK_BG if dark else "white"
    with _theme_ctx(dark):
        fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.2))

        sns.heatmap(
            cov_df,
            annot=True,
            fmt=".0f",
            cmap="mako" if dark else "YlGnBu",
            linewidths=0.6,
            linecolor=line_c,
            cbar_kws={"label": "Kovaryans"},
            annot_kws={"size": 8.2},
            ax=axes[0],
        )
        axes[0].set_title("Örneklem Kovaryans Matrisi")
        axes[0].tick_params(axis="x", rotation=35)
        axes[0].tick_params(axis="y", rotation=0)

        sns.heatmap(
            corr_df,
            annot=True,
            fmt=".2f",
            cmap="coolwarm" if dark else "RdBu_r",
            center=0,
            vmin=-0.2,
            vmax=1.0,
            linewidths=0.6,
            linecolor=line_c,
            cbar_kws={"label": "Pearson Korelasyonu (r)"},
            annot_kws={"size": 8.5},
            ax=axes[1],
        )
        axes[1].set_title("Pearson Korelasyon Matrisi (ρ)")
        axes[1].tick_params(axis="x", rotation=35)
        axes[1].tick_params(axis="y", rotation=0)

        fig.suptitle("Nicel Değişkenler Arası Birlikte Değişim (Kovaryans ve Korelasyon)", fontsize=13, fontweight="bold")
        plt.tight_layout()
        return fig


def plot_test_context(df: pd.DataFrame, test_id: str, dark: bool = False) -> plt.Figure:
    """Her hipotez testi için verinin görsel bağlam grafiğini üretir."""
    txt_col = DARK_TEXT if dark else "#1E293B"
    edge = DARK_AX if dark else "white"
    ref_col = "#FACC15" if dark else PALETTE["primary"]
    with _theme_ctx(dark):
        fig, ax = plt.subplots(figsize=(7.6, 3.6))

        if test_id == "T1":
            sns.histplot(df["HP"], bins=26, kde=True, color="#38BDF8" if dark else PALETTE["secondary"], edgecolor=edge, alpha=0.72, ax=ax)
            ax.axvline(df["HP"].mean(), color="#F87171" if dark else PALETTE["accent"], ls="--", lw=2, label=f"Örneklem x̄ = {df['HP'].mean():.2f}")
            ax.axvline(70.0, color=ref_col, ls="-", lw=2, label="H₀: μ₀ = 70.00")
            ax.set_title("HP Dağılımı: Örneklem Ortalaması vs. μ₀ = 70")
            ax.set_xlabel("HP")
            ax.set_ylabel("Frekans")
            ax.legend()
        elif test_id == "T2":
            obs_pct = df["Legendary"].mean() * 100
            cats = ["Gözlemlenen\n(Legendary Oranı)", "H₀ Eşiği\n(Referans)"]
            vals = [obs_pct, 10.0]
            bars = ax.bar(cats, vals, color=["#EF4444" if dark else PALETTE["accent"], "#3B82F6" if dark else PALETTE["primary"]], width=0.45, edgecolor=edge)
            ax.bar_label(bars, fmt="%.2f%%", padding=4, fontweight="bold", color=txt_col)
            ax.set_ylim(0, 13.5)
            ax.set_ylabel("Oran (%)")
            ax.set_title("Gözlemlenen Efsanevi Oranı vs. H₀ Referans Oranı (%10)")
        elif test_id == "T3":
            sns.violinplot(
                data=df, x="Legendary_Label", y="Total", hue="Legendary_Label",
                palette=["#38BDF8", "#EF4444"] if dark else [PALETTE["secondary"], PALETTE["accent"]],
                legend=False, inner="box", ax=ax
            )
            means = df.groupby("Legendary_Label")["Total"].mean()
            for i, lbl in enumerate(["Normal", "Efsanevi"]):
                ax.scatter([i], [means[lbl]], color="#FACC15" if dark else "white", edgecolor="black", s=65, zorder=5)
                ax.text(i + 0.14, means[lbl], f"x̄ = {means[lbl]:.1f}", va="center", fontweight="bold", fontsize=9, color=txt_col)
            ax.set_title("Normal vs. Efsanevi Pokémon Total Puan Dağılımı")
            ax.set_xlabel("Grup")
            ax.set_ylabel("Total")
        elif test_id == "T4":
            diff = df["Defense"] - df["Sp. Def"]
            sns.histplot(diff, bins=28, kde=True, color="#2DD4BF" if dark else PALETTE["teal"], edgecolor=edge, alpha=0.72, ax=ax)
            ax.axvline(0.0, color=ref_col, ls="-", lw=2, label="H₀: μ_d = 0")
            ax.axvline(diff.mean(), color="#F87171" if dark else PALETTE["accent"], ls="--", lw=2, label=f"d̄ = {diff.mean():.2f}")
            ax.set_title("Fark Dağılımı: d = Defense − Sp. Def")
            ax.set_xlabel("Defense − Sp. Def")
            ax.set_ylabel("Frekans")
            ax.legend()
        elif test_id == "T5":
            rates = df.groupby("Gen_Group")["Has_Type2"].mean().reindex(["Gen 1–3", "Gen 4–6"]) * 100
            counts = df.groupby("Gen_Group")["Has_Type2"].agg(["sum", "count"]).reindex(["Gen 1–3", "Gen 4–6"])
            bars = ax.bar(rates.index, rates.values, color=["#3B82F6", "#14B8A6"] if dark else [PALETTE["primary"], PALETTE["teal"]], width=0.45, edgecolor=edge)
            for idx, bar in enumerate(bars):
                h = bar.get_height()
                row = counts.iloc[idx]
                ax.text(bar.get_x() + bar.get_width() / 2, h + 1.2, f"%{h:.2f}\n({int(row['sum'])}/{int(row['count'])})", ha="center", fontweight="bold", fontsize=9, color=txt_col)
            ax.set_ylim(0, 72)
            ax.set_ylabel("Çift Tipli Oranı (%)")
            ax.set_title("Gen 1–3 vs. Gen 4–6 Çift Tipli (Type 2 Dolu) Oranları")

        plt.tight_layout()
        return fig


def plot_theoretical_distribution(result: HypothesisTestResult, alpha: float = 0.05, dark: bool = False) -> plt.Figure:
    """
    Her hipotez testi için teorik dağılım grafiğini (t veya Z) çizer.
    """
    dist = stats.t(result.df) if result.distribution == "t" else stats.norm
    stat_val = result.test_stat_manual
    p_val = result.p_value_manual
    sym = "t" if result.distribution == "t" else "z"

    alpha_row = next((r for r in result.alpha_decisions if abs(r["alpha"] - alpha) < 1e-9), None)
    if alpha_row is None:
        if result.tail == "two-sided":
            c = float(dist.ppf(1 - alpha / 2))
            crit_lo, crit_hi = -c, c
            reject = abs(stat_val) > c
        elif result.tail == "less":
            crit_lo, crit_hi = float(dist.ppf(alpha)), None
            reject = stat_val < crit_lo
        else:
            crit_lo, crit_hi = None, float(dist.ppf(1 - alpha))
            reject = stat_val > crit_hi
    else:
        crit_lo, crit_hi = alpha_row["crit_lo"], alpha_row["crit_hi"]
        reject = alpha_row["reject_by_p"]

    is_extreme = abs(stat_val) > 6.5
    if is_extreme:
        x_min, x_max = -4.2, 4.8
    else:
        bound = max(4.2, abs(stat_val) + 1.1)
        x_min, x_max = -bound, bound

    x = np.linspace(x_min, x_max, 1200)
    y = dist.pdf(x)

    curve_col = "#60A5FA" if dark else PALETTE["primary"]
    crit_col = "#F87171" if dark else PALETTE["accent"]
    stat_col = "#F8FAFC" if dark else "#0F172A"
    p_face = "#FACC15" if dark else PALETTE["gold"]
    p_edge = "#F59E0B" if dark else "#B45309"
    pill_fc = "#1E293B" if dark else "#F8FAFC"
    crit_bbox = {
        "boxstyle": "round,pad=0.18",
        "fc": "#1E293B" if dark else "#FFFFFF",
        "ec": "#F87171" if dark else "#FCA5A5",
        "alpha": 0.94,
        "lw": 0.9,
    }

    with _theme_ctx(dark):
        fig, ax = plt.subplots(figsize=(9.0, 4.35))
        dist_label = (
            f"Student t Dağılımı (df = {result.df:.1f})" if result.distribution == "t" else "Standart Normal Dağılım N(0, 1)"
        )
        ax.plot(x, y, color=curve_col, linewidth=2.4, label=dist_label)

        if result.tail == "two-sided":
            xl = x[x <= crit_lo]
            xr = x[x >= crit_hi]
            ax.fill_between(xl, dist.pdf(xl), color=crit_col, alpha=0.38, label=f"Ret Bölgesi (toplam α = {alpha:.2f})")
            ax.fill_between(xr, dist.pdf(xr), color=crit_col, alpha=0.38)
            ax.axvline(crit_lo, color=crit_col, linestyle="--", lw=1.6)
            ax.axvline(crit_hi, color=crit_col, linestyle="--", lw=1.6)
            ax.text(crit_lo - 0.12, max(dist.pdf(crit_lo) + 0.045, 0.09), f"{sym}_k = {crit_lo:.3f}", ha="right", color=crit_col, fontsize=8.0, fontweight="bold", bbox=crit_bbox)
            ax.text(crit_hi + 0.12, max(dist.pdf(crit_hi) + 0.045, 0.09), f"{sym}_k = {crit_hi:.3f}", ha="left", color=crit_col, fontsize=8.0, fontweight="bold", bbox=crit_bbox)
        elif result.tail == "less":
            xl = x[x <= crit_lo]
            ax.fill_between(xl, dist.pdf(xl), color=crit_col, alpha=0.38, label=f"Ret Bölgesi (α = {alpha:.2f})")
            ax.axvline(crit_lo, color=crit_col, linestyle="--", lw=1.6)
            ax.text(crit_lo + 0.12, max(dist.pdf(crit_lo) + 0.045, 0.09), f"{sym}_k = {crit_lo:.3f}", ha="left", color=crit_col, fontsize=8.0, fontweight="bold", bbox=crit_bbox)
        else:
            xr = x[x >= crit_hi]
            ax.fill_between(xr, dist.pdf(xr), color=crit_col, alpha=0.38, label=f"Ret Bölgesi (α = {alpha:.2f})")
            ax.axvline(crit_hi, color=crit_col, linestyle="--", lw=1.6)
            ax.text(crit_hi - 0.12, max(dist.pdf(crit_hi) + 0.045, 0.09), f"{sym}_k = {crit_hi:.3f}", ha="right", color=crit_col, fontsize=8.0, fontweight="bold", bbox=crit_bbox)

        p_str = f"{p_val:.4f}" if p_val >= 1e-4 else f"{p_val:.2e}"
        if not is_extreme:
            if result.tail == "two-sided":
                xp_l = x[x <= -abs(stat_val)]
                xp_r = x[x >= abs(stat_val)]
                ax.fill_between(xp_l, dist.pdf(xp_l), facecolor=p_face, alpha=0.38, hatch="///", edgecolor=p_edge, linewidth=0.5, label=f"p-değeri Alanı (p = {p_str})")
                ax.fill_between(xp_r, dist.pdf(xp_r), facecolor=p_face, alpha=0.38, hatch="///", edgecolor=p_edge, linewidth=0.5)
            elif result.tail == "less":
                xp = x[x <= stat_val]
                ax.fill_between(xp, dist.pdf(xp), facecolor=p_face, alpha=0.38, hatch="///", edgecolor=p_edge, linewidth=0.5, label=f"p-değeri Alanı (p = {p_str})")
            else:
                xp = x[x >= stat_val]
                ax.fill_between(xp, dist.pdf(xp), facecolor=p_face, alpha=0.38, hatch="///", edgecolor=p_edge, linewidth=0.5, label=f"p-değeri Alanı (p = {p_str})")

            ax.axvline(stat_val, color=stat_col, linestyle="-", linewidth=2.3, label=f"Hesaplanan {sym} = {stat_val:.4f}")
            y_stat = float(dist.pdf(stat_val))
            ax.scatter([stat_val], [y_stat], color=stat_col, s=55, zorder=6)
            ax.annotate(
                f"{sym} = {stat_val:.3f}",
                xy=(stat_val, y_stat),
                xytext=(stat_val + (0.45 if stat_val >= 0 else -0.45), max(y_stat + 0.08, 0.14)),
                ha="center",
                fontsize=8.8,
                fontweight="bold",
                color=stat_col,
                bbox={"boxstyle": "round,pad=0.25", "fc": pill_fc, "ec": stat_col},
                arrowprops={"arrowstyle": "->", "color": stat_col, "lw": 1.2},
            )
        else:
            direction = 1 if stat_val > 0 else -1
            x_edge = 4.4 if direction > 0 else -3.8
            ax.annotate(
                f"Hesaplanan {sym} = {stat_val:.2f}\n(eksen dışı — çok derin ret bölgesi)\np = {p_str} ≈ 0",
                xy=(x_edge + 0.25 * direction, 0.03),
                xytext=(2.35 * direction, 0.21),
                ha="center",
                fontsize=8.6,
                fontweight="bold",
                color="#FEF08A" if dark else "#0F172A",
                bbox={"boxstyle": "round,pad=0.35", "fc": "#3B2F0B" if dark else "#FEF3C7", "ec": p_edge},
                arrowprops={"arrowstyle": "->,head_width=0.35", "color": stat_col, "lw": 2.0},
            )
            p_patch = mpatches.Patch(facecolor=p_face, hatch="///", edgecolor=p_edge, alpha=0.45, label=f"p-değeri Alanı (p = {p_str})")
            handles, labels = ax.get_legend_handles_labels()
            handles.append(p_patch)
            labels.append(f"p-değeri Alanı (p = {p_str})")

        decision_txt = "H₀ REDDEDİLİR" if reject else "H₀ REDDEDİLEMEZ"
        decision_col = ("#F87171" if dark else "#B91C1C") if reject else ("#2DD4BF" if dark else "#0F766E")
        ax.text(
            0.02,
            0.95,
            f"α = {alpha:.2f}  |  Karar: {decision_txt}",
            transform=ax.transAxes,
            va="top",
            fontsize=9.3,
            fontweight="bold",
            color=decision_col,
            bbox={"boxstyle": "round,pad=0.35", "fc": "#0F172A" if dark else "#FFFFFF", "ec": decision_col, "lw": 1.3},
        )

        ax.set_title(f"{result.test_id}: {result.title} — Teorik Dağılım ({result.tail_label}, α = {alpha:.2f})")
        ax.set_xlabel(f"Test İstatistiği ({sym})")
        ax.set_ylabel("Olasılık Yoğunluğu f(x)")
        ax.set_ylim(0, float(max(y)) * 1.24)

        if is_extreme:
            ax.legend(handles=handles, labels=labels, loc="upper left", bbox_to_anchor=(0.0, 0.85), fontsize=8.1, frameon=True)
        else:
            ax.legend(loc="upper right", fontsize=8.1, frameon=True)

        plt.tight_layout()
        return fig
