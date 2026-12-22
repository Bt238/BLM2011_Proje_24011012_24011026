"""
BLM2011 İstatistik ve Olasılık Hesapları — Koyu Pokédex Laboratuvar Arayüzü (Streamlit)
Çalıştırmak için: streamlit run app.py
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from charts import (
    plot_all_boxplots,
    plot_categorical_overview,
    plot_covariance_and_correlation,
    plot_histogram_and_boxplot,
    plot_pokemon_radar,
    plot_test_context,
    plot_theoretical_distribution,
)
from stats_core import (
    ALPHA_LEVELS,
    BASE_STAT_COLS,
    DATASET_URL,
    QUANT_COLS,
    build_comparative_table,
    compute_correlation_matrix,
    compute_covariance_matrix,
    compute_manual_descriptive,
    descriptive_table,
    get_outlier_records,
    get_preprocessing_summary,
    load_data,
    run_all_tests,
    run_test_1_one_sample_t,
    run_test_2_one_prop_z,
    run_test_3_indep_two_sample_t,
    run_test_4_paired_t,
    run_test_5_two_prop_z,
    verify_descriptive_against_pandas,
)

# Resmi tip renklerine uygun koyu arayüz rozet renkleri
TYPE_COLORS = {
    "Normal": "#94A3B8",
    "Fire": "#F97316",
    "Water": "#38BDF8",
    "Electric": "#FACC15",
    "Grass": "#4ADE80",
    "Ice": "#67E8F9",
    "Fighting": "#DC2626",
    "Poison": "#C084FC",
    "Ground": "#D97706",
    "Flying": "#818CF8",
    "Psychic": "#F472B6",
    "Bug": "#A3E635",
    "Rock": "#B45309",
    "Ghost": "#7C3AED",
    "Dragon": "#6366F1",
    "Dark": "#64748B",
    "Steel": "#9CA3AF",
    "Fairy": "#FB7185",
}

POKEBALL_SVG = (
    '<svg width="56" height="56" viewBox="0 0 64 64" fill="none" xmlns="http://www.w3.org/2000/svg" '
    'style="flex-shrink:0; filter: drop-shadow(0 0 10px rgba(239,68,68,0.45));">'
    '<circle cx="32" cy="32" r="29" fill="#0F172A" stroke="#334155" stroke-width="2"/>'
    '<path d="M5 32C5 17.088 17.088 5 32 5C46.912 5 59 17.088 59 32H5Z" fill="#EF4444"/>'
    '<path d="M5 32C5 46.912 17.088 59 32 59C46.912 59 59 46.912 59 32H5Z" fill="#E2E8F0"/>'
    '<rect x="4" y="29" width="56" height="6" fill="#0B1220"/>'
    '<circle cx="32" cy="32" r="10" fill="#0B1220"/>'
    '<circle cx="32" cy="32" r="6.2" fill="#F8FAFC" stroke="#38BDF8" stroke-width="1.8"/>'
    '</svg>'
)


def render_html(markup: str) -> None:
    """Markdown'ın 4+ boşluklu satırları <pre><code> sanmasını önlemek için HTML'i temizleyip basar."""
    cleaned = "".join(line.strip() for line in markup.splitlines())
    st.markdown(cleaned, unsafe_allow_html=True)


ARTWORK_BASE_URL = "https://raw.githubusercontent.com/PokeAPI/sprites/master/sprites/pokemon/other/official-artwork/{dex_id}.png"

# Tüm 79 alternatif/Mega form + Aegislash Blade için doğrulanmış PokéAPI official-artwork ID eşleştirmesi (800/800 tam eşleşme)
ALT_ARTWORK_IDS = {
    "VenusaurMega Venusaur": 10033,
    "CharizardMega Charizard X": 10034,
    "CharizardMega Charizard Y": 10035,
    "BlastoiseMega Blastoise": 10036,
    "BeedrillMega Beedrill": 10090,
    "PidgeotMega Pidgeot": 10073,
    "AlakazamMega Alakazam": 10037,
    "SlowbroMega Slowbro": 10071,
    "GengarMega Gengar": 10038,
    "KangaskhanMega Kangaskhan": 10039,
    "PinsirMega Pinsir": 10040,
    "GyaradosMega Gyarados": 10041,
    "AerodactylMega Aerodactyl": 10042,
    "MewtwoMega Mewtwo X": 10043,
    "MewtwoMega Mewtwo Y": 10044,
    "AmpharosMega Ampharos": 10045,
    "SteelixMega Steelix": 10072,
    "ScizorMega Scizor": 10046,
    "HeracrossMega Heracross": 10047,
    "HoundoomMega Houndoom": 10048,
    "TyranitarMega Tyranitar": 10049,
    "SceptileMega Sceptile": 10065,
    "BlazikenMega Blaziken": 10050,
    "SwampertMega Swampert": 10064,
    "GardevoirMega Gardevoir": 10051,
    "SableyeMega Sableye": 10066,
    "MawileMega Mawile": 10052,
    "AggronMega Aggron": 10053,
    "MedichamMega Medicham": 10054,
    "ManectricMega Manectric": 10055,
    "SharpedoMega Sharpedo": 10070,
    "CameruptMega Camerupt": 10087,
    "AltariaMega Altaria": 10067,
    "BanetteMega Banette": 10056,
    "AbsolMega Absol": 10057,
    "GlalieMega Glalie": 10074,
    "SalamenceMega Salamence": 10089,
    "MetagrossMega Metagross": 10076,
    "LatiasMega Latias": 10062,
    "LatiosMega Latios": 10063,
    "KyogrePrimal Kyogre": 10077,
    "GroudonPrimal Groudon": 10078,
    "RayquazaMega Rayquaza": 10079,
    "DeoxysAttack Forme": 10001,
    "DeoxysDefense Forme": 10002,
    "DeoxysSpeed Forme": 10003,
    "WormadamSandy Cloak": 10004,
    "WormadamTrash Cloak": 10005,
    "LopunnyMega Lopunny": 10088,
    "GarchompMega Garchomp": 10058,
    "LucarioMega Lucario": 10059,
    "AbomasnowMega Abomasnow": 10060,
    "GalladeMega Gallade": 10068,
    "RotomHeat Rotom": 10008,
    "RotomWash Rotom": 10009,
    "RotomFrost Rotom": 10010,
    "RotomFan Rotom": 10011,
    "RotomMow Rotom": 10012,
    "GiratinaOrigin Forme": 10007,
    "ShayminSky Forme": 10006,
    "AudinoMega Audino": 10069,
    "DarmanitanZen Mode": 10017,
    "TornadusTherian Forme": 10019,
    "ThundurusTherian Forme": 10020,
    "LandorusTherian Forme": 10021,
    "KyuremBlack Kyurem": 10022,
    "KyuremWhite Kyurem": 10023,
    "KeldeoResolute Forme": 10024,
    "MeloettaPirouette Forme": 10018,
    "MeowsticFemale": 10025,
    "AegislashBlade Forme": 10026,
    "AegislashShield Forme": 681,
    "PumpkabooSmall Size": 10027,
    "PumpkabooLarge Size": 10028,
    "PumpkabooSuper Size": 10029,
    "GourgeistSmall Size": 10030,
    "GourgeistLarge Size": 10031,
    "GourgeistSuper Size": 10032,
    "DiancieMega Diancie": 10075,
    "HoopaHoopa Unbound": 10086,
}
POKEBALL_FALLBACK_DATA_URI = (
    "data:image/svg+xml;utf8,"
    "%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 64 64'%3E"
    "%3Ccircle cx='32' cy='32' r='29' fill='%230F172A' stroke='%23334155' stroke-width='2'/%3E"
    "%3Cpath d='M5 32C5 17.088 17.088 5 32 5C46.912 5 59 17.088 59 32H5Z' fill='%23EF4444'/%3E"
    "%3Cpath d='M5 32C5 46.912 17.088 59 32 59C46.912 59 59 46.912 59 32H5Z' fill='%23E2E8F0'/%3E"
    "%3Crect x='4' y='29' width='56' height='6' fill='%230B1220'/%3E"
    "%3Ccircle cx='32' cy='32' r='10' fill='%230B1220'/%3E"
    "%3Ccircle cx='32' cy='32' r='6.2' fill='%23F8FAFC' stroke='%2338BDF8' stroke-width='1.8'/%3E"
    "%3C/svg%3E"
)


def hex_to_rgba(hex_color: str, alpha: float) -> str:
    h = hex_color.lstrip("#")
    r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    return f"rgba({r},{g},{b},{alpha})"


def type_badge_html(type_name: str | None) -> str:
    if not type_name or pd.isna(type_name):
        return ""
    col = TYPE_COLORS.get(str(type_name), "#64748B")
    text_col = "#0B1220" if type_name in {"Electric", "Grass", "Ice", "Bug", "Water", "Normal"} else "#FFFFFF"
    return (
        f'<span style="display:inline-block; background:{col}; color:{text_col}; '
        f'padding:2px 10px; border-radius:999px; font-size:0.78rem; font-weight:700; '
        f'letter-spacing:0.3px; margin-right:5px;">{type_name}</span>'
    )


st.set_page_config(
    page_title="PokéStat Lab — BLM2011 Hipotez Testleri",
    page_icon="🔴",
    layout="wide",
)

# Koyu Pokédex Laboratuvar CSS
st.markdown(
    """
    <style>
    .stApp {
      background: radial-gradient(circle at 12% 0%, #16243D 0%, #0B1220 48%, #070C16 100%);
      color: #E2E8F0;
    }
    section[data-testid="stSidebar"] {
      background: linear-gradient(180deg, #101A2E 0%, #0B1220 100%);
      border-right: 1px solid #1E2D47;
    }
    /* Hero Banner */
    .pokedex-hero {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 18px;
      background: linear-gradient(115deg, #13203A 0%, #111B2E 58%, #28131B 100%);
      border: 1px solid #2A3C5B;
      border-left: 6px solid #EF4444;
      border-radius: 14px;
      padding: 18px 24px;
      margin-bottom: 18px;
      box-shadow: 0 10px 30px rgba(0, 0, 0, 0.35);
    }
    .hero-left { display: flex; align-items: center; gap: 16px; }
    .hero-title { font-size: 1.75rem; font-weight: 800; color: #F8FAFC; letter-spacing: -0.3px; margin: 0; }
    .hero-sub { font-size: 0.92rem; color: #94A3B8; margin-top: 3px; }
    .hero-leds { display: flex; align-items: center; gap: 8px; }
    .led-big {
      width: 24px; height: 24px; border-radius: 50%;
      background: radial-gradient(circle at 35% 30%, #BAE6FD, #0EA5E9 55%, #0369A1);
      border: 2px solid #E2E8F0;
      box-shadow: 0 0 12px rgba(56,189,248,0.8);
    }
    .led { width: 10px; height: 10px; border-radius: 50%; }
    .led-r { background: #EF4444; box-shadow: 0 0 8px #EF4444; }
    .led-y { background: #FACC15; box-shadow: 0 0 8px #FACC15; }
    .led-g { background: #22C55E; box-shadow: 0 0 8px #22C55E; }

    /* KPI Kartları */
    .kpi-grid { display: grid; grid-template-columns: repeat(4, 1fr); gap: 12px; margin-bottom: 16px; }
    .kpi-card {
      background: linear-gradient(160deg, #132038 0%, #0F172A 100%);
      border: 1px solid #24344D;
      border-top: 3px solid #38BDF8;
      border-radius: 12px;
      padding: 14px 16px;
      box-shadow: 0 4px 14px rgba(0,0,0,0.22);
    }
    .kpi-card.red { border-top-color: #EF4444; }
    .kpi-card.gold { border-top-color: #FACC15; }
    .kpi-card.teal { border-top-color: #14B8A6; }
    .kpi-val { font-size: 1.65rem; font-weight: 800; color: #F8FAFC; line-height: 1.15; }
    .kpi-lbl { font-size: 0.78rem; color: #94A3B8; text-transform: uppercase; letter-spacing: 0.5px; margin-top: 4px; }

    /* Pokédex Kartı */
    .dex-card {
      background: linear-gradient(145deg, #14223B 0%, #0D1628 100%);
      border: 1px solid #2A3F63;
      border-radius: 14px;
      padding: 18px 20px;
      box-shadow: 0 6px 22px rgba(0,0,0,0.3);
    }
    .dex-header { display: flex; justify-content: space-between; align-items: center; gap: 14px; }
    .dex-art-wrap {
      width: 122px; height: 122px; border-radius: 16px; flex-shrink: 0;
      display: flex; align-items: center; justify-content: center;
      border: 1px solid #2A3F63;
      position: relative;
    }
    .dex-art-img { width: 108px; height: 108px; object-fit: contain; }
    .dex-art-note { font-size: 0.68rem; color: #94A3B8; text-align: center; margin-top: 4px; }
    .dex-num { font-family: monospace; color: #FACC15; font-size: 0.92rem; font-weight: 700; }
    .dex-name { font-size: 1.45rem; font-weight: 800; color: #F8FAFC; margin: 2px 0 8px 0; }
    .dex-tag {
      display: inline-block; padding: 2px 9px; border-radius: 6px; font-size: 0.74rem;
      font-weight: 700; margin-right: 5px; margin-top: 6px;
    }
    .tag-leg { background: rgba(250,204,21,0.18); color: #FACC15; border: 1px solid rgba(250,204,21,0.5); }
    .tag-mega { background: rgba(168,85,247,0.2); color: #D8B4FE; border: 1px solid rgba(168,85,247,0.5); }
    .tag-gen { background: rgba(56,189,248,0.16); color: #7DD3FC; border: 1px solid rgba(56,189,248,0.45); }
    .stat-bar-row { display: flex; align-items: center; gap: 10px; margin: 6px 0; font-size: 0.84rem; }
    .stat-bar-lbl { width: 64px; color: #94A3B8; font-weight: 600; }
    .stat-bar-val { width: 34px; color: #F8FAFC; font-weight: 700; text-align: right; }
    .stat-bar-bg { flex: 1; height: 9px; background: #1E293B; border-radius: 999px; overflow: hidden; }
    .stat-bar-fill { height: 100%; border-radius: 999px; }

    /* Sekme Çubuğu */
    .stTabs [data-baseweb="tab-list"] {
      gap: 6px;
      background: #0F172A;
      padding: 6px;
      border-radius: 12px;
      border: 1px solid #1E2D47;
    }
    .stTabs [data-baseweb="tab"] {
      border-radius: 8px;
      padding: 8px 14px;
      color: #94A3B8;
      font-weight: 600;
    }
    .stTabs [aria-selected="true"] {
      background: linear-gradient(90deg, #DC2626 0%, #B91C1C 100%) !important;
      color: #FFFFFF !important;
      box-shadow: 0 2px 10px rgba(239,68,68,0.4);
    }

    /* Adım & Karar Kutuları */
    .step-box {
      background: #111B2E;
      border: 1px solid #24344D;
      border-left: 3px solid #38BDF8;
      border-radius: 8px;
      padding: 10px 14px;
      margin-bottom: 8px;
      color: #E2E8F0;
      font-size: 0.91rem;
    }
    .step-box code { background: #1E293B; color: #FACC15; padding: 1px 6px; border-radius: 4px; }
    .decision-reject {
      background: rgba(239,68,68,0.16);
      border: 1px solid rgba(248,113,113,0.55);
      border-left: 5px solid #EF4444;
      padding: 11px 14px;
      border-radius: 8px;
      font-weight: 700;
      color: #FCA5A5;
      margin-bottom: 8px;
    }
    .decision-keep {
      background: rgba(20,184,166,0.16);
      border: 1px solid rgba(45,212,191,0.5);
      border-left: 5px solid #14B8A6;
      padding: 11px 14px;
      border-radius: 8px;
      font-weight: 700;
      color: #5EEAD4;
      margin-bottom: 8px;
    }
    .metric-row { display: grid; grid-template-columns: repeat(auto-fit, minmax(120px, 1fr)); gap: 8px; margin-bottom: 10px; }
    .mini-metric {
      background: #111B2E;
      border: 1px solid #24344D;
      border-top: 2.5px solid #38BDF8;
      border-radius: 10px;
      padding: 10px 10px;
      text-align: center;
    }
    .mini-metric.gold { border-top-color: #FACC15; }
    .mini-metric-lbl { font-size: 0.72rem; color: #94A3B8; text-transform: uppercase; letter-spacing: 0.4px; }
    .mini-metric-val { font-size: 1.24rem; font-weight: 800; color: #F8FAFC; margin-top: 3px; white-space: nowrap; }
    .section-pill {
      display: inline-block;
      background: rgba(56,189,248,0.14);
      color: #7DD3FC;
      border: 1px solid rgba(56,189,248,0.35);
      border-radius: 999px;
      padding: 2px 12px;
      font-size: 0.76rem;
      font-weight: 700;
      letter-spacing: 0.5px;
      text-transform: uppercase;
      margin-bottom: 6px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data
def get_cached_data() -> pd.DataFrame:
    return load_data()


df = get_cached_data()
prep = get_preprocessing_summary(df)
all_tests = run_all_tests(df)

# --- Kenar Çubuğu (Pokédex Kontrol Paneli) -----------------------------------
with st.sidebar:
    render_html(
        f"""
        <div style="display:flex; align-items:center; gap:10px; padding-bottom:8px;">
          {POKEBALL_SVG.replace('width="56" height="56"', 'width="36" height="36"')}
          <div>
            <div style="font-weight:800; color:#F8FAFC; font-size:1.08rem;">PokéStat Lab</div>
            <div style="font-size:0.76rem; color:#94A3B8;">BLM2011 • Hipotez Testleri</div>
          </div>
        </div>
        """
    )
    st.divider()
    st.markdown("#### 🎚️ Anlamlılık Düzeyi (α)")
    alpha = st.radio(
        "Anlamlılık Düzeyi",
        options=ALPHA_LEVELS,
        index=1,
        label_visibility="collapsed",
        format_func=lambda a: f"α = {a:.2f}  (%{int((1-a)*100)} güven)",
    )
    st.divider()
    st.markdown("#### 🧬 Veri Seti Kartı")
    st.markdown(
        f"- **Kaynak:** [Kaggle — abcsds/pokemon]({DATASET_URL})\n"
        f"- **Gözlem:** `{prep['n_rows']}` form (`{prep['n_unique_pokedex']}` benzersiz `#`)\n"
        f"- **Sütun:** `{prep['n_cols_raw']}` ham değişken\n"
        f"- **Efsanevi:** `65` (`%8,125`)\n"
        f"- **Mega / Alt Form:** `{prep['n_mega']}` / `{prep['n_alt_forms']}`"
    )
    st.divider()
    st.caption("Tüm test istatistikleri ders formülleriyle elle kodlanmış ve SciPy / Statsmodels ile doğrulanmıştır.")

# --- Hero Banner --------------------------------------------------------------
render_html(
    f"""
    <div class="pokedex-hero">
      <div class="hero-left">
        {POKEBALL_SVG}
        <div>
          <div class="hero-title">PokéStat Lab — BLM2011 Hipotez Testleri</div>
          <div class="hero-sub">Pokémon Veri Seti (n = 800) • Betimsel İstatistikler • Elle Kodlanmış 5 Hipotez Testi • α Duyarlılık Analizi</div>
        </div>
      </div>
      <div class="hero-leds">
        <div class="led-big"></div>
        <div class="led led-r"></div>
        <div class="led led-y"></div>
        <div class="led led-g"></div>
      </div>
    </div>
    """
)

tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs(
    [
        "🧬 Veri & Pokédex",
        "📊 Betimsel & Grafikler",
        "🎯 Hipotez Testleri (11 Adım)",
        "⚖️ α Karşılaştırması",
        "🧪 Kendi Hipotezini Dene",
        "👥 Proje Ekibi",
    ]
)

# --- TAB 1: Veri & Pokédex Arama Kartı ---------------------------------------
with tab1:
    st.markdown(
        f"""
        <div class="kpi-grid">
          <div class="kpi-card red"><div class="kpi-val">{prep['n_rows']}</div><div class="kpi-lbl">Toplam Gözlem (≥100)</div></div>
          <div class="kpi-card"><div class="kpi-val">{prep['n_unique_pokedex']}</div><div class="kpi-lbl">Benzersiz Pokédex (#)</div></div>
          <div class="kpi-card gold"><div class="kpi-val">{prep['n_cols_raw']}</div><div class="kpi-lbl">Ham Özellik (Sütun)</div></div>
          <div class="kpi-card teal"><div class="kpi-val">{prep['type2_missing']}</div><div class="kpi-lbl">Tek Tipli (Type 2 Boş)</div></div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown('<div class="section-pill">Veri Filtreleme &amp; Pokédex İnceleyici</div>', unsafe_allow_html=True)
    with st.expander("🔎 Değişkenlere Göre Filtrele (Sadece bu sekmedeki keşif ve tabloyu etkiler)", expanded=True):
        fc1, fc2, fc3, fc4 = st.columns([1.2, 1.0, 1.0, 1.0])
        f_search = fc1.text_input("İsim Ara", placeholder="Örn: Char, Mew, Pikachu...")
        f_types = fc2.multiselect("Type 1", options=sorted(df["Type 1"].unique().tolist()))
        f_gens = fc3.multiselect("Nesil (Generation)", options=sorted(df["Generation"].unique().tolist()))
        f_leg = fc4.selectbox("Efsanevi Durumu", ["Tümü", "Efsanevi", "Normal"])

        fc5, fc6, fc7, fc8 = st.columns([1.0, 1.0, 1.0, 1.5])
        f_dual = fc5.selectbox("Tip Yapısı", ["Tümü", "Tek Tipli", "Çift Tipli"])
        f_form = fc6.selectbox("Form Türü", ["Tümü", "Sadece Temel (721)", "Sadece Mega (48)"])
        f_stat_col = fc7.selectbox("Aralık Sütunu", QUANT_COLS, index=0)
        s_min, s_max = int(df[f_stat_col].min()), int(df[f_stat_col].max())
        f_stat_range = fc8.slider(f"{f_stat_col} Aralığı", min_value=s_min, max_value=s_max, value=(s_min, s_max))

    fdf = df.copy()
    if f_search.strip():
        fdf = fdf[fdf["Name"].str.contains(f_search.strip(), case=False, na=False)]
    if f_types:
        fdf = fdf[fdf["Type 1"].isin(f_types)]
    if f_gens:
        fdf = fdf[fdf["Generation"].isin(f_gens)]
    if f_leg != "Tümü":
        fdf = fdf[fdf["Legendary_Label"] == f_leg]
    if f_dual != "Tümü":
        fdf = fdf[fdf["Type_Count_Label"] == f_dual]
    if f_form == "Sadece Temel (721)":
        fdf = fdf[fdf["Is_First_Form"]]
    elif f_form == "Sadece Mega (48)":
        fdf = fdf[fdf["Is_Mega"]]
    fdf = fdf[(fdf[f_stat_col] >= f_stat_range[0]) & (fdf[f_stat_col] <= f_stat_range[1])]

    if len(fdf) > 0:
        leg_pct = fdf["Legendary"].mean() * 100
        render_html(
            f'<div class="step-box" style="display:flex; flex-wrap:wrap; justify-content:space-between; align-items:center; gap:8px;">'
            f'<span><b>Eşleşen Kayıt:</b> <code>{len(fdf)} / {len(df)}</code> &nbsp;|&nbsp; '
            f'<b>Ort. Total:</b> <code>{fdf["Total"].mean():.1f}</code> &nbsp;|&nbsp; '
            f'<b>Efsanevi Oranı:</b> <code>%{leg_pct:.1f}</code> ({int(fdf["Legendary"].sum())} adet)</span>'
            f'<span style="font-size:0.79rem; color:#94A3B8;">Not: 2.–4. sekmelerdeki rapor analizleri daima tam veri seti (n = 800) ile çalışır.</span>'
            f'</div>'
        )
        default_name = "Charizard" if "Charizard" in fdf["Name"].values else fdf["Name"].iloc[0]
        default_idx = fdf["Name"].tolist().index(default_name)
        chosen_poke = st.selectbox(
            "Bir Pokémon seçip istatistik kartını ve radar grafiğini inceleyin:",
            fdf["Name"].tolist(),
            index=default_idx,
        )
        p_row = fdf.loc[fdf["Name"] == chosen_poke].iloc[0]
        primary_accent = TYPE_COLORS.get(str(p_row["Type 1"]), "#38BDF8")

        outlier_flags = []
        for c in BASE_STAT_COLS:
            st_c = compute_manual_descriptive(df[c])
            if p_row[c] > st_c["upper_fence"] or p_row[c] < st_c["lower_fence"]:
                outlier_flags.append(c)

        bar_colors = {"HP": "#22C55E", "Attack": "#F97316", "Defense": "#FACC15", "Sp. Atk": "#38BDF8", "Sp. Def": "#A78BFA", "Speed": "#F472B6"}
        bars_html = "".join(
            f'<div class="stat-bar-row"><span class="stat-bar-lbl">{c}</span>'
            f'<span class="stat-bar-val">{int(p_row[c])}</span>'
            f'<div class="stat-bar-bg"><div class="stat-bar-fill" style="width:{min(100, int(p_row[c])/2.55):.1f}%; background:{bar_colors[c]};"></div></div></div>'
            for c in BASE_STAT_COLS
        )
        leg_tag = '<span class="dex-tag tag-leg">★ EFSANEVİ</span>' if p_row["Legendary"] else ""
        mega_tag = '<span class="dex-tag tag-mega">MEGA FORM</span>' if p_row["Is_Mega"] else ""
        gen_tag = f'<span class="dex-tag tag-gen">GEN {int(p_row["Generation"])}</span>'
        out_txt = f"Aykırı stat: <b>{', '.join(outlier_flags)}</b>" if outlier_flags else "Tüm temel statları IQR normal aralığında."
        artwork_id = ALT_ARTWORK_IDS.get(str(p_row["Name"]), int(p_row["#"]))
        art_url = ARTWORK_BASE_URL.format(dex_id=artwork_id)
        glow_bg = hex_to_rgba(primary_accent, 0.24)
        glow_shadow = hex_to_rgba(primary_accent, 0.42)
        alt_note = ""

        dx1, dx2 = st.columns([1.15, 1])
        with dx1:
            render_html(
                f"""
                <div class="dex-card">
                  <div class="dex-header">
                    <div style="min-width:0;">
                      <div class="dex-num">#{int(p_row['#']):03d} &nbsp;•&nbsp; TOTAL: {int(p_row['Total'])}</div>
                      <div class="dex-name">{p_row['Name']}</div>
                      <div>{type_badge_html(p_row['Type 1'])}{type_badge_html(p_row['Type 2'])}</div>
                      <div>{gen_tag}{leg_tag}{mega_tag}</div>
                    </div>
                    <div style="flex-shrink:0;">
                      <div class="dex-art-wrap" style="background: radial-gradient(circle, {glow_bg} 0%, rgba(15,23,42,0.55) 75%); box-shadow: 0 0 20px {hex_to_rgba(primary_accent, 0.2)};">
                        <img class="dex-art-img" src="{art_url}" alt="{p_row['Name']}" style="filter: drop-shadow(0 6px 12px {glow_shadow});" onerror="this.onerror=null;this.src='{POKEBALL_FALLBACK_DATA_URI}';" />
                      </div>
                      {alt_note}
                    </div>
                  </div>
                  <div style="margin-top:14px;">{bars_html}</div>
                  <div style="margin-top:12px; font-size:0.82rem; color:#94A3B8;">IQR Aykırı Kontrolü → {out_txt}</div>
                </div>
                """
            )
        with dx2:
            fig_r = plot_pokemon_radar(p_row, df, accent=primary_accent, dark=True)
            st.pyplot(fig_r)
            plt.close(fig_r)
    else:
        st.warning("Seçili filtrelere uyan Pokémon bulunamadı. Lütfen filtreleri biraz gevşetin.")

    st.divider()
    st.markdown("### Değişkenler ve Türleri")
    var_info = pd.DataFrame(
        [
            ("#", "Ayrık Sayısal / Kimlik", "Pokédex numarası (1–721; Mega/alternatif formlar aynı ID'yi paylaşır)"),
            ("Name", "Metin (Nominal)", "Pokémon adı (800 benzersiz isim)"),
            ("Type 1", "Kategorik (Nominal)", "Birincil tip (18 farklı sınıf)"),
            ("Type 2", "Kategorik (Nominal)", "İkincil tip (386 boş → 'Yok (Tek Tipli)' olarak işlendi)"),
            ("Total", "Nicel (Oran)", "6 temel istatistiğin toplamı"),
            ("HP / Attack / Defense / Sp. Atk / Sp. Def / Speed", "Nicel (Oran)", "Temel savaş istatistikleri"),
            ("Generation", "Kategorik (Ordinal)", "Nesil numarası (1–6)"),
            ("Legendary", "Kategorik (İkili)", "Efsanevi durumu (True: 65, False: 735)"),
            ("Has_Type2 / Gen_Group (Türetildi)", "Kategorik (İkili)", "Testler için ön işlemede üretilen gruplama sütunları"),
        ],
        columns=["Değişken", "Tür", "Açıklama"],
    )
    st.dataframe(var_info, hide_index=True, width="stretch")

    st.markdown("### Veri Ön İşleme ve Kalite Bulguları")
    st.info(
        f"- **Eksik değerler:** `Type 2` dışındaki hiçbir sütunda eksik değer yoktur (`{prep['other_missing']}`). "
        f"`Type 2` sütunundaki `{prep['type2_missing']}` boş hücre tek tipli Pokémon'ları temsil ettiği için "
        "`'Yok (Tek Tipli)'` etiketi ve `Has_Type2` ikili sütunu ile korunmuştur.\n"
        f"- **Alt / Mega formlar:** İsim tekrarı yoktur (`{prep['duplicate_names']}`), ancak `{prep['n_alt_forms']}` satır "
        f"aynı Pokédex numaralı Mega (`{prep['n_mega']}`) veya alternatif formlardır. Tüm testlere `n = 721` benzersiz temel form duyarlılık kontrolü eklenmiştir.\n"
        "- **Tutarlılık (checksum):** 800 satırın 799'unda `Total = 6 temel stat toplamı` tutmaktadır; "
        "yalnızca Kaggle kaynaklı `GengarMega Gengar` (#94) satırında `Total = 600`, toplam `580` (`Sp. Def = 75`) kayıtlıdır. "
        "Orijinal veriye sadık kalınarak değer değiştirilmeden raporlanmıştır."
    )
    if len(prep["mismatches"]) > 0:
        with st.expander("Tutarsız Toplam Satırını Göster"):
            st.dataframe(prep["mismatches"], hide_index=True, width="stretch")

    raw_cols = ["#", "Name", "Type 1", "Type 2", "Total", "HP", "Attack", "Defense", "Sp. Atk", "Sp. Def", "Speed", "Generation", "Legendary"]
    th1, th2 = st.columns([3, 1])
    th1.markdown(f"### Veri Tablosu ({len(fdf)} eşleşen kayıt)")
    if len(fdf) > 0:
        th2.download_button(
            "⬇️ Filtrelenmiş CSV İndir",
            data=fdf[raw_cols].to_csv(index=False).encode("utf-8-sig"),
            file_name="pokemon_filtered.csv",
            mime="text/csv",
            width="stretch",
        )
    st.dataframe(fdf[raw_cols], hide_index=True, width="stretch")

# --- TAB 2: Betimsel İstatistik & Görselleştirme -----------------------------
with tab2:
    st.markdown("### Nicel Değişkenler — Elle Formülle Hesaplanan Betimsel İstatistikler")
    desc_df = descriptive_table(df)
    st.dataframe(
        desc_df.style.format(
            {
                "Ortalama": "{:.3f}",
                "Medyan (Q2)": "{:.1f}",
                "Varyans (s²)": "{:.3f}",
                "Std. Sapma (s)": "{:.3f}",
                "Min": "{:.0f}",
                "Q1": "{:.2f}",
                "Q3": "{:.2f}",
                "Max": "{:.0f}",
                "IQR": "{:.2f}",
                "Alt Sınır": "{:.2f}",
                "Üst Sınır": "{:.2f}",
                "Çarpıklık": "{:.3f}",
            }
        ),
        hide_index=True,
        width="stretch",
    )

    with st.expander("Pandas Doğrulama Kontrolü (|Elle − Pandas|)"):
        st.dataframe(verify_descriptive_against_pandas(df), hide_index=True, width="stretch")

    st.markdown("### Değişken Bazlı Histogram, Kutu Grafiği ve Aykırı Değerler")
    sel_col = st.selectbox("İncelemek istediğiniz nicel değişken:", QUANT_COLS, index=1)
    st_sel = compute_manual_descriptive(df[sel_col])
    fig_hb = plot_histogram_and_boxplot(df, sel_col, dark=True)
    st.pyplot(fig_hb)
    plt.close(fig_hb)

    skew_desc = (
        "yaklaşık simetrik"
        if abs(st_sel["skewness"]) < 0.5
        else ("orta düzeyde sağa çarpık" if st_sel["skewness"] < 1.0 else "belirgin biçimde sağa çarpık")
        if st_sel["skewness"] > 0
        else "sola çarpık"
    )
    st.markdown(
        f'<div class="step-box"><b>Yorum ({sel_col}):</b> Ortalama <code>{st_sel["mean"]:.2f}</code>, medyan <code>{st_sel["median"]:.1f}</code>, '
        f'çarpıklık <code>g₁ = {st_sel["skewness"]:.3f}</code> (<b>{skew_desc}</b>). '
        f'IQR yöntemiyle (<code>[{st_sel["lower_fence"]:.1f}, {st_sel["upper_fence"]:.1f}]</code> dışı) '
        f'<b>{st_sel["outlier_count"]}</b> aykırı gözlem tespit edilmiştir.</div>',
        unsafe_allow_html=True,
    )
    if st_sel["outlier_count"] > 0:
        with st.expander(f"{sel_col} Aykırı Gözlemleri ({st_sel['outlier_count']} kayıt)"):
            st.dataframe(get_outlier_records(df, sel_col), hide_index=True, width="stretch")

    st.markdown("### Tüm Nicel Değişkenlerin Kutu Grafiği Özeti")
    fig_box = plot_all_boxplots(df, dark=True)
    st.pyplot(fig_box)
    plt.close(fig_box)

    st.markdown("### Kategorik Değişken Görselleştirmeleri")
    fig_cat = plot_categorical_overview(df, dark=True)
    st.pyplot(fig_cat)
    plt.close(fig_cat)

    st.markdown("### Değişkenler Arası Kovaryans ve Korelasyon")
    cov_df = compute_covariance_matrix(df)
    corr_df = compute_correlation_matrix(df)
    fig_cov = plot_covariance_and_correlation(cov_df, corr_df, dark=True)
    st.pyplot(fig_cov)
    plt.close(fig_cov)
    with st.expander("Sayısal Kovaryans Matrisini Göster"):
        st.dataframe(cov_df.style.format("{:.2f}"), width="stretch")

# --- TAB 3: Hipotez Testleri (11 Adım) ---------------------------------------
with tab3:
    test_labels = {f"{r.test_id} — {r.short_name} ({r.tail_label})": r for r in all_tests}
    chosen_label = st.selectbox("İncelemek istediğiniz hipotez testi:", list(test_labels.keys()))
    res = test_labels[chosen_label]
    a_row = next(r for r in res.alpha_decisions if abs(r["alpha"] - alpha) < 1e-9)
    sym = "t" if res.distribution == "t" else "z"
    p_str = f"{res.p_value_manual:.4f}" if res.p_value_manual >= 1e-4 else f"{res.p_value_manual:.2e}"

    st.markdown(f'<div class="section-pill">{res.test_id} • {res.tail_label}</div>', unsafe_allow_html=True)
    st.markdown(f"## {res.title}")

    col_left, col_right = st.columns([1.22, 1])
    with col_left:
        st.markdown(
            f"""
            <div class="step-box"><b>1. Araştırma Sorusu:</b> {res.research_question}</div>
            <div class="step-box"><b>2. Hipotezler:</b> &nbsp; <code>{res.h0}</code> &nbsp;|&nbsp; <code>{res.h1}</code></div>
            <div class="step-box"><b>3. Test Yönü:</b> {res.tail_label}</div>
            <div class="step-box"><b>4. Test Seçimi ve Gerekçesi:</b> {res.justification}</div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown("**5. Varsayımların İncelenmesi**")
        st.dataframe(pd.DataFrame(res.assumptions), hide_index=True, width="stretch")
        st.markdown(f"**6. Anlamlılık Düzeyi:** Seçili `α = {alpha:.2f}` *(Kenar çubuğundan canlı değiştirilebilir)*")
        st.markdown("**7. Test İstatistiği Formülü:**")
        st.latex(res.formula_latex)

    with col_right:
        render_html(
            f"""
            <div class="metric-row">
              <div class="mini-metric">
                <div class="mini-metric-lbl">{sym} (Elle)</div>
                <div class="mini-metric-val">{res.test_stat_manual:.4f}</div>
              </div>
              <div class="mini-metric">
                <div class="mini-metric-lbl">{sym} (Kütüphane)</div>
                <div class="mini-metric-val">{res.test_stat_lib:.4f}</div>
              </div>
              <div class="mini-metric gold">
                <div class="mini-metric-lbl">p-değeri</div>
                <div class="mini-metric-val">{p_str}</div>
              </div>
            </div>
            """
        )

        dec_cls = "decision-reject" if a_row["reject_by_p"] else "decision-keep"
        st.markdown(
            f'<div class="{dec_cls}">10. Karar (α = {alpha:.2f}): {a_row["decision"]}<br>'
            f'<span style="font-size:0.84rem; font-weight:500;">Kritik Değer: {a_row["crit_text"]} &nbsp;|&nbsp; Ret Bölgesi: {a_row["region_text"]}</span></div>',
            unsafe_allow_html=True,
        )
        st.caption(
            f"**Doğrulama ({res.lib_name}):** `|Δ {sym}| = {abs(res.test_stat_manual - res.test_stat_lib):.2e}`, "
            f"`|Δ p| = {abs(res.p_value_manual - res.p_value_lib):.2e}`. {res.lib_note}"
        )
        fig_ctx = plot_test_context(df, res.test_id, dark=True)
        st.pyplot(fig_ctx)
        plt.close(fig_ctx)

    st.markdown("### Teorik Dağılım Grafiği (Ret Bölgeleri, Test İstatistiği ve p-değeri Alanı)")
    fig_dist = plot_theoretical_distribution(res, alpha=alpha, dark=True)
    st.pyplot(fig_dist)
    plt.close(fig_dist)

    st.markdown(
        f"""
        <div class="step-box"><b>8–9. Kritik Değer, Ret Bölgesi ve p-değeri:</b>
        Kritik değer = <code>{a_row['crit_text']}</code>, Ret bölgesi = <code>{a_row['region_text']}</code>,
        p-değeri = <code>{p_str}</code>.</div>
        <div class="step-box"><b>10. Çift Yöntemli Karar:</b>
        Kritik değer yöntemine göre: <b>{"H₀ Reddedilir" if a_row["reject_by_crit"] else "H₀ Reddedilemez"}</b> &nbsp;|&nbsp;
        p-değeri yöntemine göre: <b>{"H₀ Reddedilir" if a_row["reject_by_p"] else "H₀ Reddedilemez"}</b> ({res.interpretation_by_alpha[alpha]})</div>
        <div class="step-box"><b>11. Araştırma Sorusu Kapsamında Yorum:</b> {res.general_interpretation}</div>
        """,
        unsafe_allow_html=True,
    )
    st.success(res.sensitivity_note)

# --- TAB 4: α Karşılaştırmalı Analiz -----------------------------------------
with tab4:
    st.markdown("### 0,01 — 0,05 — 0,10 Anlamlılık Düzeylerinde Karşılaştırmalı Karar Tablosu")
    comp_df = build_comparative_table(all_tests)

    def _color_decision(val: str) -> str:
        if val == "H₀ Reddedilir":
            return "background-color: rgba(239,68,68,0.22); color: #FCA5A5; font-weight: bold;"
        if val == "H₀ Reddedilemez":
            return "background-color: rgba(20,184,166,0.22); color: #5EEAD4; font-weight: bold;"
        return ""

    st.dataframe(
        comp_df.style.map(_color_decision, subset=["α = 0,01", "α = 0,05", "α = 0,10"]),
        hide_index=True,
        width="stretch",
    )

    st.markdown("### Anlamlılık Düzeyi (α) Değişiminin Etkisi")
    st.markdown(
        """
        <div class="step-box">
        <ul style="margin:0; padding-left:18px;">
          <li><b>α büyüdükçe (0,01 → 0,05 → 0,10)</b> ret bölgesi genişler, kritik eşik sıfıra yaklaşır ve H₀'ı reddetmek kolaylaşır; karşılığı <b>Tip I hata</b> riskinin artmasıdır.</li>
          <li><b>T2 (Tek Örneklem Oran z-testi, <code>p = 0,0385</code>):</b> <code>α = 0,01</code>'de <b>reddedilemez</b>, <code>α = 0,05</code> ve <code>0,10</code>'da <b>reddedilir</b>.</li>
          <li><b>T4 (Bağımlı t-testi, <code>p = 0,0584</code>):</b> <code>α = 0,01</code> ve <code>0,05</code>'te <b>reddedilemez</b>, yalnızca <code>α = 0,10</code> düzeyinde <b>reddedilir</b>.</li>
          <li><b>T3 (<code>p = 4,68×10⁻⁴⁷</code>):</b> Kanıt çok güçlü olduğundan tüm α'larda H₀ reddedilir.</li>
          <li><b>T1 (<code>p = 0,4119</code>) ve T5 (<code>p = 0,2243</code>):</b> Fark zayıf olduğundan tüm α düzeylerinde H₀ reddedilemez.</li>
        </ul>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("### T2 ve T4 İçin α = 0,01 / 0,05 / 0,10 Görsel Kıyaslaması")
    sens_test = st.radio("Hangi sınırda testi yan yana görmek istersiniz?", ["T2", "T4"], horizontal=True)
    target_res = all_tests[1] if sens_test == "T2" else all_tests[3]
    cols = st.columns(3)
    for col_box, a_val in zip(cols, ALPHA_LEVELS):
        with col_box:
            f = plot_theoretical_distribution(target_res, alpha=a_val, dark=True)
            st.pyplot(f)
            plt.close(f)

# --- TAB 5: Kendi Hipotezini Dene --------------------------------------------
with tab5:
    st.markdown("### 🧪 İnteraktif Hipotez Laboratuvarı")
    st.caption("Parametreleri değiştirip elle formül + SciPy/Statsmodels doğrulamasını ve teorik dağılım grafiğini anında test edin.")
    choice = st.selectbox(
        "Test Türü:",
        [
            "Tek Örneklem t-Testi",
            "Tek Örneklem Oran z-Testi",
            "Bağımsız İki Örneklem t-Testi",
            "Bağımlı İki Örneklem t-Testi",
            "İki Örneklem Oran z-Testi",
        ],
    )
    tail_opts = {"Çift Yönlü (≠)": "two-sided", "Sol Kuyruk (<)": "less", "Sağ Kuyruk (>)": "greater"}

    if choice == "Tek Örneklem t-Testi":
        cc1, cc2, cc3 = st.columns(3)
        c_col = cc1.selectbox("Değişken:", QUANT_COLS, index=1)
        c_mu = cc2.number_input("Referans μ₀:", value=70.0, step=5.0)
        c_tail = tail_opts[cc3.selectbox("Yön:", list(tail_opts.keys()), index=0)]
        custom_res = run_test_1_one_sample_t(df, col=c_col, mu0=c_mu, tail=c_tail)
    elif choice == "Tek Örneklem Oran z-Testi":
        cc1, cc2, cc3 = st.columns(3)
        c_col = cc1.selectbox("İkili Özellik:", ["Legendary", "Has_Type2"], index=0)
        c_p0 = cc2.slider("Referans Oran p₀:", 0.05, 0.90, 0.10, 0.05)
        c_tail = tail_opts[cc3.selectbox("Yön:", list(tail_opts.keys()), index=1)]
        custom_res = run_test_2_one_prop_z(df, col=c_col, p0=c_p0, tail=c_tail)
    elif choice == "Bağımsız İki Örneklem t-Testi":
        cc1, cc2, cc3, cc4 = st.columns(4)
        c_val = cc1.selectbox("Nicel Özellik:", QUANT_COLS, index=0)
        c_grp = cc2.selectbox("Gruplama:", ["Legendary (Efsanevi vs Normal)", "Çift Tipli vs Tek Tipli", "Gen 1–3 vs Gen 4–6"])
        c_welch = cc3.checkbox("Welch (eşit olmayan varyans)", value=True)
        c_tail = tail_opts[cc4.selectbox("Yön:", list(tail_opts.keys()), index=2)]
        if c_grp.startswith("Legendary"):
            custom_res = run_test_3_indep_two_sample_t(df, "Legendary", True, False, "Efsanevi", "Normal", c_val, c_tail, c_welch)
        elif c_grp.startswith("Çift"):
            custom_res = run_test_3_indep_two_sample_t(df, "Has_Type2", True, False, "Çift Tipli", "Tek Tipli", c_val, c_tail, c_welch)
        else:
            custom_res = run_test_3_indep_two_sample_t(df, "Gen_Group", "Gen 1–3", "Gen 4–6", "Gen 1–3", "Gen 4–6", c_val, c_tail, c_welch)
    elif choice == "Bağımlı İki Örneklem t-Testi":
        cc1, cc2, cc3 = st.columns(3)
        c1 = cc1.selectbox("1. Ölçüm:", BASE_STAT_COLS, index=2)
        c2 = cc2.selectbox("2. Ölçüm:", BASE_STAT_COLS, index=4)
        c_tail = tail_opts[cc3.selectbox("Yön:", list(tail_opts.keys()), index=0)]
        if c1 == c2:
            st.warning("Lütfen birbirinden farklı iki ölçüm sütunu seçin.")
            st.stop()
        custom_res = run_test_4_paired_t(df, col1=c1, col2=c2, tail=c_tail)
    else:
        cc1, cc2 = st.columns(2)
        c_target = cc1.selectbox("Oranı Karşılaştırılan Özellik:", ["Has_Type2", "Legendary"], index=0)
        c_tail = tail_opts[cc2.selectbox("Yön:", list(tail_opts.keys()), index=0)]
        custom_res = run_test_5_two_prop_z(df, target_col=c_target, tail=c_tail)

    c_row = next(r for r in custom_res.alpha_decisions if abs(r["alpha"] - alpha) < 1e-9)
    c_sym = "t" if custom_res.distribution == "t" else "z"
    c_p_str = (
        f"{custom_res.p_value_manual:.4f}"
        if custom_res.p_value_manual >= 1e-4
        else f"{custom_res.p_value_manual:.3e}"
    )
    c_dec_cls = "decision-reject" if c_row["reject_by_p"] else "decision-keep"

    f_c = plot_theoretical_distribution(custom_res, alpha=alpha, dark=True)
    st.pyplot(f_c)
    plt.close(f_c)

    st.markdown(
        f'<div class="step-box"><b>{custom_res.title}</b> &nbsp;|&nbsp; '
        f'<code>{custom_res.h0}</code> &nbsp;|&nbsp; <code>{custom_res.h1}</code> ({custom_res.tail_label})<br>'
        f'<b>{c_sym} (Elle):</b> <code>{custom_res.test_stat_manual:.4f}</code> &nbsp;|&nbsp; '
        f'<b>{c_sym} (Kütüphane):</b> <code>{custom_res.test_stat_lib:.4f}</code> &nbsp;|&nbsp; '
        f'<b>|Δ {c_sym}|:</b> <code>{abs(custom_res.test_stat_manual - custom_res.test_stat_lib):.2e}</code> &nbsp;|&nbsp; '
        f'<b>p-değeri:</b> <code>{c_p_str}</code></div>'
        f'<div class="{c_dec_cls}">Karar (α = {alpha:.2f}): {c_row["decision"]}<br>'
        f'<span style="font-size:0.84rem; font-weight:500;">'
        f'Kritik Değer: {c_row["crit_text"]} &nbsp;|&nbsp; Ret Bölgesi: {c_row["region_text"]}<br>'
        f'{custom_res.interpretation_by_alpha[alpha]}</span></div>',
        unsafe_allow_html=True,
    )
    st.info(custom_res.general_interpretation)
    st.success(custom_res.sensitivity_note)

# --- TAB 6: Proje Ekibi & Mini Savaş Arenası --------------------------------
with tab6:
    st.markdown('<div class="section-pill">BLM2011 Proje Ekibi</div>', unsafe_allow_html=True)
    st.markdown("### 👥 Eğitmenler ve Katkı Dağılımı")

    team_members = [
        {
            "name": "Yağmur Cüre",
            "id": "24011026",
            "poke": "MewtwoMega Mewtwo X",
            "accent": "#F472B6",
            "role": "Üye 1 • %50 Katkı",
            "tasks": "Veri seti seçimi ve ön işleme, betimsel istatistikler, T1–T3 hipotez testlerinin elle formül kodlaması, rapor ve video sunumu.",
        },
        {
            "name": "Bilgehan Taşdelen",
            "id": "24011012",
            "poke": "RayquazaMega Rayquaza",
            "accent": "#34D399",
            "role": "Üye 2 • %50 Katkı",
            "tasks": "Veri görselleştirmeleri, T4–T5 testleri ve kütüphane doğrulamaları, PokéStat Lab arayüzü, rapor düzenleme ve video sunumu.",
        },
    ]

    tc1, tc2 = st.columns(2)
    for col_box, m in zip([tc1, tc2], team_members):
        m_row = df.loc[df["Name"] == m["poke"]].iloc[0]
        art_id = ALT_ARTWORK_IDS.get(m["poke"], int(m_row["#"]))
        m_art = ARTWORK_BASE_URL.format(dex_id=art_id)
        acc = m["accent"]
        with col_box:
            render_html(
                f"""
                <div class="dex-card" style="border-top: 3.5px solid {acc}; margin-bottom:14px; min-height:224px; display:flex; flex-direction:column; justify-content:space-between;">
                  <div class="dex-header">
                    <div style="min-width:0;">
                      <div class="dex-num" style="color:{acc};">ÖĞRENCİ NO: {m['id']} &nbsp;•&nbsp; {m['role']}</div>
                      <div class="dex-name" style="margin-bottom:4px;">{m['name']}</div>
                      <div style="font-size:0.86rem; color:#CBD5E1; margin-bottom:6px;">
                        Partner: <b>{m['poke']}</b> <span style="color:#94A3B8;">(Total: {int(m_row['Total'])})</span>
                      </div>
                      <div>{type_badge_html(m_row['Type 1'])}{type_badge_html(m_row['Type 2'])}</div>
                      <div><span class="dex-tag tag-leg">★ EFSANEVİ</span><span class="dex-tag tag-mega">MEGA FORM</span></div>
                    </div>
                    <div class="dex-art-wrap" style="background: radial-gradient(circle, {hex_to_rgba(acc, 0.25)} 0%, rgba(15,23,42,0.55) 75%); box-shadow: 0 0 20px {hex_to_rgba(acc, 0.22)};">
                      <img class="dex-art-img" src="{m_art}" alt="{m['poke']}" style="filter: drop-shadow(0 6px 12px {hex_to_rgba(acc, 0.45)});" />
                    </div>
                  </div>
                  <div style="margin-top:12px; font-size:0.84rem; color:#94A3B8; line-height:1.45;">
                    <b style="color:#E2E8F0;">Sorumluluklar:</b> {m['tasks']}
                  </div>
                </div>
                """
            )

    st.markdown("### ⚔️ Final Gösterisi — Mega Karşılaşma")
    mewtwo_url = ARTWORK_BASE_URL.format(dex_id=ALT_ARTWORK_IDS["MewtwoMega Mewtwo X"])
    rayquaza_url = ARTWORK_BASE_URL.format(dex_id=ALT_ARTWORK_IDS["RayquazaMega Rayquaza"])

    arena_html = f"""
    <!DOCTYPE html>
    <html lang="tr">
    <head>
    <meta charset="UTF-8">
    <style>
      * {{ box-sizing: border-box; font-family: "Segoe UI", system-ui, sans-serif; }}
      body {{ margin: 0; padding: 0; background: transparent; color: #E2E8F0; overflow: hidden; }}
      .arena-shell {{
        width: 100%;
        background: radial-gradient(circle at 50% 45%, #1E293B 0%, #0D1526 62%, #070C16 100%);
        border: 1px solid #2A3F63;
        border-radius: 16px;
        padding: 16px 20px 16px 20px;
        box-shadow: 0 12px 32px rgba(0,0,0,0.42);
        position: relative;
        overflow: hidden;
      }}
      .arena-top {{
        display: flex; justify-content: space-between; align-items: center; gap: 10px;
        margin-bottom: 10px; position: relative; z-index: 4;
      }}
      .hud-card {{
        background: rgba(15,23,42,0.82); border: 1px solid #334155; border-radius: 10px;
        padding: 7px 11px; flex: 1; min-width: 0;
      }}
      .hud-name {{ font-size: 0.84rem; font-weight: 800; color: #F8FAFC; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }}
      .hud-sub {{ font-size: 0.72rem; color: #94A3B8; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }}
      .hp-bar {{ height: 7px; background: #1E293B; border-radius: 999px; margin-top: 5px; overflow: hidden; }}
      .hp-fill-l {{ height: 100%; width: 100%; background: linear-gradient(90deg, #EC4899, #A855F7); border-radius: 999px; }}
      .hp-fill-r {{ height: 100%; width: 100%; background: linear-gradient(90deg, #10B981, #38BDF8); border-radius: 999px; }}

      /* Sahne & Savaşçılar */
      .stage {{
        position: relative;
        height: 256px;
        border-radius: 12px;
        background:
          radial-gradient(ellipse at 50% 88%, rgba(56,189,248,0.16) 0%, transparent 62%),
          linear-gradient(180deg, rgba(15,23,42,0.22) 0%, rgba(15,23,42,0.78) 100%);
        border: 1px solid rgba(51,65,85,0.65);
        overflow: hidden;
      }}
      .arena-dim {{
        position: absolute; inset: 0; background: rgba(4, 7, 15, 0.55); opacity: 0;
        pointer-events: none; z-index: 2;
      }}
      .running .arena-dim {{ animation: climaxDim 1.4s ease 3.30s forwards; }}
      @keyframes climaxDim {{
        0% {{ opacity: 0; }}
        40% {{ opacity: 1; }}
        95% {{ opacity: 1; }}
        100% {{ opacity: 0; }}
      }}
      .grid-floor {{
        position: absolute; bottom: 0; left: 0; right: 0; height: 78px;
        background-image:
          linear-gradient(rgba(56,189,248,0.14) 1px, transparent 1px),
          linear-gradient(90deg, rgba(56,189,248,0.14) 1px, transparent 1px);
        background-size: 36px 18px;
        transform: perspective(260px) rotateX(48deg);
        transform-origin: bottom center;
        opacity: 0.85;
      }}
      .fighter {{
        position: absolute; bottom: 24px; width: 168px; height: 168px;
        display: flex; align-items: flex-end; justify-content: center;
        z-index: 3;
      }}
      .fighter img {{
        max-width: 156px; max-height: 156px; object-fit: contain;
        animation: idleFloat 2.8s ease-in-out infinite;
      }}
      .fighter.left {{ left: 38px; }}
      .fighter.left img {{
        transform: scaleX(-1);
        filter: drop-shadow(0 10px 18px rgba(232,121,249,0.52));
        animation-name: idleFloatLeft;
      }}
      .fighter.right {{ right: 38px; }}
      .fighter.right img {{
        filter: drop-shadow(0 10px 18px rgba(52,211,153,0.52));
        animation-delay: 0.4s;
      }}
      @keyframes idleFloat {{
        0%, 100% {{ transform: translateY(0); }}
        50% {{ transform: translateY(-8px); }}
      }}
      @keyframes idleFloatLeft {{
        0%, 100% {{ transform: scaleX(-1) translateY(0); }}
        50% {{ transform: scaleX(-1) translateY(-8px); }}
      }}

      /* Gerçek anime koreografisi: Mewtwo X (Teleport kaçış) & Rayquaza (Hava sıyrılışı) */
      .running .fighter.left {{ animation: mewtwoScript 5.2s ease both; }}
      .running .fighter.right {{ animation: rayquazaScript 5.2s ease both; }}

      @keyframes mewtwoScript {{
        0%   {{ transform: translate(0, 0) scale(1); opacity: 1; filter: brightness(1); }}
        6%   {{ transform: translate(18px, 0) scale(1.04); filter: brightness(1.3); }}      /* 0.3s: Psystrike atışı */
        12%  {{ transform: translate(0, 0) scale(1); filter: brightness(1); }}
        33%  {{ transform: translate(0, 0); opacity: 1; }}
        36%  {{ transform: translate(-12px, -6px) scale(0.9); opacity: 0.2; filter: hue-rotate(35deg) brightness(2); }} /* Teleport! */
        39%  {{ transform: translate(6px, -62px) scale(1.04); opacity: 1; filter: brightness(1.25); }}
        45%  {{ transform: translate(0, 0); opacity: 1; filter: brightness(1); }}
        48%  {{ transform: translate(22px, -18px) scale(1.05); filter: brightness(1.35); }}  /* Aura Sphere atışı */
        54%  {{ transform: translate(0, 0); filter: brightness(1); }}
        59%  {{ transform: translate(-20px, 12px) scale(0.96); opacity: 0.45; }}           /* Kıl payı sıyrılma */
        64%  {{ transform: translate(0, 0); opacity: 1; }}
        70%  {{ transform: translate(-10px, -8px) scale(1.08); filter: brightness(1.6) drop-shadow(0 0 18px #E879F9); }} /* Max aura */
        76%  {{ transform: translate(34px, -4px) scale(1.1); filter: brightness(1.75); }}  /* Final atış */
        89%  {{ transform: translate(-22px, 6px) rotate(-5deg) scale(1); filter: brightness(1.2); }} /* Geri tepme */
        100% {{ transform: translate(0, 0) rotate(0deg) scale(1); filter: brightness(1); }}
      }}

      @keyframes rayquazaScript {{
        0%   {{ transform: translate(0, 0) scale(1); opacity: 1; filter: brightness(1); }}
        13%  {{ transform: translate(0, 0); }}
        17%  {{ transform: translate(-10px, -66px) rotate(-11deg) scale(1.04); filter: brightness(1.25); }} /* Havaya sıyrılış */
        23%  {{ transform: translate(0, 0) rotate(0deg); filter: brightness(1); }}
        26%  {{ transform: translate(-24px, -10px) scale(1.05); filter: brightness(1.35); }} /* Draco Meteor atışı */
        32%  {{ transform: translate(0, 0); filter: brightness(1); }}
        49%  {{ transform: translate(0, 0); }}
        52%  {{ transform: translate(12px, 20px) rotate(8deg) scale(0.98); filter: brightness(1.2); }} /* Aşağı dalış kaçışı */
        56%  {{ transform: translate(-26px, -6px) rotate(-4deg) scale(1.05); filter: brightness(1.4); }} /* Hyper Beam */
        63%  {{ transform: translate(0, 0) rotate(0deg); filter: brightness(1); }}
        70%  {{ transform: translate(10px, -12px) scale(1.08); filter: brightness(1.6) drop-shadow(0 0 18px #34D399); }} /* Max aura */
        76%  {{ transform: translate(-34px, -6px) scale(1.1); filter: brightness(1.75); }} /* Final Dragon Ascent */
        89%  {{ transform: translate(22px, 6px) rotate(5deg) scale(1); filter: brightness(1.2); }} /* Geri tepme */
        100% {{ transform: translate(0, 0) rotate(0deg) scale(1); filter: brightness(1); }}
      }}

      .vs-badge {{
        position: absolute; top: 50%; left: 50%; transform: translate(-50%, -50%);
        font-size: 2.3rem; font-weight: 900; letter-spacing: 2px;
        color: #FACC15; text-shadow: 0 0 18px rgba(250,204,21,0.65);
        z-index: 2; transition: opacity 0.25s ease;
      }}

      /* Anlık kaçış etiketleri */
      .callout {{
        position: absolute; padding: 3px 10px; border-radius: 999px;
        font-size: 0.78rem; font-weight: 900; letter-spacing: 0.5px;
        opacity: 0; z-index: 6; pointer-events: none;
        background: rgba(15,23,42,0.9);
      }}
      .c-dodge-r {{ top: 20px; right: 56px; color: #6EE7B7; border: 1.5px solid #34D399; }}
      .c-dodge-l {{ top: 20px; left: 56px; color: #F9A8D4; border: 1.5px solid #E879F9; }}
      .c-dodge-r2 {{ bottom: 18px; right: 62px; color: #7DD3FC; border: 1.5px solid #38BDF8; }}
      .c-dodge-l2 {{ bottom: 18px; left: 56px; color: #FDE047; border: 1.5px solid #FACC15; }}

      .running .c-dodge-r  {{ animation: popTag 0.75s ease 0.85s forwards; }}
      .running .c-dodge-l  {{ animation: popTag 0.75s ease 1.88s forwards; }}
      .running .c-dodge-r2 {{ animation: popTag 0.70s ease 2.68s forwards; }}
      .running .c-dodge-l2 {{ animation: popTag 0.70s ease 3.05s forwards; }}
      @keyframes popTag {{
        0% {{ opacity: 0; transform: translateY(8px) scale(0.75); }}
        25% {{ opacity: 1; transform: translateY(0) scale(1.06); }}
        80% {{ opacity: 1; transform: translateY(-4px) scale(1); }}
        100% {{ opacity: 0; transform: translateY(-10px) scale(0.95); }}
      }}

      /* Enerji topları */
      .orb {{
        position: absolute; border-radius: 50%; opacity: 0; z-index: 5; pointer-events: none;
        transform: translate(-50%, -50%);
      }}
      .orb-psy {{
        width: 26px; height: 26px;
        background: radial-gradient(circle, #FFFFFF 0%, #F472B6 42%, #9333EA 82%, transparent 100%);
        box-shadow: 0 0 22px 8px rgba(232,121,249,0.85), -32px 0 22px rgba(168,85,247,0.55);
      }}
      .orb-dra {{
        width: 26px; height: 26px;
        background: radial-gradient(circle, #FFFFFF 0%, #6EE7B7 42%, #0EA5E9 82%, transparent 100%);
        box-shadow: 0 0 22px 8px rgba(52,211,153,0.85), 32px 0 22px rgba(56,189,248,0.55);
      }}
      .orb-big {{ width: 42px; height: 42px; }}

      /* 1. Tur: Psystrike sağa gider, Rayquaza yukarı zıplar */
      .running .shot-1 {{ animation: shot1 0.80s linear 0.35s forwards; }}
      @keyframes shot1 {{
        0%   {{ left: 21%; top: 60%; opacity: 0; transform: translate(-50%,-50%) scale(0.5); }}
        15%  {{ opacity: 1; transform: translate(-50%,-50%) scale(1.1); }}
        100% {{ left: 108%; top: 64%; opacity: 1; transform: translate(-50%,-50%) scale(1.1); }}
      }}
      /* 2. Tur: Draco Meteor sola çapraz iner, Mewtwo teleportla kaçar */
      .running .shot-2 {{ animation: shot2 0.80s linear 1.38s forwards; }}
      @keyframes shot2 {{
        0%   {{ left: 79%; top: 44%; opacity: 0; transform: translate(-50%,-50%) scale(0.5); }}
        15%  {{ opacity: 1; transform: translate(-50%,-50%) scale(1.15); }}
        100% {{ left: -8%; top: 72%; opacity: 1; transform: translate(-50%,-50%) scale(1.1); }}
      }}
      /* 3. Tur: Aura Sphere yukarıdan geçer (Rayquaza eğilir) */
      .running .shot-3 {{ animation: shot3 0.62s linear 2.42s forwards; }}
      @keyframes shot3 {{
        0%   {{ left: 22%; top: 46%; opacity: 0; transform: translate(-50%,-50%) scale(0.55); }}
        18%  {{ opacity: 1; transform: translate(-50%,-50%) scale(1.05); }}
        100% {{ left: 108%; top: 28%; opacity: 1; transform: translate(-50%,-50%) scale(1.05); }}
      }}
      /* 4. Tur: Hyper Beam aşağıdan geçer (Mewtwo kıl payı sıyrılır) */
      .running .shot-4 {{ animation: shot4 0.62s linear 2.84s forwards; }}
      @keyframes shot4 {{
        0%   {{ left: 78%; top: 56%; opacity: 0; transform: translate(-50%,-50%) scale(0.55); }}
        18%  {{ opacity: 1; transform: translate(-50%,-50%) scale(1.12); }}
        100% {{ left: -8%; top: 54%; opacity: 1; transform: translate(-50%,-50%) scale(1.12); }}
      }}
      /* 5. Tur (FİNAL): Dev çarpışma! */
      .running .final-l {{ animation: finalLeft 0.72s cubic-bezier(0.32, 0.04, 0.7, 0.25) 3.92s forwards; }}
      .running .final-r {{ animation: finalRight 0.72s cubic-bezier(0.32, 0.04, 0.7, 0.25) 3.92s forwards; }}
      @keyframes finalLeft {{
        0%   {{ left: 22%; top: 52%; opacity: 0; transform: translate(-50%,-50%) scale(0.55); }}
        18%  {{ opacity: 1; transform: translate(-50%,-50%) scale(1.18); }}
        100% {{ left: 50%; top: 52%; opacity: 1; transform: translate(-50%,-50%) scale(1.48); }}
      }}
      @keyframes finalRight {{
        0%   {{ left: 78%; top: 52%; opacity: 0; transform: translate(-50%,-50%) scale(0.55); }}
        18%  {{ opacity: 1; transform: translate(-50%,-50%) scale(1.18); }}
        100% {{ left: 50%; top: 52%; opacity: 1; transform: translate(-50%,-50%) scale(1.48); }}
      }}

      /* Sarsıntı, flaş ve çift şok dalgası */
      .running .stage {{ animation: shake 0.48s ease 4.62s; }}
      @keyframes shake {{
        0%, 100% {{ transform: translate(0, 0); }}
        18% {{ transform: translate(-10px, 5px); }}
        36% {{ transform: translate(10px, -6px); }}
        54% {{ transform: translate(-7px, -4px); }}
        72% {{ transform: translate(6px, 4px); }}
      }}
      .flash {{
        position: absolute; inset: 0; background: #FFFFFF; opacity: 0; z-index: 6; pointer-events: none;
      }}
      .running .flash {{ animation: boomFlash 0.58s ease-out 4.62s forwards; }}
      @keyframes boomFlash {{
        0% {{ opacity: 0; }}
        18% {{ opacity: 0.95; }}
        100% {{ opacity: 0; }}
      }}
      .shockwave, .shockwave-2 {{
        position: absolute; top: 52%; left: 50%; width: 20px; height: 20px;
        border-radius: 50%; border: 4px solid #FACC15; opacity: 0; z-index: 5;
        transform: translate(-50%, -50%); pointer-events: none;
      }}
      .running .shockwave {{ animation: ringExpand 0.78s ease-out 4.62s forwards; }}
      .running .shockwave-2 {{ animation: ringExpand2 0.85s ease-out 4.72s forwards; }}
      @keyframes ringExpand {{
        0% {{ width: 20px; height: 20px; opacity: 1; border-color: #FFFFFF; }}
        50% {{ border-color: #FACC15; }}
        100% {{ width: 460px; height: 460px; opacity: 0; border-color: #EF4444; }}
      }}
      @keyframes ringExpand2 {{
        0% {{ width: 16px; height: 16px; opacity: 0.9; border-color: #38BDF8; }}
        100% {{ width: 390px; height: 390px; opacity: 0; border-color: #E879F9; }}
      }}

      .particle {{
        position: absolute; top: 52%; left: 50%; width: 9px; height: 9px; border-radius: 50%;
        opacity: 0; z-index: 6; pointer-events: none;
      }}
      .running .particle {{ animation: burst 0.92s cubic-bezier(0.15, 0.8, 0.35, 1) 4.63s forwards; }}
      @keyframes burst {{
        0% {{ transform: translate(-50%, -50%) scale(1.2); opacity: 1; }}
        100% {{ transform: translate(calc(-50% + var(--dx)), calc(-50% + var(--dy))) scale(0.15); opacity: 0; }}
      }}

      /* Sonuç kartı */
      .result-overlay {{
        position: absolute; inset: 0; display: flex; flex-direction: column;
        align-items: center; justify-content: center; text-align: center;
        z-index: 7; pointer-events: none; opacity: 0;
        background: radial-gradient(circle, rgba(15,23,42,0.88) 0%, rgba(15,23,42,0.45) 75%, transparent 100%);
      }}
      .running .result-overlay {{ animation: popResult 0.58s cubic-bezier(0.22, 1.38, 0.5, 1) 4.92s forwards; }}
      @keyframes popResult {{
        0% {{ opacity: 0; transform: scale(0.32); }}
        100% {{ opacity: 1; transform: scale(1); }}
      }}
      .score-num {{
        font-size: 4.5rem; font-weight: 900; line-height: 0.95;
        background: linear-gradient(180deg, #FEF08A 0%, #FACC15 48%, #F97316 100%);
        -webkit-background-clip: text; -webkit-text-fill-color: transparent;
        filter: drop-shadow(0 0 22px rgba(250,204,21,0.72));
      }}
      .score-tag {{
        margin-top: 6px; font-size: 1.28rem; font-weight: 800; color: #FFFFFF;
        text-shadow: 0 2px 12px rgba(0,0,0,0.85);
      }}
      .score-sub {{
        margin-top: 4px; font-size: 0.85rem; color: #7DD3FC; font-weight: 600;
        background: rgba(15,23,42,0.84); border: 1px solid rgba(56,189,248,0.45);
        padding: 3px 12px; border-radius: 999px;
      }}

      .controls {{
        display: flex; justify-content: space-between; align-items: center; gap: 12px;
        margin-top: 12px;
      }}
      .log-box {{
        flex: 1; background: #0B1220; border: 1px solid #24344D; border-left: 4px solid #FACC15;
        border-radius: 8px; padding: 9px 14px; font-size: 0.88rem; color: #E2E8F0; font-weight: 600;
      }}
      .btn-battle {{
        background: linear-gradient(90deg, #EF4444 0%, #DC2626 100%);
        color: #FFFFFF; border: none; border-radius: 10px; padding: 10px 22px;
        font-size: 0.92rem; font-weight: 800; cursor: pointer;
        box-shadow: 0 4px 16px rgba(239,68,68,0.45);
        transition: transform 0.15s ease, box-shadow 0.15s ease;
        white-space: nowrap;
      }}
      .btn-battle:hover {{ transform: translateY(-1px); box-shadow: 0 6px 20px rgba(239,68,68,0.65); }}
      .btn-battle:active {{ transform: scale(0.97); }}
    </style>
    </head>
    <body>
      <div class="arena-shell" id="arena">
        <div class="arena-top">
          <div class="hud-card">
            <div class="hud-name">Yağmur Cüre (24011026)</div>
            <div class="hud-sub">MewtwoMega Mewtwo X • BST 780</div>
            <div class="hp-bar"><div class="hp-fill-l"></div></div>
          </div>
          <div style="font-size:0.72rem; color:#FACC15; font-weight:800; letter-spacing:0.5px; text-transform:uppercase; text-align:center; white-space:nowrap; padding:0 4px;">
            BLM2011<br>ARENA
          </div>
          <div class="hud-card" style="text-align:right;">
            <div class="hud-name">Bilgehan Taşdelen (24011012)</div>
            <div class="hud-sub">RayquazaMega Rayquaza • BST 780</div>
            <div class="hp-bar"><div class="hp-fill-r"></div></div>
          </div>
        </div>

        <div class="stage" id="stage">
          <div class="arena-dim"></div>
          <div class="grid-floor"></div>
          <div class="vs-badge" id="vsBadge">VS</div>
          <div class="fighter left"><img src="{mewtwo_url}" alt="Mega Mewtwo X" /></div>
          <div class="fighter right"><img src="{rayquaza_url}" alt="Mega Rayquaza" /></div>

          <div class="orb orb-psy shot-1"></div>
          <div class="orb orb-dra shot-2"></div>
          <div class="orb orb-psy shot-3"></div>
          <div class="orb orb-dra shot-4"></div>
          <div class="orb orb-psy orb-big final-l"></div>
          <div class="orb orb-dra orb-big final-r"></div>

          <div class="callout c-dodge-r">KAÇTI! ↑</div>
          <div class="callout c-dodge-l">TELEPORT! ⚡</div>
          <div class="callout c-dodge-r2">SIYRILDI! ↓</div>
          <div class="callout c-dodge-l2">KIL PAYI!</div>

          <div class="shockwave"></div>
          <div class="shockwave-2"></div>
          <div class="flash"></div>
          <div id="sparks"></div>
          <div class="result-overlay">
            <div class="score-num">100</div>
            <div class="score-tag">Süper Etkili Proje! Tam 100’lük!</div>
            <div class="score-sub">Yağmur Cüre &amp; Bilgehan Taşdelen • BLM2011</div>
          </div>
        </div>

        <div class="controls">
          <div class="log-box" id="logBox">Karşılaşmaya hazır! Mega düello için butona basın.</div>
          <button class="btn-battle" id="battleBtn" onclick="startBattle()">⚔️ Savaşı Başlat</button>
        </div>
      </div>

      <script>
        const sparksEl = document.getElementById('sparks');
        const colors = ['#FACC15', '#F472B6', '#38BDF8', '#34D399', '#FFFFFF', '#FB923C', '#C084FC'];
        for (let i = 0; i < 36; i++) {{
          const angle = (Math.PI * 2 * i) / 36;
          const dist = 95 + (i % 4) * 42;
          const p = document.createElement('div');
          p.className = 'particle';
          p.style.background = colors[i % colors.length];
          p.style.boxShadow = '0 0 11px ' + colors[i % colors.length];
          p.style.setProperty('--dx', Math.round(Math.cos(angle) * dist) + 'px');
          p.style.setProperty('--dy', Math.round(Math.sin(angle) * dist) + 'px');
          sparksEl.appendChild(p);
        }}

        let timers = [];
        function startBattle() {{
          const arena = document.getElementById('arena');
          const logBox = document.getElementById('logBox');
          const vsBadge = document.getElementById('vsBadge');
          const btn = document.getElementById('battleBtn');

          timers.forEach(clearTimeout);
          timers = [];

          arena.classList.remove('running');
          vsBadge.style.opacity = '1';
          void arena.offsetWidth;

          arena.classList.add('running');
          btn.textContent = '🔄 Tekrar İzle';
          vsBadge.style.opacity = '0';
          logBox.textContent = 'Mewtwo X Psystrike fırlattı!';

          timers.push(setTimeout(() => {{
            logBox.textContent = 'Mega Rayquaza havalanıp kaçtı! Şimdi Draco Meteor!';
          }}, 880));

          timers.push(setTimeout(() => {{
            logBox.textContent = 'Mewtwo X Teleport ile sıyrıldı!';
          }}, 1880));

          timers.push(setTimeout(() => {{
            logBox.textContent = 'Aura Sphere ve Hyper Beam peş peşe! İkisi de kıl payı kaçtı!';
          }}, 2400));

          timers.push(setTimeout(() => {{
            logBox.textContent = 'Son hamle! İki efsanevi tüm gücünü topluyor...';
          }}, 3320));

          timers.push(setTimeout(() => {{
            logBox.textContent = 'Psystrike vs. Dragon Ascent — ORTADA BULUŞUYORLAR!';
          }}, 3940));

          timers.push(setTimeout(() => {{
            logBox.textContent = '💥 ÇARPIŞMA! İnanılmaz bir patlama!';
          }}, 4620));

          timers.push(setTimeout(() => {{
            logBox.textContent = '✨ Süper Etkili Proje! Tam 100’lük!';
          }}, 4960));
        }}
      </script>
    </body>
    </html>
    """
    st.iframe(arena_html, width="stretch", height=472)
