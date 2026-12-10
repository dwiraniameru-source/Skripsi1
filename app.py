"""Aplikasi Streamlit: prediksi dan interpretasi TPT kabupaten/kota di Pulau Jawa.

Menjalankan:  streamlit run app.py
Membutuhkan folder `artefak/` (hasil Bagian 7 notebook) di samping berkas ini, atau set TPT_ARTEFAK=/jalur/ke/artefak.
"""
import itertools, json, math, os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

# ----------------------------------------------------------------------------------------------
# Konfigurasi halaman dan gaya
# ----------------------------------------------------------------------------------------------
st.set_page_config(page_title="Prediksi TPT Pulau Jawa", page_icon="📈", layout="wide", initial_sidebar_state="collapsed")

_DIR = Path(__file__).parent
ARTEFAK = Path(os.environ.get("TPT_ARTEFAK", _DIR / "artefak" if (_DIR / "artefak" / "meta.json").exists() else _DIR))
BIRU, ORANYE, AQUA, ABU, ABU_MUDA = "#257de0", "#f47230", "#00b894", "#8a96a3", "#c9d1d9"
WARNA_MODEL = {"Linear Regression": BIRU, "Random Forest": AQUA, "XGBoost": ORANYE,
               "Pembanding rata-rata": ABU, "Pembanding persistensi": ABU_MUDA}
INK, INK2, GARIS = "#1b2430", "#5b6673", "#e3e8ee"

st.markdown(f"""
<style>
  .block-container {{ padding-top: 1.6rem; padding-bottom: 3rem; max-width: 1280px; }}
  h1, h2, h3 {{ color: {INK}; letter-spacing: -0.01em; }}
  .hero {{ background: linear-gradient(120deg, #0f2a47 0%, #1b4a7a 55%, #257de0 100%); color: #fff; padding: 1.5rem 1.8rem;
           border-radius: 16px; margin-bottom: 1.1rem; }}
  .hero h1 {{ color: #fff; font-size: 1.75rem; margin: 0 0 .25rem 0; }}
  .hero p  {{ color: #dbe8f6; margin: 0; font-size: .95rem; line-height: 1.5; }}
  .hero .tag {{ display:inline-block; background: rgba(255,255,255,.16); border-radius: 999px; padding: .12rem .7rem; margin: .7rem .4rem 0 0; font-size: .78rem; }}
  .kartu {{ background: #fff; border: 1px solid {GARIS}; border-radius: 14px; padding: .95rem 1.1rem; min-height: 128px; height: 100%; box-shadow: 0 1px 2px rgba(16,24,40,.04); }}
  .kartu .lbl {{ font-size: .72rem; letter-spacing: .06em; text-transform: uppercase; color: {INK2}; font-weight: 600; }}
  .kartu .val {{ font-size: 1.7rem; font-weight: 700; color: {INK}; line-height: 1.15; margin-top: .2rem; }}
  .kartu .sub {{ font-size: .8rem; color: {INK2}; margin-top: .25rem; }}
  .catatan {{ border-left: 4px solid {BIRU}; background: #f1f7fe; padding: .7rem 1rem; border-radius: 0 10px 10px 0; color: {INK}; font-size: .9rem; margin: .6rem 0; }}
  .peringatan {{ border-left: 4px solid {ORANYE}; background: #fff5ee; padding: .7rem 1rem; border-radius: 0 10px 10px 0; color: {INK}; font-size: .9rem; margin: .6rem 0; }}
  .stTabs [data-baseweb="tab-list"] {{ gap: .25rem; border-bottom: 1px solid {GARIS}; }}
  .stTabs [data-baseweb="tab"] {{ padding: .55rem 1rem; font-weight: 600; color: {INK2}; }}
  .stTabs [aria-selected="true"] {{ color: {BIRU}; }}
  div[data-testid="stMetric"] {{ background:#fff; border:1px solid {GARIS}; border-radius:12px; padding:.7rem .9rem; }}
  .small {{ font-size:.82rem; color:{INK2}; }}
</style>
""", unsafe_allow_html=True)


def fmt(x, d=2):
    """Format angka bergaya Indonesia: titik ribuan, koma desimal."""
    if x is None or (isinstance(x, float) and np.isnan(x)): return "–"
    s = f"{x:,.{d}f}"
    return s.replace(",", "§").replace(".", ",").replace("§", ".")


def tata(fig, judul=None, tinggi=380, legenda=True):
    fig.update_layout(
        title=dict(text=judul, x=0, xanchor="left", y=0.97, yanchor="top", font=dict(size=15, color=INK)) if judul else None,
        height=tinggi, margin=dict(l=10, r=10, t=78 if judul else 14, b=10), separators=",.",
        font=dict(family="Inter, -apple-system, Segoe UI, Roboto, sans-serif", size=12, color=INK2),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", showlegend=legenda,
        legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="left", x=0, bgcolor="rgba(0,0,0,0)"),
        hoverlabel=dict(bgcolor="white", font_color=INK, bordercolor=GARIS))
    fig.update_xaxes(gridcolor=GARIS, zeroline=False, linecolor=GARIS, ticks="outside", tickcolor=GARIS)
    fig.update_yaxes(gridcolor=GARIS, zeroline=False, linecolor=GARIS)
    return fig


def kartu(label, nilai, sub=""):
    return f'<div class="kartu"><div class="lbl">{label}</div><div class="val">{nilai}</div><div class="sub">{sub}</div></div>'


# ----------------------------------------------------------------------------------------------
# Memuat artefak
# ----------------------------------------------------------------------------------------------
BERKAS_WAJIB = ["meta.json", "metrik_holdout.csv", "metrik_holdout_ci.csv", "metrik_per_provinsi.csv", "cv_ringkas.csv",
                "prediksi_holdout.csv", "prediksi_2026.csv", "pasangan_tahun.csv", "panel_2020_2025.csv",
                "background_pengembangan.csv", "shap_holdout.csv", "shap_global.csv", "selisih_bootstrap.csv",
                "model_linear_regression.joblib", "model_random_forest.joblib", "model_xgboost.joblib"]
hilang = [b for b in BERKAS_WAJIB if not (ARTEFAK / b).exists()]
if hilang:
    st.markdown('<div class="hero"><h1>Prediksi TPT Kabupaten/Kota di Pulau Jawa</h1><p>Aplikasi menunggu artefak hasil pemodelan.</p></div>', unsafe_allow_html=True)
    st.error(f"Artefak belum lengkap di `{ARTEFAK}`. Berkas yang belum ada: {', '.join(hilang)}")
    st.markdown("""
**Cara melengkapi**
1. Jalankan notebook `prediksi_tpt_jawa.ipynb` sampai Bagian 7 (tanpa `TPT_QUICK`).
2. Unduh `artefak.zip` yang dihasilkan, lalu ekstrak isinya ke folder `artefak/` di samping `app.py`.
3. Muat ulang halaman ini.
""")
    st.stop()


@st.cache_data(show_spinner=False)
def baca_csv(nama):
    return pd.read_csv(ARTEFAK / nama)


@st.cache_data(show_spinner=False)
def baca_meta():
    return json.loads((ARTEFAK / "meta.json").read_text(encoding="utf-8"))


@st.cache_resource(show_spinner=False)
def muat_model():
    return {"Linear Regression": joblib.load(ARTEFAK / "model_linear_regression.joblib"),
            "Random Forest": joblib.load(ARTEFAK / "model_random_forest.joblib"),
            "XGBoost": joblib.load(ARTEFAK / "model_xgboost.joblib")}


meta = baca_meta()
FITUR, LABEL, LP = meta["fitur"], meta["label"], meta["label_pendek"]
URUT_PROV, TERBAIK = meta["urut_provinsi"], meta["model_terbaik"]
MODEL = muat_model()
metrik, ci, per_prov, cv = baca_csv("metrik_holdout.csv"), baca_csv("metrik_holdout_ci.csv"), baca_csv("metrik_per_provinsi.csv"), baca_csv("cv_ringkas.csv")
selisih = baca_csv("selisih_bootstrap.csv")
hold, pred26, pasangan, panel = baca_csv("prediksi_holdout.csv"), baca_csv("prediksi_2026.csv"), baca_csv("pasangan_tahun.csv"), baca_csv("panel_2020_2025.csv")
bg, shap_h, shap_g = baca_csv("background_pengembangan.csv"), baca_csv("shap_holdout.csv"), baca_csv("shap_global.csv")
KOL_PRED26 = {"Linear Regression": "pred_2026_linear_regression", "Random Forest": "pred_2026_random_forest", "XGBoost": "pred_2026_xgboost"}
KOL_HOLD = {"Linear Regression": "pred_linear_regression", "Random Forest": "pred_random_forest", "XGBoost": "pred_xgboost",
            "Pembanding rata-rata": "pred_pembanding_rata-rata", "Pembanding persistensi": "pred_pembanding_persistensi"}
m_terbaik = metrik.set_index("model").loc[TERBAIK]

# ----------------------------------------------------------------------------------------------
# SHAP lokal untuk skenario: enumerasi koalisi eksak (interventional, data acuan = data pengembangan)
# ----------------------------------------------------------------------------------------------
@st.cache_data(show_spinner=False, max_entries=256)
def shap_skenario(nama_model: str, nilai: tuple):
    est = MODEL[nama_model].named_steps["m"]
    B, x, M = bg[FITUR].to_numpy(), np.array(nilai, float), len(FITUR)
    v = {}
    for r in range(M + 1):
        for S in itertools.combinations(range(M), r):
            H = B.copy()
            for j in S: H[:, j] = x[j]
            v[S] = float(est.predict(H).mean())
    phi = np.zeros(M)
    for j in range(M):
        for r in range(M):
            for S in itertools.combinations([k for k in range(M) if k != j], r):
                phi[j] += math.factorial(len(S)) * math.factorial(M - len(S) - 1) / math.factorial(M) * (v[tuple(sorted(S + (j,)))] - v[S])
    return phi, v[()], float(est.predict(x.reshape(1, -1))[0])


# ----------------------------------------------------------------------------------------------
# Kepala halaman
# ----------------------------------------------------------------------------------------------
st.markdown(f"""
<div class="hero">
  <h1>Prediksi dan Interpretasi Tingkat Pengangguran Terbuka</h1>
  <p>Kabupaten/kota di Pulau Jawa · prediktor tahun <i>t</i> → TPT tahun <i>t</i>+1 · Linear Regression, Random Forest, XGBoost, dan SHAP</p>
  <span class="tag">119 kabupaten/kota</span><span class="tag">6 provinsi</span><span class="tag">Data 2020–2025</span><span class="tag">Model terbaik: {TERBAIK}</span>
</div>""", unsafe_allow_html=True)

if meta.get("quick"):
    st.markdown('<div class="peringatan"><b>Mode uji cepat.</b> Artefak ini dihasilkan dengan <code>TPT_QUICK=1</code> dan hanya untuk menguji kode. Jangan dipakai sebagai hasil skripsi.</div>', unsafe_allow_html=True)

tab_ringkas, tab_prediksi, tab_eksplor, tab_eval, tab_shap, tab_metode = st.tabs(
    ["Ringkasan", "Prediksi", "Eksplorasi data", "Evaluasi model", "Interpretasi SHAP", "Metodologi dan keterbatasan"])

# ==============================================================================================
# 1. RINGKASAN
# ==============================================================================================
with tab_ringkas:
    c = st.columns(4)
    c[0].markdown(kartu("Model terbaik", TERBAIK, meta["alasan_pemilihan"]), unsafe_allow_html=True)
    c[1].markdown(kartu("R² pada holdout", fmt(m_terbaik["R2"], 3), "Pasangan 2024 → 2025, 119 wilayah"), unsafe_allow_html=True)
    c[2].markdown(kartu("RMSE", fmt(m_terbaik["RMSE"], 2) + " poin", "Galat kuadrat rata-rata, dalam poin persentase TPT"), unsafe_allow_html=True)
    c[3].markdown(kartu("MAE", fmt(m_terbaik["MAE"], 2) + " poin", "Galat absolut rata-rata"), unsafe_allow_html=True)
    st.write("")

    p26 = pred26.copy(); p26["prediksi_2026"] = p26["pred_2026_terbaik"]; p26["selisih"] = p26.prediksi_2026 - p26.tpt_2025_aktual
    g1, g2 = st.columns([1.05, 1])
    with g1:
        rata = p26.groupby("provinsi").agg(aktual=("tpt_2025_aktual", "mean"), prediksi=("prediksi_2026", "mean")).reindex(URUT_PROV)
        f = go.Figure()
        f.add_bar(x=rata.index, y=rata.aktual, name="TPT 2025 (aktual)", marker_color=ABU_MUDA, marker_cornerradius=4,
                  hovertemplate="%{x}<br>TPT 2025: %{y:.2f}%<extra></extra>")
        f.add_bar(x=rata.index, y=rata.prediksi, name="TPT 2026 (prediksi)", marker_color=BIRU, marker_cornerradius=4,
                  hovertemplate="%{x}<br>Prediksi 2026: %{y:.2f}%<extra></extra>")
        f.update_layout(barmode="group", bargap=.28, bargroupgap=.08, yaxis_title="Rata-rata TPT (%)")
        st.plotly_chart(tata(f, "Rata-rata TPT per provinsi: 2025 dan prediksi 2026", 380), width="stretch")
    with g2:
        arah = st.radio("Urutan", ["Tertinggi", "Terendah"], horizontal=True, label_visibility="collapsed", key="arah_rank")
        top = p26.sort_values("prediksi_2026", ascending=(arah == "Terendah")).head(10).iloc[::-1]
        f = go.Figure(go.Bar(x=top.prediksi_2026, y=top.kabupaten_kota, orientation="h", marker_color=BIRU, marker_cornerradius=4,
                             customdata=np.c_[top.provinsi, top.tpt_2025_aktual],
                             hovertemplate="%{y} (%{customdata[0]})<br>Prediksi 2026: %{x:.2f}%<br>TPT 2025: %{customdata[1]:.2f}%<extra></extra>"))
        f.update_layout(xaxis_title="Prediksi TPT 2026 (%)", yaxis=dict(gridcolor="rgba(0,0,0,0)"))
        st.plotly_chart(tata(f, f"10 kabupaten/kota dengan prediksi TPT 2026 {arah.lower()}", 380, legenda=False), width="stretch")

    st.markdown("##### Prediksi seluruh kabupaten/kota")
    fp = st.multiselect("Filter provinsi", URUT_PROV, default=URUT_PROV, key="filter_prov_ringkas")
    tab = p26[p26.provinsi.isin(fp)][["kabupaten_kota", "provinsi", "tpt_2025_aktual", "prediksi_2026", "selisih"]].rename(columns={
        "kabupaten_kota": "Kabupaten/kota", "provinsi": "Provinsi", "tpt_2025_aktual": "TPT 2025 (%)", "prediksi_2026": "Prediksi TPT 2026 (%)", "selisih": "Selisih (poin)"})
    st.dataframe(tab.sort_values("Prediksi TPT 2026 (%)", ascending=False), hide_index=True, width="stretch", height=330,
                 column_config={"TPT 2025 (%)": st.column_config.NumberColumn(format="%.2f"), "Prediksi TPT 2026 (%)": st.column_config.NumberColumn(format="%.2f"),
                                "Selisih (poin)": st.column_config.NumberColumn(format="%+.2f")})
    st.download_button("Unduh tabel (CSV)", tab.to_csv(index=False).encode("utf-8"), "prediksi_tpt_2026.csv", "text/csv")
    st.markdown(f'<div class="catatan">Prediksi 2026 memakai model <b>{TERBAIK}</b> yang dilatih pada data pengembangan (pasangan 2020→2021 sampai 2023→2024) dan dievaluasi satu kali pada <i>holdout</i> 2024→2025, dengan prediktor tahun 2025 sebagai masukan. Model tidak dilatih ulang dengan <i>holdout</i>.</div>', unsafe_allow_html=True)

# ==============================================================================================
# 2. PREDIKSI
# ==============================================================================================
with tab_prediksi:
    st.markdown("#### Prediksi per kabupaten/kota dan skenario *what-if*")
    TAHUN_P = sorted(int(t) for t in panel.tahun.unique())
    s1, s2, s0, s3 = st.columns([1, 1.3, .8, 1.1])
    prov = s1.selectbox("Provinsi", URUT_PROV, key="pilih_prov")
    th = s0.selectbox("Tahun prediktor", TAHUN_P, index=len(TAHUN_P) - 1, key="pilih_tahun",
                      help="Model membaca indikator tahun t dan memprediksi TPT tahun t+1.")
    th1 = th + 1
    wil = panel[(panel.provinsi == prov) & (panel.tahun == th)].sort_values("kabupaten_kota")
    nama_wil = s2.selectbox("Kabupaten/kota", wil.kabupaten_kota.tolist(), key=f"pilih_wil_{prov}")
    model_pakai = s3.selectbox("Model untuk skenario", list(MODEL), index=list(MODEL).index(TERBAIK), key="model_skenario",
                               help="Model terbaik dipilih berdasarkan aturan pada Bab III. Model lain ditampilkan sebagai pembanding.")
    baris = wil[wil.kabupaten_kota == nama_wil].iloc[0]
    kunci_wil = baris["id"]
    tpt_t = float(baris["tpt"])
    nxt = panel[(panel.id == kunci_wil) & (panel.tahun == th1)]
    tpt_t1 = float(nxt.tpt.iloc[0]) if len(nxt) and pd.notna(nxt.tpt.iloc[0]) else None

    th_uji = int(meta.get("tahun_holdout", [2024])[0])
    if tpt_t1 is None:
        st.markdown(f'<div class="catatan"><b>Prediksi ke depan.</b> TPT {th1} belum tersedia, sehingga prediksi ini belum dapat dibandingkan dengan data aktual.</div>', unsafe_allow_html=True)
    elif th == th_uji:
        st.markdown(f'<div class="catatan"><b>Data uji (<i>holdout</i>).</b> Pasangan {th} → {th1} tidak dipakai untuk melatih model, sehingga selisihnya menggambarkan kinerja pada data baru.</div>', unsafe_allow_html=True)
    else:
        st.markdown(f'<div class="peringatan"><b>Data latih.</b> Pasangan {th} → {th1} termasuk data yang dipakai untuk melatih model, sehingga prediksinya cenderung lebih dekat ke nilai aktual daripada pada data baru. Gunakan tahun {th_uji} untuk menilai kinerja model.</div>', unsafe_allow_html=True)

    # rentang slider dari sebaran seluruh wilayah dan tahun
    rentang = {f: (float(panel[f].min()), float(panel[f].max())) for f in FITUR}
    st.markdown(f"**Prediktor tahun {th}** (geser untuk membuat skenario; nilai awal adalah data aktual)")
    versi = st.session_state.get("versi_reset", 0)
    cols = st.columns(len(FITUR)); skenario = []
    for col, f in zip(cols, FITUR):
        lo, hi = rentang[f]; awal = float(round(baris[f], 2)); lo, hi = min(lo, awal), max(hi, awal)
        skenario.append(col.slider(LABEL[f], lo, hi, awal, step=0.01, key=f"sl_{kunci_wil}_{th}_{f}_{versi}"))
    if st.button("Kembalikan ke data aktual", key="reset"):
        st.session_state["versi_reset"] = versi + 1; st.rerun()

    pd_ = {n: float(MODEL[n].predict(pd.DataFrame([skenario], columns=FITUR))[0]) for n in MODEL}
    pd_dasar = {n: float(MODEL[n].predict(pd.DataFrame([[round(baris[f], 2) for f in FITUR]], columns=FITUR))[0]) for n in MODEL}
    berubah = any(abs(a - round(baris[f], 2)) > 1e-9 for a, f in zip(skenario, FITUR))

    k = st.columns(4)
    k[0].markdown(kartu(f"Prediksi TPT {th1}{' (skenario)' if berubah else ''}", fmt(pd_[model_pakai], 2) + "%", f"{nama_wil}, model {model_pakai}"), unsafe_allow_html=True)
    k[1].markdown(kartu(f"TPT {th} (aktual)", fmt(tpt_t, 2) + "%", "Sakernas Agustus"), unsafe_allow_html=True)
    if tpt_t1 is not None:
        gal = pd_[model_pakai] - tpt_t1
        k[2].markdown(kartu(f"TPT {th1} (aktual)", fmt(tpt_t1, 2) + "%", f"Selisih prediksi: {'+' if gal >= 0 else '−'}{fmt(abs(gal), 2)} poin"), unsafe_allow_html=True)
    else:
        sel = pd_[model_pakai] - tpt_t
        k[2].markdown(kartu(f"Selisih terhadap {th}", f"{'+' if sel >= 0 else '−'}{fmt(abs(sel), 2)} poin", f"Prediksi {th1} dikurangi TPT {th}"), unsafe_allow_html=True)
    dsk = pd_[model_pakai] - pd_dasar[model_pakai]
    k[3].markdown(kartu("Efek skenario", f"{'+' if dsk >= 0 else '−'}{fmt(abs(dsk), 2)} poin", f"Dibanding prediksi dengan data aktual {th}"), unsafe_allow_html=True)
    st.write("")

    a, b = st.columns([1.35, 1])
    with a:
        phi, dasar, hasil = shap_skenario(model_pakai, tuple(round(v, 6) for v in skenario))
        urut = np.argsort(-np.abs(phi)); ket = [f"{LP[FITUR[i]]} = {fmt(skenario[i], 2)}" for i in urut]
        f = go.Figure(go.Waterfall(
            orientation="h", measure=["absolute"] + ["relative"] * len(FITUR) + ["total"],
            y=["Rata-rata data acuan"] + ket + [f"Prediksi TPT {th1}"], x=[dasar] + [phi[i] for i in urut] + [0],
            connector=dict(line=dict(color=GARIS)), increasing=dict(marker_color=ORANYE), decreasing=dict(marker_color=BIRU), totals=dict(marker_color=INK),
            text=[fmt(dasar, 2)] + [f"{phi[i]:+.2f}".replace(".", ",") for i in urut] + [fmt(hasil, 2)], textposition="outside",
            hovertemplate="%{y}<br>%{text}<extra></extra>"))
        f.update_layout(yaxis=dict(autorange="reversed", gridcolor="rgba(0,0,0,0)"), xaxis_title="TPT (%)")
        f.update_xaxes(range=[min(dasar, hasil) - abs(phi).max() * 1.6 - .3, max(dasar, hasil) + abs(phi).max() * 1.6 + .3])
        st.plotly_chart(tata(f, f"Penjelasan SHAP untuk {nama_wil} ({model_pakai})", 400, legenda=False), width="stretch")
        st.markdown(f'<div class="small">Oranye: faktor yang menaikkan prediksi terhadap rata-rata data acuan. Biru: faktor yang menurunkannya. Nilai dasar {fmt(dasar, 2)}% + jumlah kontribusi = prediksi {fmt(hasil, 2)}%.</div>', unsafe_allow_html=True)
    with b:
        t = pd.DataFrame({"Model": list(MODEL), "Prediksi dasar (%)": [pd_dasar[n] for n in MODEL], "Prediksi skenario (%)": [pd_[n] for n in MODEL]})
        f = go.Figure()
        for n in MODEL:
            f.add_bar(x=[n], y=[pd_[n]], name=n, marker_color=WARNA_MODEL[n], marker_cornerradius=4, text=[fmt(pd_[n], 2)], textposition="outside",
                      hovertemplate=f"{n}<br>%{{y:.2f}}%<extra></extra>")
        f.add_hline(y=tpt_t, line_dash="dot", line_color=INK2, annotation_text=f"TPT {th}", annotation_position="top left")
        if tpt_t1 is not None:
            f.add_hline(y=tpt_t1, line_dash="dash", line_color=ORANYE, annotation_text=f"TPT {th1} aktual", annotation_position="bottom right")
        f.update_layout(bargap=.4, yaxis_title=f"Prediksi TPT {th1} (%)", xaxis=dict(gridcolor="rgba(0,0,0,0)"))
        f.update_yaxes(range=[0, max(max(pd_.values()), tpt_t, tpt_t1 or 0) * 1.25])
        st.plotly_chart(tata(f, "Prediksi tiga model", 400, legenda=False), width="stretch")
    st.markdown('<div class="peringatan"><b>Cara membaca skenario.</b> Model ini menangkap pola hubungan statistik antarindikator pada data 2020–2025, bukan hubungan sebab-akibat. Mengubah satu prediktor menunjukkan bagaimana <i>keluaran model</i> berubah, bukan apa yang terjadi bila kebijakan benar-benar mengubah indikator itu. Prediktor yang saling berkaitan (misalnya TPAK laki-laki dan perempuan) sebaiknya dibaca bersama.</div>', unsafe_allow_html=True)

# ==============================================================================================
# 3. EKSPLORASI DATA
# ==============================================================================================
with tab_eksplor:
    st.markdown("#### Eksplorasi data panel kabupaten/kota 2020–2025")
    NAMA_VAR = {"tpt": "TPT total (%)", **{f: LABEL[f] for f in FITUR}}
    mode = st.radio("Tampilan", ["Tren per provinsi", "Sebaran antarwilayah", "Hubungan prediktor dan TPT", "Korelasi"], horizontal=True, key="mode_eksplor")
    if mode == "Tren per provinsi":
        v = st.selectbox("Variabel", list(NAMA_VAR), format_func=NAMA_VAR.get, key="var_tren")
        tr = panel.groupby(["tahun", "provinsi"])[v].mean().reset_index()
        f = go.Figure()
        pal = [BIRU, ORANYE, AQUA, "#6a4ce2", "#f2a600", "#ee7fac"]
        for i, p in enumerate(URUT_PROV):
            d = tr[tr.provinsi == p]; f.add_scatter(x=d.tahun, y=d[v], name=p, mode="lines+markers", line=dict(width=2, color=pal[i]), marker=dict(size=7),
                                                    hovertemplate=f"{p}<br>%{{x}}: %{{y:.2f}}<extra></extra>")
        f.update_layout(xaxis=dict(dtick=1), yaxis_title=NAMA_VAR[v], hovermode="x unified")
        st.plotly_chart(tata(f, f"Rata-rata {NAMA_VAR[v]} per provinsi", 420), width="stretch")
        if v == "pdrb": st.markdown('<div class="small">Laju PDRB 2023 berstatus angka sementara dan 2024 angka sangat sementara pada publikasi BPS.</div>', unsafe_allow_html=True)
    elif mode == "Sebaran antarwilayah":
        e1, e2 = st.columns(2)
        v = e1.selectbox("Variabel", list(NAMA_VAR), format_func=NAMA_VAR.get, key="var_sebaran")
        th = e2.selectbox("Tahun", sorted(panel.tahun.unique()), index=len(panel.tahun.unique()) - 1, key="th_sebaran")
        d = panel[panel.tahun == th]; f = go.Figure()
        for i, p in enumerate(URUT_PROV):
            dd = d[d.provinsi == p]; f.add_box(y=dd[v], name=p, marker_color=BIRU, line_color=BIRU, fillcolor="rgba(37,125,224,.15)", boxpoints="all", jitter=.4, pointpos=0,
                                               text=dd.kabupaten_kota, hovertemplate="%{text}<br>%{y:.2f}<extra></extra>", showlegend=False)
        f.update_layout(yaxis_title=NAMA_VAR[v])
        st.plotly_chart(tata(f, f"Sebaran {NAMA_VAR[v]} menurut provinsi, {th}", 430, legenda=False), width="stretch")
    elif mode == "Hubungan prediktor dan TPT":
        e1, e2 = st.columns(2)
        v = e1.selectbox("Prediktor tahun t", FITUR, format_func=lambda x: LABEL[x], key="var_hub")
        inc = e2.multiselect("Bagian data", ["pengembangan", "holdout"], default=["pengembangan"], key="split_hub",
                             help="Holdout ikut ditampilkan hanya bila dipilih; tidak dipakai untuk pelatihan.")
        d = pasangan[pasangan.split.isin(inc)]; f = go.Figure()
        pal = [BIRU, ORANYE, AQUA, "#6a4ce2", "#f2a600", "#ee7fac"]
        for i, p in enumerate(URUT_PROV):
            dd = d[d.provinsi == p]; f.add_scatter(x=dd[v], y=dd.tpt_aktual_t1, mode="markers", name=p, marker=dict(size=8, color=pal[i], opacity=.75, line=dict(width=1, color="white")),
                                                   text=dd.kabupaten_kota + " (" + dd.tahun_x.astype(str) + ")", hovertemplate="%{text}<br>x = %{x:.2f}<br>TPT t+1 = %{y:.2f}<extra></extra>")
        if len(d) > 2:
            kf = np.polyfit(d[v], d.tpt_aktual_t1, 1); xs = np.linspace(d[v].min(), d[v].max(), 50)
            f.add_scatter(x=xs, y=np.polyval(kf, xs), mode="lines", name="Garis linear", line=dict(color=INK, dash="dash", width=1.5))
            r = np.corrcoef(d[v], d.tpt_aktual_t1)[0, 1]
        f.update_layout(xaxis_title=LABEL[v], yaxis_title="TPT tahun t+1 (%)")
        st.plotly_chart(tata(f, f"{LP[v]} (tahun t) terhadap TPT tahun t+1", 450), width="stretch")
        if len(d) > 2: st.markdown(f'<div class="small">Korelasi Pearson = {fmt(r, 2)} (n = {len(d)}). Korelasi tidak menunjukkan sebab-akibat.</div>', unsafe_allow_html=True)
    else:
        d = pasangan[pasangan.split == "pengembangan"][FITUR + ["tpt_t", "tpt_aktual_t1"]].rename(columns={**LP, "tpt_t": "TPT t", "tpt_aktual_t1": "TPT t+1"})
        kor = d.corr()
        f = go.Figure(go.Heatmap(z=kor.values, x=kor.columns, y=kor.index, zmin=-1, zmax=1, text=np.vectorize(lambda x: fmt(x, 2))(kor.values), texttemplate="%{text}",
                                 colorscale=[[0, ORANYE], [.5, "#f5f7f9"], [1, BIRU]], colorbar=dict(title="r", thickness=12), hovertemplate="%{y} × %{x}<br>r = %{z:.2f}<extra></extra>"))
        f.update_yaxes(autorange="reversed")
        st.plotly_chart(tata(f, "Korelasi Pearson pada data pengembangan (476 pasangan)", 470, legenda=False), width="stretch")
        st.markdown('<div class="small">TPT tahun <i>t</i> ditampilkan hanya untuk melihat persistensi; TPT tahun <i>t</i> bukan prediktor model.</div>', unsafe_allow_html=True)

# ==============================================================================================
# 4. EVALUASI MODEL
# ==============================================================================================
with tab_eval:
    st.markdown("#### Evaluasi pada holdout 2024 → 2025 (119 kabupaten/kota)")
    urut_model = list(KOL_HOLD)
    m = metrik.set_index("model").loc[urut_model]
    tampil = m[["MAE", "RMSE", "R2", "δ RMSE (%)"]].rename(columns={"R2": "R²", "δ RMSE (%)": "δ RMSE (%)"})
    tampil.index.name = "Model"
    st.dataframe(tampil.style.format({"MAE": "{:.3f}", "RMSE": "{:.3f}", "R²": "{:.3f}", "δ RMSE (%)": "{:.1f}"}, na_rep="–").highlight_min(subset=["MAE", "RMSE"], color="#dcebfb").highlight_max(subset=["R²"], color="#dcebfb"),
                 width="stretch")
    st.markdown(f'<div class="catatan"><b>Aturan pemilihan (Bab III):</b> model terbaik memiliki RMSE terendah; bila selisih relatif RMSE &lt; 5% model dianggap setara dan dipilih MAE lebih rendah, lalu model yang lebih sederhana. Hasil: <b>{TERBAIK}</b> ({meta["alasan_pemilihan"]}). δ RMSE hanya dihitung untuk tiga model.</div>', unsafe_allow_html=True)
    st.markdown('<div class="small">Pembanding rata-rata adalah batas bawah (tanpa informasi). Pembanding persistensi memakai TPT tahun <i>t</i>, informasi yang sengaja tidak diberikan kepada model; hasilnya dilaporkan apa adanya.</div>', unsafe_allow_html=True)
    st.write("")
    e1, e2 = st.columns(2)
    with e1:
        c_ = ci.set_index("model").loc[urut_model]
        f = go.Figure(go.Bar(y=urut_model, x=c_.RMSE, orientation="h", marker_color=[WARNA_MODEL[n] for n in urut_model], marker_cornerradius=4,
                             error_x=dict(type="data", symmetric=False, array=c_["RMSE 97,5%"] - c_.RMSE, arrayminus=c_.RMSE - c_["RMSE 2,5%"], color=INK2, thickness=1.5, width=5),
                             hovertemplate="%{y}<br>RMSE %{x:.3f}<extra></extra>"))
        f.update_layout(yaxis=dict(autorange="reversed", gridcolor="rgba(0,0,0,0)"), xaxis_title="RMSE (poin persentase)")
        st.plotly_chart(tata(f, "RMSE dengan interval 95% bootstrap", 360, legenda=False), width="stretch")
    with e2:
        pilih = st.selectbox("Model untuk diagram aktual vs prediksi", urut_model, index=urut_model.index(TERBAIK), key="model_scatter")
        yh, ph = hold.tpt_aktual_t1, hold[KOL_HOLD[pilih]]
        lim = [0, float(max(yh.max(), ph.max())) + 1]
        f = go.Figure()
        f.add_scatter(x=yh, y=ph, mode="markers", marker=dict(size=8, color=WARNA_MODEL[pilih], opacity=.75, line=dict(width=1, color="white")), customdata=np.c_[hold.kabupaten_kota, hold.provinsi],
                      hovertemplate="%{customdata[0]} (%{customdata[1]})<br>Aktual %{x:.2f}<br>Prediksi %{y:.2f}<extra></extra>", showlegend=False)
        f.add_scatter(x=lim, y=lim, mode="lines", line=dict(color=INK2, dash="dash", width=1), hoverinfo="skip", showlegend=False)
        f.update_layout(xaxis=dict(title="TPT aktual 2025 (%)", range=lim), yaxis=dict(title="TPT prediksi (%)", range=lim))
        st.plotly_chart(tata(f, f"Aktual vs prediksi: {pilih}", 360, legenda=False), width="stretch")
    st.markdown("##### Selisih RMSE berpasangan (bootstrap 1.000 cuplikan)")
    sel_t = selisih.rename(columns={selisih.columns[1]: "RMSE terbaik − RMSE pembanding (rata-rata)"})
    st.dataframe(sel_t.style.format({c: "{:.3f}" for c in sel_t.columns if c not in ("pembanding", "keunggulan")}), hide_index=True, width="stretch")
    st.markdown("##### RMSE per provinsi (deskriptif)")
    pp = per_prov.pivot(index="provinsi", columns="model", values="RMSE").reindex(URUT_PROV)[urut_model]
    pp.insert(0, "n", per_prov.groupby("provinsi")["n"].first().reindex(URUT_PROV))
    st.dataframe(pp.style.format({c: "{:.3f}" for c in urut_model}).highlight_min(axis=1, subset=urut_model, color="#dcebfb"), width="stretch")
    st.markdown('<div class="small">DI Yogyakarta hanya berisi 5 dan Banten 8 kabupaten/kota, sehingga angka per provinsi dibaca sebagai gambaran, bukan perbandingan yang kuat secara statistik.</div>', unsafe_allow_html=True)
    with st.expander("Validasi silang expanding-window pada data pengembangan"):
        st.dataframe(cv.set_index("model").style.format("{:.3f}"), width="stretch")

# ==============================================================================================
# 5. SHAP
# ==============================================================================================
with tab_shap:
    st.markdown(f"#### Interpretasi SHAP: {TERBAIK}, pada observasi holdout")
    glob_ = shap_g.copy(); glob_["nama"] = glob_["prediktor"]
    sh = shap_h[["shap_" + f for f in FITUR]].to_numpy(); X = hold[FITUR].to_numpy()
    gab = float(np.abs(sh[:, FITUR.index("tpak_l")] + sh[:, FITUR.index("tpak_p")]).mean()) if {"tpak_l", "tpak_p"} <= set(FITUR) else None
    h1, h2 = st.columns([1, 1.25])
    with h1:
        gg = glob_.sort_values("rata-rata |SHAP|")
        f = go.Figure(go.Bar(x=gg["rata-rata |SHAP|"], y=gg["nama"], orientation="h", marker_color=BIRU, marker_cornerradius=4,
                             hovertemplate="%{y}<br>rata-rata |SHAP| %{x:.3f} poin<extra></extra>"))
        f.update_layout(xaxis_title="Rata-rata |nilai SHAP| (poin TPT)", yaxis=dict(gridcolor="rgba(0,0,0,0)", automargin=True))
        st.plotly_chart(tata(f, "Kepentingan global prediktor", 380, legenda=False), width="stretch")
        if gab is not None:
            st.markdown(f'<div class="catatan">TPAK laki-laki dan perempuan dapat berkorelasi. Kontribusi gabungan keduanya (|jumlah SHAP|) = <b>{fmt(gab, 3)}</b> poin; baca bersama, bukan terpisah.</div>', unsafe_allow_html=True)
    with h2:
        f = go.Figure(); rng = np.random.default_rng(0)
        for j, ft in enumerate(FITUR):
            z = (X[:, j] - X[:, j].min()) / (np.ptp(X[:, j]) + 1e-12)
            f.add_scatter(x=sh[:, j], y=np.full(len(sh), j) + rng.uniform(-.28, .28, len(sh)), mode="markers", showlegend=False,
                          marker=dict(size=7, color=z, colorscale=[[0, "#cfe3fa"], [1, "#0f3d75"]], opacity=.85, line=dict(width=.4, color="white"),
                                      colorbar=dict(title="Nilai<br>prediktor", thickness=10, tickvals=[0, 1], ticktext=["rendah", "tinggi"], len=.6) if j == 0 else None),
                          customdata=np.c_[hold.kabupaten_kota, X[:, j]], hovertemplate=f"{LP[ft]}<br>%{{customdata[0]}}<br>nilai %{{customdata[1]:.2f}}<br>SHAP %{{x:+.3f}}<extra></extra>")
        f.add_vline(x=0, line_color=INK2, line_width=1)
        f.update_layout(xaxis_title="Nilai SHAP (poin TPT): kanan menaikkan prediksi, kiri menurunkan",
                        yaxis=dict(tickmode="array", tickvals=list(range(len(FITUR))), ticktext=[LP[x] for x in FITUR], autorange="reversed", gridcolor="rgba(0,0,0,0)"))
        st.plotly_chart(tata(f, "Sebaran nilai SHAP per prediktor", 380, legenda=False), width="stretch")
    st.markdown("##### Grafik ketergantungan")
    vf = st.selectbox("Prediktor", FITUR, format_func=lambda x: LABEL[x], key="var_dep"); j = FITUR.index(vf)
    f = go.Figure(); pal = [BIRU, ORANYE, AQUA, "#6a4ce2", "#f2a600", "#ee7fac"]
    for i, p in enumerate(URUT_PROV):
        mk = (hold.provinsi == p).to_numpy()
        f.add_scatter(x=X[mk, j], y=sh[mk, j], mode="markers", name=p, marker=dict(size=8, color=pal[i], opacity=.8, line=dict(width=1, color="white")),
                      text=hold.kabupaten_kota[mk], hovertemplate="%{text}<br>nilai %{x:.2f}<br>SHAP %{y:+.3f}<extra></extra>")
    f.add_hline(y=0, line_color=INK2, line_width=1); f.update_layout(xaxis_title=LABEL[vf], yaxis_title="Nilai SHAP (poin TPT)")
    st.plotly_chart(tata(f, f"Pengaruh {LP[vf]} terhadap prediksi", 400), width="stretch")
    st.markdown(f'<div class="peringatan"><b>SHAP bukan sebab-akibat.</b> Nilai SHAP menjelaskan bagaimana <i>model</i> menggunakan prediktor untuk menghasilkan prediksi (mode {meta.get("shap_mode", "interventional")}; metode hitung: {meta.get("shap_metode", "-")}). Prediktor yang berkorelasi dapat saling berbagi kontribusi, sehingga peringkat dibaca sebagai petunjuk, bukan bukti pengaruh kebijakan.</div>', unsafe_allow_html=True)

# ==============================================================================================
# 6. METODOLOGI
# ==============================================================================================
with tab_metode:
    st.markdown("#### Metodologi, data, dan keterbatasan")
    with st.expander("Rancangan data dan pembagian", expanded=True):
        st.markdown(f"""
- **Satuan analisis:** 119 kabupaten/kota di enam provinsi (DKI Jakarta 6, Jawa Barat 27, Jawa Tengah 35, DI Yogyakarta 5, Jawa Timur 38, Banten 8).
- **Pasangan tahun:** prediktor tahun *t* → TPT tahun *t*+1. Total 119 × 5 = 595 pasangan.
- **Pembagian:** pengembangan = pasangan 2020→2021 s.d. 2023→2024 ({meta['n_pengembangan']} baris); *holdout* = 2024→2025 ({meta['n_holdout']} baris), dibuka satu kali setelah seluruh keputusan rancangan ditetapkan.
- **Validasi:** *expanding-window* tiga lipatan (validasi 2021, 2022, 2023); imputasi median di dalam *pipeline*; prediktor tidak diskalakan.
- **Nilai awal acak (*seed*):** {meta['seed']}.""")
    with st.expander("Variabel dan sumber"):
        st.dataframe(pd.DataFrame({
            "Kode": ["Y", "X1", "X2", "X3", "X4", "X5"],
            "Variabel": ["TPT total (tahun t+1)", "Kemiskinan P0", "Rata-rata lama sekolah", "Laju pertumbuhan PDRB ADHK 2010", "TPAK laki-laki", "TPAK perempuan"],
            "Satuan": ["%", "%", "tahun", "%", "%", "%"],
            "Keterangan": ["Sakernas Agustus", "Susenas Maret", "Penduduk 25 tahun ke atas (definisi IPM), satu tabel BPS", "PDRB kabupaten/kota; 2023 sementara, 2024 sangat sementara", "Sakernas Agustus", "Sakernas Agustus"]}),
            hide_index=True, width="stretch")
    with st.expander("Model dan hiperparameter terpilih"):
        st.markdown(f"- **Linear Regression:** kuadrat terkecil biasa, tanpa penyetelan.\n- **Random Forest:** pencarian acak {meta['n_iter']['rf']} kombinasi.\n- **XGBoost:** pencarian acak {meta['n_iter']['xgb']} kombinasi.\n- Kriteria: rata-rata RMSE tiga lipatan; bila selisih ≤ {meta['tol_sederhana']:.0%} dipilih model yang lebih sederhana.")
        hp = meta["hiperparameter"]
        st.dataframe(pd.DataFrame({m: pd.Series(v) for m, v in hp.items()}).fillna("–").astype(str), width="stretch")
    with st.expander("Evaluasi, pemilihan, dan SHAP"):
        st.markdown(f"""
- **Metrik:** MAE, RMSE, dan R² pada *holdout*, untuk seluruh wilayah dan per provinsi; pembanding rata-rata dan persistensi.
- **Pemilihan:** RMSE terendah; selisih relatif < 5% dianggap setara (pilih MAE lebih rendah, lalu model lebih sederhana). *Bootstrap* berpasangan {str(f'{meta["n_boot"]:,}').replace(',', '.')} kali memberi interval ketidakpastian dan tidak mengubah aturan.
- **SHAP:** hanya pada model terbaik; mode *interventional* dengan seluruh data pengembangan sebagai data acuan; verifikasi sifat penjumlahan (toleransi 10⁻³ poin).
- **Metode hitung SHAP pada proses ini:** {meta.get('shap_metode', '-')} (galat penjumlahan TreeExplainer/LinearExplainer sebelum cadangan: {meta.get('shap_galat_treeexplainer', float('nan')):.2e}).""")
    with st.expander("Keterbatasan", expanded=True):
        st.markdown("""
- **Asosiatif, bukan kausal.** Model dan SHAP menggambarkan pola statistik, bukan pengaruh kebijakan.
- **Cakupan waktu pendek.** Enam tahun dan lima pasangan tahun; pola satu periode belum tentu berlaku pada periode lain.
- **Satu pasangan *holdout*.** Selisih kecil antarmodel belum tentu bermakna, karena itu dibaca bersama interval *bootstrap*.
- **Waktu pengamatan tidak seragam.** Kemiskinan berdasar Susenas Maret, TPT dan TPAK berdasar Sakernas Agustus, PDRB tahunan.
- **PDRB 2023 dan 2024** berstatus angka sementara dan sangat sementara; revisi BPS dapat mengubah hasil.
- **Persistensi.** TPT tahun *t* sangat berkorelasi dengan tahun *t*+1; indikator sosial-ekonomi saja mungkin sulit melampauinya.
- **Provinsi kecil.** DI Yogyakarta (5) dan Banten (8) memiliki sedikit kabupaten/kota sehingga hasil per provinsi bersifat deskriptif.
- **Skenario *what-if*** hanya mengubah masukan model; tidak memodelkan interaksi kebijakan.""")
    st.markdown(f'<div class="small">Versi: Python {meta["versi"]["python"]} · scikit-learn {meta["versi"]["sklearn"]} · XGBoost {meta["versi"]["xgboost"]} · SHAP {meta["versi"]["shap"]} · pandas {meta["versi"]["pandas"]}</div>', unsafe_allow_html=True)
