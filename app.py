"""
EtherFee Lab: perbandingan Logistic Regression, KNN, dan Random Forest
untuk klasifikasi fee transaksi Ethereum (tinggi/rendah).
Doni Sulistiyawan (12010223140055), Laboratorium Teknologi Keuangan.

Versi deploy Vercel: Gradio dipasang sebagai aplikasi ASGI (FastAPI) di variabel `app`.
"""
import os
os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")   # tanpa telemetri: start server lebih cepat
import warnings
warnings.filterwarnings("ignore")

if os.environ.get("VERCEL"):
    # Server Vercel tidak punya /dev/shm, sehingga multiprocessing.Lock() gagal.
    # Gradio memakainya untuk gr.Examples, jadi diganti threading.Lock (cukup untuk satu proses).
    import multiprocessing, threading
    multiprocessing.Lock = lambda *a, **k: threading.Lock()
    multiprocessing.RLock = lambda *a, **k: threading.RLock()
    os.environ.setdefault("GRADIO_TEMP_DIR", "/tmp/gradio")   # satu-satunya folder yang bisa ditulis

from pathlib import Path
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import gradio as gr
from fastapi import FastAPI
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score, confusion_matrix, roc_curve)

# ---------- 1. Data (sudah dibersihkan dari notebook Colab) ----------
data = pd.read_csv(Path(__file__).parent / "ethereum.csv", sep=";")
data["DateTime (UTC)"] = pd.to_datetime(data["DateTime (UTC)"], errors="coerce")
data = data.drop_duplicates().sort_values("UnixTimestamp").reset_index(drop=True)
data["Transaction_Hour"] = data["DateTime (UTC)"].dt.hour.fillna(0).astype(int)
data["Transaction_Minute"] = data["DateTime (UTC)"].dt.minute.fillna(0).astype(int)
data["Transaction_DayOfWeek"] = data["DateTime (UTC)"].dt.dayofweek.fillna(0).astype(int)

FEATURES = ["Blockno", "Value_IN(ETH)", "Transaction_Hour",
            "Transaction_Minute", "Transaction_DayOfWeek"]

cut = int(len(data) * 0.8)                                   # split kronologis 80:20
train, test = data.iloc[:cut].copy(), data.iloc[cut:].copy()
val_median = train["Value_IN(ETH)"].median()
for part in (train, test):
    part["Value_IN(ETH)"] = part["Value_IN(ETH)"].fillna(val_median)
FEE_THRESHOLD = train["TxnFee(ETH)"].median()
train["y"] = (train["TxnFee(ETH)"] > FEE_THRESHOLD).astype(int)
test["y"] = (test["TxnFee(ETH)"] > FEE_THRESHOLD).astype(int)
Xtr, ytr, Xte, yte = train[FEATURES], train["y"], test[FEATURES], test["y"]

# ---------- 2. Model dengan parameter terbaik hasil GridSearchCV + TimeSeriesSplit di notebook ----------
# (dikunci di sini agar server tidak perlu tuning ulang setiap kali menyala)
SPECS = {
    "Logistic Regression": (
        Pipeline([("scaler", StandardScaler()),
                  ("clf", LogisticRegression(max_iter=2000, C=0.1, class_weight="balanced"))]),
        {"C": 0.1, "class_weight": "balanced"}),
    "KNN": (
        Pipeline([("scaler", StandardScaler()),
                  ("clf", KNeighborsClassifier(n_neighbors=21, weights="uniform"))]),
        {"n_neighbors": 21, "weights": "uniform"}),
    "Random Forest": (
        RandomForestClassifier(n_estimators=100, max_depth=None, min_samples_split=5,
                               min_samples_leaf=2, random_state=42, n_jobs=1),
        {"n_estimators": 100, "max_depth": None, "min_samples_split": 5, "min_samples_leaf": 2}),
}
models, results = {}, {}
for name, (m, params) in SPECS.items():
    m.fit(Xtr, ytr)
    pred, proba = m.predict(Xte), m.predict_proba(Xte)[:, 1]
    models[name] = m
    results[name] = {
        "Accuracy": accuracy_score(yte, pred),
        "Precision": precision_score(yte, pred, zero_division=0),
        "Recall": recall_score(yte, pred, zero_division=0),
        "F1-Score": f1_score(yte, pred, zero_division=0),
        "ROC-AUC": roc_auc_score(yte, proba),
        "params": params, "cm": confusion_matrix(yte, pred), "roc": roc_curve(yte, proba),
    }

METRICS = ["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"]
metric_df = pd.DataFrame({n: {k: results[n][k] for k in METRICS} for n in models}).T
BEST = metric_df["ROC-AUC"].idxmax()

# ---------- 3. Palet & grafik (tema gelap, cahaya ungu) ----------
COLORS = {"Logistic Regression": "#8B7CFF", "KNN": "#F5A524", "Random Forest": "#2BD9A0"}
INITIAL = {"Logistic Regression": "LR", "KNN": "KN", "Random Forest": "RF"}
PIPE = {"Logistic Regression": "StandardScaler + LogisticRegression",
        "KNN": "StandardScaler + KNeighbors",
        "Random Forest": "RandomForestClassifier"}
TXT, MUTED, GRIDC = "#ECE9F5", "#8E87A6", "rgba(255,255,255,0.06)"
HIGH_C, LOW_C, ORANGE = "#FF6B8A", "#2BD9A0", "#F5A524"

def _dark(fig, h=360):
    fig.update_layout(template="plotly_dark", height=h,
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      font=dict(family="Plus Jakarta Sans, sans-serif", color=MUTED, size=12),
                      margin=dict(l=8, r=8, t=44, b=8), hovermode="x unified",
                      hoverlabel=dict(bgcolor="#1B1626", bordercolor="#3A3150", font=dict(color=TXT)),
                      legend=dict(orientation="h", yanchor="bottom", y=1.0, x=0, font=dict(color=TXT)))
    fig.update_xaxes(gridcolor=GRIDC, zeroline=False, linecolor=GRIDC)
    fig.update_yaxes(gridcolor=GRIDC, zeroline=False, linecolor=GRIDC, side="right")
    return fig

def fig_hero():
    ts = data.set_index("DateTime (UTC)")["TxnFee(ETH)"].dropna()
    span_min = max((ts.index.max() - ts.index.min()).total_seconds() / 60, 1)
    s = ts.resample(f"{max(int(span_min // 40), 1)}min").median().dropna()   # sekitar 40 titik
    fig = go.Figure()
    fig.add_scatter(x=s.index, y=s.values, mode="lines+markers", name="Median fee",
                    line=dict(color=ORANGE, width=2.5, shape="spline", smoothing=0.6),
                    marker=dict(size=6, color="#120E1C", line=dict(color=ORANGE, width=2)),
                    fill="tozeroy", fillcolor="rgba(245,165,36,0.07)",
                    hovertemplate="%{y:.6f} ETH<extra></extra>")
    fig.add_hline(y=FEE_THRESHOLD, line_dash="dot", line_color="rgba(245,165,36,0.55)",
                  annotation_text=f" batas fee tinggi {FEE_THRESHOLD:.6f} ETH ", annotation_position="top left",
                  annotation=dict(bgcolor=ORANGE, font=dict(color="#120E1C", size=11)))
    fig.update_layout(showlegend=False)
    return _dark(fig, 380)

def fig_metrics():
    fig = go.Figure()
    for n in models:
        fig.add_bar(name=n, x=METRICS, y=metric_df.loc[n, METRICS], marker_color=COLORS[n],
                    marker_line_width=0, text=[f"{v:.1%}" for v in metric_df.loc[n, METRICS]],
                    textposition="outside", textfont=dict(color=TXT, size=11))
    fig.update_yaxes(range=[0, 1.1], tickformat=".0%")
    fig.update_layout(bargap=0.3, bargroupgap=0.08)
    fig = _dark(fig, 420)
    fig.update_layout(margin=dict(t=96))
    return fig

def fig_roc():
    fig = go.Figure()
    fig.add_scatter(x=[0, 1], y=[0, 1], mode="lines", name="Tebak acak",
                    line=dict(color="#5B5470", dash="dot"))
    for n in models:
        fpr, tpr, _ = results[n]["roc"]
        fig.add_scatter(x=fpr, y=tpr, mode="lines", line=dict(color=COLORS[n], width=2.5),
                        name=f"{n} ({results[n]['ROC-AUC']:.3f})")
    fig.update_xaxes(title="False positive rate")
    fig.update_yaxes(title="True positive rate", side="left")
    fig = _dark(fig, 440)
    fig.update_layout(hovermode="closest", margin=dict(t=110))
    return fig

def fig_cm(name):
    cm = results[name]["cm"]
    fig = go.Figure(go.Heatmap(z=cm, x=["Prediksi rendah", "Prediksi tinggi"], y=["Aktual rendah", "Aktual tinggi"],
                               colorscale=[[0, "#1A1524"], [1, COLORS[name]]], showscale=False,
                               text=cm, texttemplate="%{text}", textfont=dict(size=18, color=TXT)))
    fig.update_yaxes(autorange="reversed", side="left")
    fig.update_layout(title=dict(text=name, font=dict(size=14, color=COLORS[name])), hovermode="closest")
    return _dark(fig, 300)

def fig_hourly():
    hourly = data.assign(H=(data["TxnFee(ETH)"] > FEE_THRESHOLD)).groupby("Transaction_Hour")["H"].mean()
    fig = go.Figure(go.Bar(x=hourly.index, y=hourly.values, marker_line_width=0,
                           marker=dict(color=hourly.values, colorscale=[[0, "#3B2F63"], [1, "#B57CFF"]])))
    fig.add_hline(y=0.5, line_dash="dot", line_color="#5B5470")
    fig.update_xaxes(title="Jam transaksi (UTC)", dtick=2)
    fig.update_yaxes(title="Porsi fee tinggi", tickformat=".0%")
    return _dark(fig, 340)

def sparkline(name, w=150, h=46):
    """ROC model sebagai sparkline SVG dengan animasi garis tergambar."""
    fpr, tpr, _ = results[name]["roc"]
    idx = np.linspace(0, len(fpr) - 1, min(len(fpr), 60)).astype(int)
    pts = " ".join(f"{fpr[i]*w:.1f},{h - tpr[i]*h:.1f}" for i in idx)
    c = COLORS[name]
    return (f"<svg class='spark' viewBox='0 0 {w} {h}' preserveAspectRatio='none' aria-hidden='true'>"
            f"<line x1='0' y1='{h}' x2='{w}' y2='0' stroke='#3A3150' stroke-dasharray='3 3'/>"
            f"<polyline points='{pts}' fill='none' stroke='{c}' stroke-width='2' pathLength='100'/></svg>")

# ---------- 4. Fungsi prediksi ----------
DAYS = ["Senin", "Selasa", "Rabu", "Kamis", "Jumat", "Sabtu", "Minggu"]

def verdict(block_no, value_eth, hour, minute, day_name):
    try:
        row = pd.DataFrame([[float(block_no), float(value_eth), int(hour), int(minute),
                             DAYS.index(day_name)]], columns=FEATURES)
    except Exception as e:
        return f"<div class='vd-error'>Input belum valid ({e}). Periksa nomor blok dan nilai ETH.</div>"
    rows, votes = [], 0
    for i, (n, m) in enumerate(models.items()):
        p = float(m.predict_proba(row)[0, 1])
        high = p >= 0.5
        votes += high
        rows.append(f"""
        <div class='vd-row' style='--c:{COLORS[n]};--d:{i*0.12:.2f}s;--p:{p*100:.1f}%'>
          <div class='vd-top'><span class='vd-name'><i></i>{n}</span>
            <span class='vd-tag {"hi" if high else "lo"}'>{"Tinggi" if high else "Rendah"}</span></div>
          <div class='vd-track'><span></span></div>
          <div class='vd-meta'><b>{p:.1%}</b> peluang fee tinggi</div>
        </div>""")
    major_high = votes >= 2
    agree = votes in (0, 3)
    title = ("Ketiga model sepakat" if agree else f"Terbelah {max(votes,3-votes)} lawan {min(votes,3-votes)}")
    return f"""
    <div class='vd'>
      <div class='vd-head {"hi" if major_high else "lo"}'>
        <span class='vd-kicker'>{title}</span>
        <span class='vd-big'>Fee {"tinggi" if major_high else "rendah"}</span>
        <span class='vd-sub'>{float(value_eth):,.4f} ETH, {day_name} {int(hour):02d}:{int(minute):02d} UTC</span>
      </div>
      {''.join(rows)}
    </div>"""

# ---------- 5. Komponen HTML statis ----------
high_share = float(test["y"].mean())
best_auc = metric_df.loc[BEST, "ROC-AUC"]

def kpi(label, to, dec=0, prefix="", suffix="", tone="", i=0):
    shown = f"{prefix}{to:,.{dec}f}{suffix}"
    return (f"<div class='kpi' style='--d:{0.08*i:.2f}s'><span class='kpi-l'>{label}</span>"
            f"<span class='kpi-n {tone}' data-to='{to}' data-dec='{dec}' data-pre='{prefix}' data-suf='{suffix}'>{shown}</span></div>")

KPI_HTML = f"""
<div class='kpis'>
  {kpi("Total transaksi", len(data), 0, i=0)}
  {kpi("Batas fee tinggi (ETH)", FEE_THRESHOLD, 6, tone="orange", i=1)}
  {kpi("Fee tinggi di data uji", high_share*100, 2, suffix="%", i=2)}
  {kpi("AUC terbaik", best_auc*100, 2, suffix="%", tone="green", i=3)}
  {kpi(f"Data latih (uji {len(test):,})", len(train), 0, i=4)}
</div>
<div class='epoch'>
  <div class='epoch-l'><span class='ico'>&#9638;</span><div><small>Split kronologis</small><b>80 : 20</b></div></div>
  <div class='epoch-r'>
    <span>{train['DateTime (UTC)'].min():%d.%m.%Y %H:%M} sampai {test['DateTime (UTC)'].max():%d.%m.%Y %H:%M}</span>
    <div class='epoch-bar'><i style='width:80%'></i></div>
  </div>
</div>"""

def model_card(n, i):
    r = results[n]
    star = "&#9733;" if n == BEST else "&#9734;"
    return f"""
    <div class='mc' style='--c:{COLORS[n]};--d:{0.12*i+0.2:.2f}s'>
      <div class='mc-top'>
        <span class='mc-av'>{INITIAL[n]}</span>
        <div class='mc-id'><b>{n}</b><small>{PIPE[n]}</small></div>
        <span class='mc-star {"on" if n == BEST else ""}' title='{"AUC terbaik" if n == BEST else ""}'>{star}</span>
      </div>
      <div class='mc-mid'>
        <div><span class='mc-big'>{r['ROC-AUC']:.2%}</span><small>ROC-AUC <em>F1 {r['F1-Score']:.2%}</em></small></div>
        {sparkline(n)}
      </div>
      <div class='mc-stats'>
        <div><small>Accuracy</small><b>{r['Accuracy']:.2%}</b></div>
        <div><small>Precision</small><b>{r['Precision']:.2%}</b></div>
        <div><small>Recall</small><b>{r['Recall']:.2%}</b></div>
      </div>
    </div>"""

CARDS_HTML = ("<div class='sec-t'>Performa model di data uji</div><div class='mcs'>"
              + "".join(model_card(n, i) for i, n in enumerate(models)) + "</div>")

NAV_HTML = f"""
<header class='nav'>
  <div class='brand'><span class='logo'></span>EtherFee Lab</div>
  <div class='nav-r'>
    <span class='live'><i></i>3 model aktif</span>
    <span class='chip'>Blok {int(data['Blockno'].min()):,} sampai {int(data['Blockno'].max()):,}</span>
    <span class='chip user'>DS</span>
  </div>
</header>"""

# ---------- 6. CSS + motion ----------
CSS = """
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');
:root{--bg:#0D0A14;--panel:rgba(22,18,32,.72);--line:rgba(255,255,255,.07);--txt:#ECE9F5;--mut:#8E87A6;
 --green:#2BD9A0;--orange:#F5A524;--pink:#FF6B8A;--violet:#8B7CFF;}
html,body,gradio-app,.main,.wrap{background:var(--bg)!important}
html,body{overflow-x:hidden}
.gradio-container .main, .gradio-container .wrap, .gradio-container .contain{min-width:0!important;max-width:100%!important}
.gradio-container{max-width:min(1320px,100vw)!important;width:100%!important;min-width:0!important;margin:0 auto!important;background:transparent!important;
 font-family:'Plus Jakarta Sans',sans-serif!important;color:var(--txt)!important;position:relative;isolation:isolate}
/* cahaya ungu yang bergerak pelan */
.gradio-container::before,.gradio-container::after{content:'';position:fixed;z-index:-1;border-radius:50%;filter:blur(90px);pointer-events:none}
.gradio-container::before{width:620px;height:520px;top:-120px;left:38%;background:radial-gradient(circle,rgba(139,92,246,.45),transparent 65%);animation:drift 22s ease-in-out infinite alternate}
.gradio-container::after{width:560px;height:480px;bottom:-160px;left:6%;background:radial-gradient(circle,rgba(217,70,239,.28),transparent 65%);animation:drift 28s ease-in-out infinite alternate-reverse}
@keyframes drift{from{transform:translate(0,0) scale(1)}to{transform:translate(-120px,80px) scale(1.15)}}
@keyframes rise{from{opacity:0;transform:translateY(14px)}to{opacity:1;transform:none}}
@keyframes draw{from{stroke-dashoffset:100}to{stroke-dashoffset:0}}
@keyframes grow{from{width:0}to{width:var(--p)}}
@keyframes pulse{0%{box-shadow:0 0 0 0 rgba(43,217,160,.6)}100%{box-shadow:0 0 0 9px rgba(43,217,160,0)}}
@keyframes spin{to{transform:rotate(360deg)}}

/* panel & blok gradio */
.block,.form,.gr-group{background:transparent!important;border-color:var(--line)!important}
.panel{background:var(--panel)!important;border:1px solid var(--line)!important;border-radius:18px!important;
 backdrop-filter:blur(14px);padding:18px!important;box-shadow:0 20px 50px rgba(0,0,0,.35)}
.plotwrap{background:var(--panel)!important;border:1px solid var(--line)!important;border-radius:18px!important;padding:10px 8px!important;animation:rise .6s ease both .25s}
label span,.block-title,[data-testid='block-label']{color:var(--mut)!important;font-weight:500!important}
input,textarea{background:#15111F!important;color:var(--txt)!important;border:1px solid var(--line)!important;border-radius:12px!important}
input:focus{border-color:var(--violet)!important;box-shadow:0 0 0 3px rgba(139,124,255,.18)!important}
input[type=range]{accent-color:var(--violet)}

/* nav */
.nav{display:flex;align-items:center;justify-content:space-between;padding:14px 4px 18px;animation:rise .5s ease both}
.brand{display:flex;align-items:center;gap:10px;font-weight:800;font-size:19px;color:var(--txt)}
.logo{width:20px;height:20px;border-radius:50%;border:4px solid var(--orange);box-shadow:0 0 14px rgba(245,165,36,.6)}
.nav-r{display:flex;gap:10px;align-items:center;flex-wrap:wrap}
.chip{border:1px solid var(--line);background:rgba(255,255,255,.03);border-radius:10px;padding:7px 12px;font-size:13px;color:var(--txt)}
.chip.user{background:linear-gradient(135deg,#8B7CFF,#D946EF);border:none;font-weight:700}
.live{font-size:13px;color:var(--green);display:flex;align-items:center;gap:8px;white-space:nowrap}
.live i{width:8px;height:8px;border-radius:50%;background:var(--green);animation:pulse 1.6s infinite}

/* tabs */
.tab-nav,[role=tablist]{border:none!important;gap:6px;margin-bottom:14px}
button[role=tab]{color:var(--mut)!important;font-weight:600!important;border:none!important;border-radius:10px!important;padding:8px 16px!important;background:transparent!important;transition:background .2s,color .2s}
button[role=tab][aria-selected=true]{background:rgba(139,124,255,.18)!important;color:var(--txt)!important}
button[role=tab][aria-selected=true]::after{display:none!important}

/* KPI */
.kpis{display:grid;grid-template-columns:repeat(5,minmax(0,1fr));gap:1px;background:var(--line);border:1px solid var(--line);border-radius:18px;overflow:hidden}
.kpi{background:var(--panel);padding:18px;display:flex;flex-direction:column;gap:6px;animation:rise .55s ease both var(--d)}
.kpi-l{font-size:12.5px;color:var(--mut)}
.kpi-n{font-size:clamp(18px,1.9vw,27px);white-space:nowrap;font-weight:700;letter-spacing:-.02em;font-variant-numeric:tabular-nums;color:var(--txt)}
.kpi-n.green{color:var(--green)} .kpi-n.orange{color:var(--orange)}
.epoch{display:flex;justify-content:space-between;align-items:center;gap:16px;margin-top:12px;padding:12px 16px;border:1px solid var(--line);border-radius:14px;background:var(--panel);animation:rise .55s ease both .4s}
.epoch-l{display:flex;gap:12px;align-items:center}.epoch-l small{display:block;color:var(--mut);font-size:12px}.epoch-l b{font-size:16px}
.ico{width:34px;height:34px;border-radius:10px;border:1px solid var(--line);display:grid;place-items:center;color:var(--orange)}
.epoch-r{flex:1;max-width:460px;font-size:12.5px;color:var(--mut);text-align:right}
.epoch-bar{height:4px;border-radius:9px;background:rgba(255,255,255,.08);margin-top:8px;overflow:hidden}
.epoch-bar i{display:block;height:100%;background:linear-gradient(90deg,var(--orange),#FFD27A);animation:grow 1.4s cubic-bezier(.2,.8,.2,1) both .5s;--p:80%}

/* kartu model */
.sec-t{font-weight:700;font-size:15px;margin:6px 2px 12px;color:var(--txt)}
.mcs{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:14px}
.mc{position:relative;background:var(--panel);border:1px solid var(--line);border-radius:18px;padding:18px;overflow:hidden;animation:rise .6s ease both var(--d);transition:transform .25s,border-color .25s}
.mc::before{content:'';position:absolute;inset:auto -30% -60% auto;width:220px;height:220px;border-radius:50%;background:radial-gradient(circle,var(--c),transparent 70%);opacity:.12;transition:opacity .3s}
.mc:hover{transform:translateY(-4px);border-color:color-mix(in srgb,var(--c) 45%,transparent)}
.mc:hover::before{opacity:.25}
.mc-top{display:flex;align-items:center;gap:12px}
.mc-av{width:38px;height:38px;border-radius:50%;display:grid;place-items:center;font-weight:800;font-size:13px;color:#120E1C;background:var(--c)}
.mc-id{flex:1;min-width:0}.mc-id b{display:block;font-size:15px}.mc-id small{color:var(--mut);font-size:11.5px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;display:block}
.mc-star{font-size:20px;color:var(--mut)}.mc-star.on{color:var(--orange);text-shadow:0 0 12px rgba(245,165,36,.7)}
.mc-mid{display:flex;flex-direction:column;align-items:stretch;gap:12px;margin:18px 0 14px}
.mc-big{display:block;font-size:26px;font-weight:800;letter-spacing:-.02em;color:var(--c)}
.mc-mid small{color:var(--mut);font-size:12px}.mc-mid em{font-style:normal;color:var(--txt);margin-left:6px;white-space:nowrap}
.spark{width:100%;height:44px;display:block}
.spark polyline{stroke-dasharray:100;animation:draw 1.6s cubic-bezier(.3,.7,.2,1) both calc(var(--d) + .3s);filter:drop-shadow(0 0 6px var(--c))}
.mc-stats{display:grid;grid-template-columns:repeat(3,1fr);gap:8px;border-top:1px solid var(--line);padding-top:12px}
.mc-stats small{display:block;color:var(--mut);font-size:11.5px}.mc-stats b{font-size:14px;font-variant-numeric:tabular-nums}

/* sidebar */
.side-t{font-weight:700;font-size:16px;margin-bottom:2px;color:var(--txt)}
.side-s{color:var(--mut);font-size:13px;margin-bottom:6px;line-height:1.45}
.go{background:linear-gradient(135deg,#21C48F,#2BD9A0)!important;color:#07120D!important;border:none!important;font-weight:700!important;
 font-size:15px!important;border-radius:12px!important;padding:13px!important;box-shadow:0 8px 26px rgba(43,217,160,.25);transition:transform .15s,box-shadow .2s!important}
.go:hover{transform:translateY(-1px);box-shadow:0 12px 34px rgba(43,217,160,.4)!important}
.go:active{transform:scale(.98)}
button:focus-visible,input:focus-visible{outline:2px solid var(--orange)!important;outline-offset:2px}
.empty{border:1px dashed rgba(255,255,255,.14);border-radius:14px;padding:26px 16px;text-align:center;color:var(--mut);font-size:13.5px;line-height:1.5}

/* hasil prediksi */
.vd{display:flex;flex-direction:column;gap:10px}
.vd-head{border-radius:16px;padding:16px;border:1px solid var(--line);animation:rise .45s ease both;
 background:linear-gradient(140deg,rgba(43,217,160,.16),rgba(43,217,160,.02))}
.vd-head.hi{background:linear-gradient(140deg,rgba(255,107,138,.18),rgba(255,107,138,.02))}
.vd-kicker{display:block;font-size:12.5px;color:var(--mut)}
.vd-big{display:block;font-size:30px;font-weight:800;letter-spacing:-.02em;color:var(--green);margin:2px 0}
.vd-head.hi .vd-big{color:var(--pink)}
.vd-sub{font-size:12.5px;color:var(--mut)}
.vd-row{border:1px solid var(--line);border-radius:14px;padding:12px 14px;background:rgba(255,255,255,.02);animation:rise .45s ease both calc(var(--d) + .1s)}
.vd-top{display:flex;justify-content:space-between;align-items:center;font-size:13.5px}
.vd-name{display:flex;align-items:center;gap:8px;font-weight:600}.vd-name i{width:8px;height:8px;border-radius:50%;background:var(--c)}
.vd-tag{font-size:11.5px;font-weight:700;padding:3px 9px;border-radius:99px}
.vd-tag.hi{background:rgba(255,107,138,.15);color:var(--pink)}.vd-tag.lo{background:rgba(43,217,160,.15);color:var(--green)}
.vd-track{height:6px;border-radius:9px;background:rgba(255,255,255,.07);margin:10px 0 6px;overflow:hidden}
.vd-track span{display:block;height:100%;width:var(--p);background:var(--c);border-radius:9px;box-shadow:0 0 10px var(--c);animation:grow .9s cubic-bezier(.2,.8,.2,1) both calc(var(--d) + .25s)}
.vd-meta{font-size:12px;color:var(--mut)}.vd-meta b{color:var(--txt)}
.vd-error{border:1px solid rgba(255,107,138,.4);background:rgba(255,107,138,.08);color:#FFB3C2;border-radius:12px;padding:14px;font-size:13.5px}
.headline{font-size:22px;font-weight:800;letter-spacing:-.01em;margin:2px 2px 4px;color:var(--txt)}
.subline{color:var(--mut);font-size:13.5px;line-height:1.55;margin:0 2px 14px;max-width:80ch}
.foot{color:var(--mut);font-size:12.5px;text-align:center;padding:18px 0 6px}
table{color:var(--txt)!important} th{color:var(--mut)!important}
.brand{white-space:nowrap}
/* ---------- responsif ---------- */
@media (max-width:1100px){
 .kpis{grid-template-columns:repeat(2,minmax(0,1fr))}
 .kpi:last-child{grid-column:1/-1}
 .mcs{grid-template-columns:1fr}
}
@media (max-width:900px){
 .epoch{flex-direction:column;align-items:stretch;gap:10px}
 .epoch-r{text-align:left;max-width:none}
}
@media (max-width:640px){
 .gradio-container{padding-left:10px!important;padding-right:10px!important}
 .nav{padding:10px 2px 14px;gap:10px}
 .nav .chip:not(.user){display:none}
 .nav, .nav-r{flex-wrap:nowrap!important}
 .brand{font-size:17px}
 [role=tablist]{overflow-x:auto;flex-wrap:nowrap!important;scrollbar-width:none}
 [role=tablist]::-webkit-scrollbar{display:none}
 button[role=tab]{padding:7px 9px!important;font-size:13px!important;white-space:nowrap;flex-shrink:0}
 .kpi{padding:14px}
 .epoch{flex-direction:column;align-items:stretch;gap:10px}
 .epoch-r{text-align:left;max-width:none}
 .mc{padding:16px}
 .panel{padding:14px!important}
 .vd-big{font-size:26px}
 .headline{font-size:19px}
}
/* tabel contoh & tabel data: gulir di dalam kotaknya sendiri, bukan seluruh halaman */
.panel table, .gradio-container table{min-width:0}
.panel .table-wrap, .panel [class*=table-container], .panel .gallery{max-width:100%;overflow-x:auto}
.gradio-container .row > .column{min-width:min(100%,280px)}
@media (prefers-reduced-motion:reduce){*,*::before,*::after{animation:none!important;transition:none!important}}
"""

# Paksa mode gelap + animasi angka KPI menghitung naik
APP_JS = """() => {
  const on = () => { document.body.classList.add('dark'); document.documentElement.classList.add('dark'); };
  on(); new MutationObserver(on).observe(document.body, {attributes: true, attributeFilter: ['class']});
  if (matchMedia('(prefers-reduced-motion: reduce)').matches) return;
  const run = () => {
    const els = document.querySelectorAll('.kpi-n[data-to]');
    if (!els.length) return setTimeout(run, 150);
    els.forEach((el, i) => {
      const to = parseFloat(el.dataset.to), dec = +el.dataset.dec, pre = el.dataset.pre || '', suf = el.dataset.suf || '';
      const t0 = performance.now() + i * 80, dur = 1300;
      const step = t => { const k = Math.min(Math.max((t - t0) / dur, 0), 1), e = 1 - Math.pow(1 - k, 3);
        el.textContent = pre + (to * e).toLocaleString('en-US', {minimumFractionDigits: dec, maximumFractionDigits: dec}) + suf;
        if (k < 1) requestAnimationFrame(step); };
      requestAnimationFrame(step);
    });
  };
  run();
}"""

DARK = dict(body_background_fill="#0D0A14", block_background_fill="rgba(22,18,32,0.72)",
            block_border_color="rgba(255,255,255,0.07)", border_color_primary="rgba(255,255,255,0.07)",
            input_background_fill="#15111F", body_text_color="#ECE9F5", body_text_color_subdued="#8E87A6",
            block_label_text_color="#8E87A6", block_title_text_color="#ECE9F5",
            background_fill_primary="#120E1C", background_fill_secondary="#171222",
            color_accent_soft="rgba(139,124,255,0.18)", slider_color="#8B7CFF",
            checkbox_background_color_selected="#8B7CFF", table_even_background_fill="#15111F",
            table_odd_background_fill="#120E1C", table_border_color="rgba(255,255,255,0.07)")
theme = gr.themes.Base(primary_hue="violet", neutral_hue="slate",
                       font=[gr.themes.GoogleFont("Plus Jakarta Sans"), "sans-serif"]).set(
    **DARK, **{k + "_dark": v for k, v in DARK.items()})

table = metric_df.copy()
table.insert(0, "Model", table.index)
for c in METRICS:
    table[c] = table[c].map(lambda v: f"{v:.2%}")
table["Parameter terbaik"] = [", ".join(f"{k}={v}" for k, v in results[n]["params"].items())
                              for n in table.index]


# ---------- 7. Layout ----------
with gr.Blocks(title="EtherFee Lab") as demo:
    gr.HTML(NAV_HTML)
    with gr.Tabs():
        with gr.Tab("Dashboard"):
            with gr.Row(equal_height=False):
                with gr.Column(scale=8, min_width=300):
                    gr.HTML(KPI_HTML)
                    with gr.Column(elem_classes="plotwrap"):
                        gr.Plot(fig_hero(), label="Median fee transaksi (ETH) per interval waktu dan batas fee tinggi", show_label=True)
                    gr.HTML(CARDS_HTML)
                with gr.Column(scale=4, min_width=300, elem_classes="panel"):
                    gr.HTML("<div class='side-t'>Cek fee transaksi</div>"
                            "<div class='side-s'>Isi detail transaksi, lalu lihat putusan ketiga model sekaligus.</div>")
                    in_block = gr.Number(value=int(test["Blockno"].iloc[0]), label="Nomor blok", precision=0)
                    in_value = gr.Number(value=1.5, label="Nilai transaksi (ETH)")
                    in_hour = gr.Slider(0, 23, value=14, step=1, label="Jam (UTC)")
                    in_min = gr.Slider(0, 59, value=30, step=1, label="Menit")
                    in_day = gr.Dropdown(DAYS, value="Rabu", label="Hari")
                    go_btn = gr.Button("Cek fee transaksi", elem_classes="go")
                    out = gr.HTML("<div class='empty'>Hasil prediksi Logistic Regression, KNN, dan Random Forest akan muncul di sini.</div>")
                    gr.Examples(
                        examples=[[int(b), round(float(v), 4), int(h), int(mi), DAYS[int(d)]]
                                  for b, v, h, mi, d in test[FEATURES].sample(4, random_state=7).values],
                        inputs=[in_block, in_value, in_hour, in_min, in_day], label="Contoh dari data uji")
            go_btn.click(verdict, [in_block, in_value, in_hour, in_min, in_day], out,
                         queue=False)   # tanpa antrean: cocok untuk server serverless Vercel

        with gr.Tab("Bandingkan"):
            gr.HTML(f"""<div class='headline'>{BEST} paling baik membedakan fee tinggi dan rendah (ROC-AUC {best_auc:.1%})</div>
            <div class='subline'>ROC-AUC dipakai sebagai acuan karena tidak tertipu model yang selalu menebak satu kelas.
            F1 tinggi dengan AUC di bawah 50% berarti model hampir selalu menebak fee tinggi.
            Semua angka dihitung pada data uji yang tidak pernah dilihat model saat dilatih.</div>""")
            gr.Dataframe(table, interactive=False, wrap=True)
            with gr.Row():
                with gr.Column(elem_classes="plotwrap"):
                    gr.Plot(fig_metrics(), label="Metrik per model")
                with gr.Column(elem_classes="plotwrap"):
                    gr.Plot(fig_roc(), label="Kurva ROC")
            with gr.Row():
                for n in models:
                    with gr.Column(elem_classes="plotwrap"):
                        gr.Plot(fig_cm(n), label=f"Confusion matrix {n}")

        with gr.Tab("Data"):
            gr.HTML(f"""<div class='headline'>{len(data):,} transaksi setelah duplikat dibuang</div>
            <div class='subline'>Median fee data training {FEE_THRESHOLD:.6f} ETH menjadi garis pemisah fee tinggi dan rendah.</div>""")
            with gr.Row():
                with gr.Column(elem_classes="plotwrap"):
                    gr.Plot(fig_hero(), label="Median fee per interval waktu")
                with gr.Column(elem_classes="plotwrap"):
                    gr.Plot(fig_hourly(), label="Porsi fee tinggi per jam")
            gr.Dataframe(data[["Blockno", "DateTime (UTC)", "Value_IN(ETH)", "TxnFee(ETH)"]].tail(100),
                         interactive=False, label="100 transaksi terakhir")

    gr.HTML("<div class='foot'>Doni Sulistiyawan (12010223140055), Lab Teknologi Keuangan. "
            "Label fee tinggi/rendah adalah klasifikasi internal proyek, bukan estimasi gas resmi Ethereum.</div>")

# ---------- 8. Aplikasi ASGI untuk Vercel ----------
app = gr.mount_gradio_app(FastAPI(), demo, path="/", theme=theme, css=CSS, js=APP_JS,
                          ssr_mode=False, footer_links=[])

if __name__ == "__main__":   # jalankan lokal: python app.py
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=7860)
