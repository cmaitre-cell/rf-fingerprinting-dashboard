#!/usr/bin/env python3
"""
dashboard_rf.py
===============
Dashboard interactif de visualisation RF fingerprinting
Hackathon Albert School / Mines Paris PSL

Usage : python dashboard_rf.py
        Ouvrir http://127.0.0.1:8050
"""

import sys, os
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from pathlib import Path
import numpy as np
import pickle
import h5py

import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import dash
from dash import dcc, html, Input, Output, callback
import dash_bootstrap_components as dbc
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, accuracy_score
from scipy import signal as scipy_signal

# ── Paths ─────────────────────────────────────────────────────────────────────
BASE       = Path(__file__).parent
PKL_PATH   = BASE / "RML2016.10a_synthetic.pkl"
H5_PATH    = BASE / "datasets" / "RF_fingerprinting_IoT" / "RadioSpin_RF_fingerprinting.h5"
AIS_PATH   = BASE / "datasets" / "AIS_NMEA_sample" / "nmea-sample.txt"

# ── Palette ───────────────────────────────────────────────────────────────────
PALETTE = px.colors.qualitative.Bold
MOD_COLORS = {}

# ══════════════════════════════════════════════════════════════════════════════
# CHARGEMENT DES DONNÉES (une seule fois)
# ══════════════════════════════════════════════════════════════════════════════

print("Chargement des données...", flush=True)

# RadioML synthétique
rml_data, rml_mods, rml_snrs = {}, [], []
if PKL_PATH.exists():
    with open(PKL_PATH, "rb") as f:
        rml_raw = pickle.load(f)
    rml_mods = sorted(set(m for m, _ in rml_raw.keys()))
    rml_snrs = sorted(set(s for _, s in rml_raw.keys()))
    rml_data = rml_raw
    MOD_COLORS = {m: PALETTE[i % len(PALETTE)] for i, m in enumerate(rml_mods)}
    print(f"  RadioML : {len(rml_mods)} mods × {len(rml_snrs)} SNR")
else:
    print(f"  RadioML non trouvé : {PKL_PATH}")

# RF IoT fingerprinting
iot_data = {}
if H5_PATH.exists():
    with h5py.File(H5_PATH, "r") as f:
        iot_data = {
            "X_train": f["X_train"][:],
            "Y_train": f["Y_train"][:],
            "X_test":  f["X_test"][:],
            "Y_test":  f["Y_test"][:],
        }
    print(f"  IoT H5  : {iot_data['X_train'].shape[0] + iot_data['X_test'].shape[0]} échantillons, "
          f"{len(np.unique(iot_data['Y_train']))} devices")
else:
    print(f"  IoT H5 non trouvé : {H5_PATH}")

print("Données chargées.", flush=True)

# ── AIS données navires ────────────────────────────────────────────────────────
ais_vessels   = {}   # MMSI -> {name, callsign, ship_type, destination}
ais_positions = []   # [{mmsi, lat, lon, speed, course, status}]

SHIP_TYPE_NAMES = {
    0: "Non défini", 20: "WIG", 30: "Pêche", 31: "Remorquage", 32: "Remorquage lourd",
    33: "Dragage", 34: "Opérations plongée", 35: "Militaire", 36: "Voile",
    37: "Embarcation plaisance", 40: "HSC", 50: "Pilote", 51: "SAR", 52: "Remorqueur",
    60: "Passagers", 61: "Passagers", 62: "Passagers", 63: "Passagers",
    70: "Cargo", 71: "Cargo", 72: "Cargo", 73: "Cargo", 74: "Cargo",
    75: "Cargo", 76: "Cargo", 77: "Cargo", 78: "Cargo", 79: "Cargo",
    80: "Pétrolier", 81: "Pétrolier", 82: "Pétrolier", 83: "Pétrolier",
    84: "Pétrolier", 89: "Pétrolier",
    90: "Autre", 99: "Autre",
}

if AIS_PATH.exists():
    try:
        from pyais import NMEAMessage
        errors_ais = 0
        with open(AIS_PATH, "r", errors="replace") as _f:
            _lines = _f.readlines()
        for _line in _lines:
            _line = _line.strip()
            if not _line:
                continue
            try:
                _msg = NMEAMessage(_line.encode())
                _d   = _msg.decode().asdict()
                _mmsi = _d.get("mmsi")
                _mt   = _d.get("msg_type", 0)
                if _mt in (1, 2, 3):
                    _lat, _lon = _d.get("lat"), _d.get("lon")
                    if _lat and _lon and -90 < _lat < 90 and -180 < _lon < 180:
                        ais_positions.append({
                            "mmsi":   _mmsi,
                            "lat":    round(_lat, 4),
                            "lon":    round(_lon, 4),
                            "speed":  _d.get("speed", 0),
                            "course": _d.get("course", 0),
                            "status": _d.get("status", 0),
                        })
                        ais_vessels.setdefault(_mmsi, {"positions": 0})
                        ais_vessels[_mmsi]["positions"] = ais_vessels[_mmsi].get("positions", 0) + 1
                elif _mt == 18:
                    _lat, _lon = _d.get("lat"), _d.get("lon")
                    if _lat and _lon and -90 < _lat < 90 and -180 < _lon < 180:
                        ais_positions.append({
                            "mmsi":   _mmsi,
                            "lat":    round(_lat, 4),
                            "lon":    round(_lon, 4),
                            "speed":  _d.get("speed", 0),
                            "course": _d.get("course", 0),
                            "status": 0,
                        })
                elif _mt == 5:
                    ais_vessels.setdefault(_mmsi, {})
                    ais_vessels[_mmsi].update({
                        "name":        _d.get("shipname", "").strip(),
                        "callsign":    _d.get("callsign", "").strip(),
                        "ship_type":   _d.get("ship_type", 0),
                        "destination": _d.get("destination", "").strip(),
                    })
            except Exception:
                errors_ais += 1
        print(f"  AIS     : {len(ais_positions)} positions, {len(ais_vessels)} navires")
    except ImportError:
        print("  AIS     : pyais non installé")
else:
    print(f"  AIS NMEA non trouvé : {AIS_PATH}")

# ══════════════════════════════════════════════════════════════════════════════
# FONCTIONS DE FIGURES
# ══════════════════════════════════════════════════════════════════════════════

# ── 1. Heatmap accuracy par (mod, SNR) ────────────────────────────────────────
def fig_accuracy_heatmap():
    if not rml_data:
        return go.Figure().update_layout(title="Données RadioML non disponibles")

    # Classifier rapide par SNR
    acc_matrix = np.zeros((len(rml_mods), len(rml_snrs)))
    for j, snr in enumerate(rml_snrs):
        X, y = [], []
        for i, mod in enumerate(rml_mods):
            samples = rml_data[(mod, snr)]           # (1000, 2, 128)
            flat    = samples.reshape(len(samples), -1)
            X.append(flat[:200])                      # 200 par classe pour vitesse
            y.extend([i] * 200)
        X = np.vstack(X)
        y = np.array(y)
        X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.3, random_state=42)
        clf = RandomForestClassifier(n_estimators=20, n_jobs=-1, random_state=42)
        clf.fit(X_tr, y_tr)
        for i, mod in enumerate(rml_mods):
            mask = y_te == i
            if mask.sum() > 0:
                acc_matrix[i, j] = accuracy_score(y_te[mask], clf.predict(X_te[mask]))

    fig = go.Figure(go.Heatmap(
        z=acc_matrix * 100,
        x=[f"{s} dB" for s in rml_snrs],
        y=rml_mods,
        colorscale="RdYlGn",
        zmin=0, zmax=100,
        text=np.round(acc_matrix * 100, 0).astype(int),
        texttemplate="%{text}%",
        colorbar=dict(title="Accuracy (%)")
    ))
    fig.update_layout(
        title="Accuracy par modulation et SNR (RandomForest)",
        xaxis_title="SNR (dB)",
        yaxis_title="Modulation",
        height=420,
        margin=dict(l=80, r=20, t=50, b=60),
        paper_bgcolor="#0f1117",
        plot_bgcolor="#0f1117",
        font=dict(color="white"),
    )
    return fig


# ── 2. Constellation IQ ───────────────────────────────────────────────────────
def fig_constellation(mod_name, snr_val):
    if not rml_data or (mod_name, snr_val) not in rml_data:
        return go.Figure()

    samples = rml_data[(mod_name, snr_val)]   # (1000, 2, 128)
    I = samples[:, 0, :].flatten()
    Q = samples[:, 1, :].flatten()

    # Sous-échantillonner pour lisibilité
    idx = np.random.choice(len(I), min(3000, len(I)), replace=False)

    fig = go.Figure(go.Scattergl(
        x=I[idx], y=Q[idx],
        mode="markers",
        marker=dict(size=2, color=MOD_COLORS.get(mod_name, "#00d4ff"),
                    opacity=0.5),
    ))
    fig.update_layout(
        title=f"Constellation IQ — {mod_name} @ {snr_val} dB",
        xaxis_title="I (In-phase)",
        yaxis_title="Q (Quadrature)",
        height=380,
        margin=dict(l=50, r=20, t=50, b=50),
        paper_bgcolor="#0f1117",
        plot_bgcolor="#161b22",
        font=dict(color="white"),
        xaxis=dict(gridcolor="#2d3748"),
        yaxis=dict(gridcolor="#2d3748", scaleanchor="x"),
    )
    return fig


# ── 3. Forme d'onde I/Q ───────────────────────────────────────────────────────
def fig_waveform(mod_name, snr_val):
    if not rml_data or (mod_name, snr_val) not in rml_data:
        return go.Figure()

    sample = rml_data[(mod_name, snr_val)][0]  # 1er vecteur (2, 128)
    t = np.arange(128)
    color = MOD_COLORS.get(mod_name, "#00d4ff")

    fig = make_subplots(rows=2, cols=1, shared_xaxes=True,
                        subplot_titles=("Canal I (In-phase)", "Canal Q (Quadrature)"),
                        vertical_spacing=0.12)

    fig.add_trace(go.Scatter(x=t, y=sample[0], line=dict(color=color, width=1.5),
                             name="I"), row=1, col=1)
    fig.add_trace(go.Scatter(x=t, y=sample[1], line=dict(color="#ff6b6b", width=1.5),
                             name="Q"), row=2, col=1)

    fig.update_layout(
        title=f"Forme d'onde IQ — {mod_name} @ {snr_val} dB",
        height=340,
        margin=dict(l=50, r=20, t=60, b=40),
        paper_bgcolor="#0f1117",
        plot_bgcolor="#161b22",
        font=dict(color="white"),
        showlegend=True,
        legend=dict(bgcolor="rgba(0,0,0,0)"),
    )
    for row in [1, 2]:
        fig.update_xaxes(gridcolor="#2d3748", row=row, col=1)
        fig.update_yaxes(gridcolor="#2d3748", row=row, col=1)
    return fig


# ── 4. Spectrogram ────────────────────────────────────────────────────────────
def fig_spectrogram(mod_name, snr_val):
    if not rml_data or (mod_name, snr_val) not in rml_data:
        return go.Figure()

    samples = rml_data[(mod_name, snr_val)]   # (1000, 2, 128)
    # Concaténer 20 vecteurs pour avoir plus d'échantillons
    n_concat = 20
    I = samples[:n_concat, 0, :].flatten()
    Q = samples[:n_concat, 1, :].flatten()
    iq_complex = I + 1j * Q

    f, t_spec, Sxx = scipy_signal.spectrogram(
        iq_complex, fs=1.0, nperseg=32, noverlap=24, return_onesided=False
    )
    Sxx_db = 10 * np.log10(np.abs(np.fft.fftshift(Sxx, axes=0)) + 1e-12)

    fig = go.Figure(go.Heatmap(
        z=Sxx_db,
        x=t_spec,
        y=np.fft.fftshift(f),
        colorscale="Viridis",
        colorbar=dict(title="dB"),
    ))
    fig.update_layout(
        title=f"Spectrogramme — {mod_name} @ {snr_val} dB",
        xaxis_title="Temps (échantillons)",
        yaxis_title="Fréquence normalisée",
        height=340,
        margin=dict(l=60, r=20, t=50, b=50),
        paper_bgcolor="#0f1117",
        plot_bgcolor="#0f1117",
        font=dict(color="white"),
    )
    return fig


# ── 5. Densité spectrale de puissance (PSD) ───────────────────────────────────
def fig_psd_comparison(snr_val=0):
    if not rml_data:
        return go.Figure()

    fig = go.Figure()
    mods_to_show = rml_mods  # toutes

    for mod in mods_to_show:
        if (mod, snr_val) not in rml_data:
            continue
        samples = rml_data[(mod, snr_val)]
        I = samples[:, 0, :].flatten()
        Q = samples[:, 1, :].flatten()
        iq = I + 1j * Q
        freqs, psd = scipy_signal.welch(iq, fs=1.0, nperseg=64, return_onesided=False)
        freqs = np.fft.fftshift(freqs)
        psd   = np.fft.fftshift(psd)
        psd_db = 10 * np.log10(np.abs(psd) + 1e-12)
        fig.add_trace(go.Scatter(
            x=freqs, y=psd_db,
            name=mod,
            line=dict(color=MOD_COLORS.get(mod, "#fff"), width=1.5),
        ))

    fig.update_layout(
        title=f"PSD comparée — toutes modulations @ {snr_val} dB",
        xaxis_title="Fréquence normalisée",
        yaxis_title="PSD (dB/Hz)",
        height=400,
        margin=dict(l=60, r=20, t=50, b=50),
        paper_bgcolor="#0f1117",
        plot_bgcolor="#161b22",
        font=dict(color="white"),
        xaxis=dict(gridcolor="#2d3748"),
        yaxis=dict(gridcolor="#2d3748"),
        legend=dict(bgcolor="rgba(0,0,0,0.3)", font=dict(size=10)),
    )
    return fig


# ── 6. PCA / t-SNE IoT devices ────────────────────────────────────────────────
def fig_pca_devices(method="PCA"):
    if not iot_data:
        return go.Figure().update_layout(title="Données IoT non disponibles")

    X = np.vstack([iot_data["X_train"], iot_data["X_test"]])
    y = np.concatenate([iot_data["Y_train"], iot_data["Y_test"]])
    n_devices = len(np.unique(y))
    dev_colors = px.colors.qualitative.Bold

    if method == "t-SNE":
        reducer = TSNE(n_components=2, random_state=42, perplexity=30, n_iter=500)
        X2d = reducer.fit_transform(X)
        title = "t-SNE — Séparation des 10 devices IoT"
    else:
        reducer = PCA(n_components=2)
        X2d = reducer.fit_transform(X)
        var = reducer.explained_variance_ratio_
        title = f"PCA — PC1 {var[0]*100:.1f}% | PC2 {var[1]*100:.1f}%"

    fig = go.Figure()
    for dev in sorted(np.unique(y)):
        mask = y == dev
        fig.add_trace(go.Scatter(
            x=X2d[mask, 0], y=X2d[mask, 1],
            mode="markers",
            name=f"Device {int(dev)}",
            marker=dict(size=5, color=dev_colors[int(dev) % len(dev_colors)], opacity=0.7),
        ))

    fig.update_layout(
        title=title,
        height=420,
        margin=dict(l=50, r=20, t=50, b=50),
        paper_bgcolor="#0f1117",
        plot_bgcolor="#161b22",
        font=dict(color="white"),
        xaxis=dict(gridcolor="#2d3748"),
        yaxis=dict(gridcolor="#2d3748"),
        legend=dict(bgcolor="rgba(0,0,0,0.3)"),
    )
    return fig


# ── 7. Matrice de confusion IoT ───────────────────────────────────────────────
def fig_confusion_iot():
    if not iot_data:
        return go.Figure()

    X_tr, y_tr = iot_data["X_train"], iot_data["Y_train"]
    X_te, y_te = iot_data["X_test"],  iot_data["Y_test"]
    clf = RandomForestClassifier(n_estimators=100, n_jobs=-1, random_state=42)
    clf.fit(X_tr, y_tr)
    y_pred = clf.predict(X_te)
    cm = confusion_matrix(y_te, y_pred)
    acc = accuracy_score(y_te, y_pred)

    labels = [f"Dev {i}" for i in range(cm.shape[0])]
    fig = go.Figure(go.Heatmap(
        z=cm,
        x=labels, y=labels,
        colorscale="Blues",
        text=cm,
        texttemplate="%{text}",
        colorbar=dict(title="Count"),
    ))
    fig.update_layout(
        title=f"Matrice de confusion — RF IoT (Accuracy: {acc*100:.1f}%)",
        xaxis_title="Prédit",
        yaxis_title="Réel",
        height=420,
        margin=dict(l=70, r=20, t=60, b=60),
        paper_bgcolor="#0f1117",
        plot_bgcolor="#161b22",
        font=dict(color="white"),
    )
    return fig


# ── 8. Distribution SNR par modulation ────────────────────────────────────────
def fig_accuracy_vs_snr(mods_selected=None):
    if not rml_data:
        return go.Figure()
    if mods_selected is None:
        mods_selected = ["GFSK", "BPSK", "QPSK", "QAM16", "AM-DSB", "WBFM"]

    fig = go.Figure()
    for mod in mods_selected:
        accs = []
        for snr in rml_snrs:
            if (mod, snr) not in rml_data:
                accs.append(None)
                continue
            samples = rml_data[(mod, snr)]
            flat = samples.reshape(len(samples), -1)
            lbl  = np.zeros(len(flat), dtype=int)
            # Fake binary: mod vs tout le reste @ ce SNR
            rest_mod = [m for m in rml_mods if m != mod][0]
            rest = rml_data[(rest_mod, snr)].reshape(1000, -1)
            X_all = np.vstack([flat[:500], rest[:500]])
            y_all = np.array([1]*500 + [0]*500)
            X_tr, X_te, y_tr, y_te = train_test_split(X_all, y_all, test_size=0.3, random_state=0)
            clf = RandomForestClassifier(n_estimators=15, random_state=0)
            clf.fit(X_tr, y_tr)
            accs.append(accuracy_score(y_te, clf.predict(X_te)) * 100)

        fig.add_trace(go.Scatter(
            x=rml_snrs, y=accs,
            name=mod,
            mode="lines+markers",
            line=dict(color=MOD_COLORS.get(mod, "#fff"), width=2),
            marker=dict(size=5),
        ))

    fig.add_hline(y=50, line_dash="dot", line_color="gray",
                  annotation_text="Baseline aléatoire (binaire)", annotation_font_color="gray")
    fig.update_layout(
        title="Accuracy de détection (binary 1-vs-1) en fonction du SNR",
        xaxis_title="SNR (dB)",
        yaxis_title="Accuracy (%)",
        yaxis_range=[40, 105],
        height=380,
        margin=dict(l=60, r=20, t=50, b=50),
        paper_bgcolor="#0f1117",
        plot_bgcolor="#161b22",
        font=dict(color="white"),
        xaxis=dict(gridcolor="#2d3748"),
        yaxis=dict(gridcolor="#2d3748"),
        legend=dict(bgcolor="rgba(0,0,0,0.3)"),
    )
    return fig


# ── 9. Feature importance IoT ─────────────────────────────────────────────────
def fig_feature_importance():
    if not iot_data:
        return go.Figure()

    clf = RandomForestClassifier(n_estimators=100, n_jobs=-1, random_state=42)
    clf.fit(iot_data["X_train"], iot_data["Y_train"])
    importances = clf.feature_importances_
    idx_sorted = np.argsort(importances)[::-1][:30]

    fig = go.Figure(go.Bar(
        x=[f"F{i}" for i in idx_sorted],
        y=importances[idx_sorted],
        marker_color="#00d4ff",
    ))
    fig.update_layout(
        title="Top 30 features importantes (RandomForest — RF IoT dataset)",
        xaxis_title="Feature index",
        yaxis_title="Importance",
        height=320,
        margin=dict(l=50, r=20, t=50, b=50),
        paper_bgcolor="#0f1117",
        plot_bgcolor="#161b22",
        font=dict(color="white"),
        xaxis=dict(gridcolor="#2d3748"),
        yaxis=dict(gridcolor="#2d3748"),
    )
    return fig


# ── 10. Résumé datasets (bar chart scores) ────────────────────────────────────
def fig_datasets_scores():
    datasets_info = [
        ("RadioML 2018.01",                  75, "DeepSig",     "RF générique", True),
        ("ADS-B RF Fingerprinting",          70, "IEEE DataPort","ADS-B (AIS)", True),
        ("LoRa RF Fingerprinting (IEEE)",    70, "IEEE DataPort","RF générique", False),
        ("LoRa Fingerprinting (Danev)",      70, "Zenodo",       "RF générique", False),
        ("ORACLE WiFi Fingerprinting",       68, "Oxford/GitHub","RF générique", False),
        ("RadioML 2016.10A",                 55, "DeepSig",      "RF générique", False),
        ("SatIQ Satellite Auth",             55, "Harvard DV",   "RF générique", False),
        ("INRIA IQ RF Fingerprinting",       50, "Zenodo",       "RF générique", False),
        ("AIS Data (Ålesund)",               50, "Zenodo",       "Maritime",     False),
        ("RF IoT (RadioSpin) [TÉLÉCHARGÉ]",  45, "Zenodo",       "RF IoT",       True),
        ("RadioML Synthétique [GÉNÉRÉ]",     55, "Local",        "RF générique", True),
    ]

    names   = [d[0] for d in datasets_info]
    scores  = [d[1] for d in datasets_info]
    sources = [d[2] for d in datasets_info]
    domains = [d[3] for d in datasets_info]
    avail   = [d[4] for d in datasets_info]

    colors = ["#00d4ff" if a else "#3d5a80" for a in avail]
    borders= ["#ffffff" if a else "#3d5a80" for a in avail]

    fig = go.Figure(go.Bar(
        x=scores,
        y=names,
        orientation="h",
        marker=dict(color=colors, line=dict(color=borders, width=1.5)),
        text=[f"{s}/100" for s in scores],
        textposition="outside",
        customdata=list(zip(sources, domains, ["Disponible" if a else "Manuel" for a in avail])),
        hovertemplate="<b>%{y}</b><br>Score: %{x}/100<br>Source: %{customdata[0]}<br>Domaine: %{customdata[1]}<br>Statut: %{customdata[2]}<extra></extra>",
    ))
    fig.add_vline(x=40, line_dash="dot", line_color="#f0a500",
                  annotation_text="Seuil retenu (40)", annotation_font_color="#f0a500")

    fig.update_layout(
        title="Scores des datasets RF — bleu = disponible localement",
        xaxis_title="Score /100",
        xaxis_range=[0, 110],
        height=420,
        margin=dict(l=250, r=80, t=50, b=50),
        paper_bgcolor="#0f1117",
        plot_bgcolor="#161b22",
        font=dict(color="white"),
        xaxis=dict(gridcolor="#2d3748"),
        yaxis=dict(gridcolor="#2d3748"),
    )
    return fig


# ══════════════════════════════════════════════════════════════════════════════
# ── AIS : toutes les figures maritimes ────────────────────────────────────────
def fig_ais_all():
    """Retourne (carte, speed hist, ship types bar, density map)."""

    DARK = dict(paper_bgcolor="#0f1117", plot_bgcolor="#161b22",
                font=dict(color="white"), margin=dict(l=50, r=20, t=50, b=50))

    if not ais_positions:
        empty = go.Figure().update_layout(title="Données AIS non disponibles", **DARK)
        return empty, empty, empty, empty

    import pandas as pd
    df_pos = pd.DataFrame(ais_positions)
    df_pos["speed"] = pd.to_numeric(df_pos["speed"], errors="coerce")
    df_pos["course"] = pd.to_numeric(df_pos["course"], errors="coerce")

    # ── 1. Carte mondiale des navires ─────────────────────────────────────────
    # Sous-échantillonner pour la lisibilité (max 15 000 points)
    df_map = df_pos.sample(min(15000, len(df_pos)), random_state=42)

    # Couleur par vitesse
    fig_map = go.Figure(go.Scattergeo(
        lat=df_map["lat"],
        lon=df_map["lon"],
        mode="markers",
        marker=dict(
            size=3,
            color=df_map["speed"].clip(0, 25),
            colorscale="Plasma",
            colorbar=dict(title="Vitesse (nœuds)", thickness=12, len=0.6),
            opacity=0.6,
            cmin=0, cmax=25,
        ),
        text=[f"MMSI: {m}<br>Vit: {s:.1f} nd<br>Cap: {c:.0f}°"
              for m, s, c in zip(df_map["mmsi"],
                                  df_map["speed"].fillna(0),
                                  df_map["course"].fillna(0))],
        hoverinfo="text",
        name="",
    ))
    fig_map.update_geos(
        projection_type="natural earth",
        showland=True, landcolor="#1c2333",
        showocean=True, oceancolor="#0d1b2a",
        showcoastlines=True, coastlinecolor="#2d4a6b",
        showframe=False,
        bgcolor="#0f1117",
    )
    fig_map.update_layout(
        title=f"Carte AIS — {len(df_pos):,} positions / {len(ais_vessels):,} navires",
        height=480,
        paper_bgcolor="#0f1117",
        font=dict(color="white"),
        margin=dict(l=0, r=0, t=45, b=0),
        geo=dict(bgcolor="#0f1117"),
    )

    # ── 2. Distribution des vitesses ──────────────────────────────────────────
    speeds = df_pos["speed"].dropna()
    speeds = speeds[(speeds >= 0) & (speeds < 50)]
    fig_speed = go.Figure(go.Histogram(
        x=speeds, nbinsx=60,
        marker_color="#00d4ff", opacity=0.85,
        name="Vitesse",
    ))
    # Zones de vitesse annotées
    for x0, x1, label, col in [
        (0, 1, "À l'arrêt", "#ff6b6b"),
        (1, 5, "Manœuvre", "#f0a500"),
        (10, 20, "Navigation", "#00ff88"),
    ]:
        fig_speed.add_vrect(x0=x0, x1=x1, fillcolor=col, opacity=0.08,
                            annotation_text=label, annotation_position="top left",
                            annotation_font_color=col)
    fig_speed.update_layout(
        title="Distribution des vitesses (nœuds)",
        xaxis_title="Vitesse (nœuds)", yaxis_title="Nombre de messages",
        height=300,
        xaxis=dict(gridcolor="#2d3748"),
        yaxis=dict(gridcolor="#2d3748"),
        **DARK,
    )

    # ── 3. Types de navires ───────────────────────────────────────────────────
    type_counts = {}
    for info in ais_vessels.values():
        st = info.get("ship_type", 0) or 0
        # Regrouper par dizaine
        cat = (st // 10) * 10
        label = SHIP_TYPE_NAMES.get(cat, f"Type {cat}")
        type_counts[label] = type_counts.get(label, 0) + 1

    # Top 12
    top = sorted(type_counts.items(), key=lambda x: x[1], reverse=True)[:12]
    labels_t = [t[0] for t in top]
    counts_t = [t[1] for t in top]

    fig_types = go.Figure(go.Bar(
        x=counts_t, y=labels_t, orientation="h",
        marker_color=px.colors.qualitative.Bold[:len(top)],
        text=counts_t, textposition="outside",
    ))
    fig_types.update_layout(
        title="Types de navires (déclarations AIS Type 5)",
        xaxis_title="Navires uniques",
        height=350,
        xaxis=dict(gridcolor="#2d3748"),
        yaxis=dict(gridcolor="#2d3748"),
        margin=dict(l=130, r=60, t=50, b=50),
        **{k: v for k, v in DARK.items() if k != "margin"},
    )

    # ── 4. Densité géographique (heatmap lat/lon) ─────────────────────────────
    # Heatmap lat/lon en grille (Scattergeo coloré par densité, plus compatible)
    # Bins lat/lon pour calculer la densité
    lat_bins = np.linspace(-80, 80, 60)
    lon_bins = np.linspace(-180, 180, 90)
    density, _, _ = np.histogram2d(
        df_map["lat"].clip(-80, 80),
        df_map["lon"].clip(-180, 180),
        bins=[lat_bins, lon_bins]
    )
    lat_centers = (lat_bins[:-1] + lat_bins[1:]) / 2
    lon_centers = (lon_bins[:-1] + lon_bins[1:]) / 2
    lat_grid, lon_grid = np.meshgrid(lat_centers, lon_centers, indexing="ij")
    mask_d = density.flatten() > 0
    fig_density = go.Figure(go.Scattergeo(
        lat=lat_grid.flatten()[mask_d],
        lon=lon_grid.flatten()[mask_d],
        mode="markers",
        marker=dict(
            size=np.log1p(density.flatten()[mask_d]) * 2 + 2,
            color=density.flatten()[mask_d],
            colorscale="Hot",
            colorbar=dict(title="Navires"),
            opacity=0.7,
            cmin=0,
        ),
        hoverinfo="skip",
        name="",
    ))
    fig_density.update_geos(
        projection_type="natural earth",
        showland=True, landcolor="#1c2333",
        showocean=True, oceancolor="#0d1b2a",
        showcoastlines=True, coastlinecolor="#2d4a6b",
        bgcolor="#0f1117",
    )
    fig_density.update_layout(
        title="Carte de densité — trafic maritime mondial",
        height=480,
        paper_bgcolor="#0f1117",
        font=dict(color="white"),
        margin=dict(l=0, r=0, t=45, b=0),
        geo=dict(bgcolor="#0f1117"),
    )

    return fig_map, fig_speed, fig_types, fig_density


# ══════════════════════════════════════════════════════════════════════════════
# PRÉ-CALCULS LOURDS (une seule fois au démarrage)
# ══════════════════════════════════════════════════════════════════════════════

print("Pré-calcul de la heatmap accuracy (peut prendre ~60s)...", flush=True)
FIG_HEATMAP     = fig_accuracy_heatmap()
print("  heatmap OK")
FIG_PCA_IOT     = fig_pca_devices("PCA")
print("  PCA OK")
FIG_CONFUSION   = fig_confusion_iot()
print("  confusion OK")
FIG_FEAT_IMP    = fig_feature_importance()
print("  feature importance OK")
FIG_SCORES      = fig_datasets_scores()
print("  scores OK")
FIG_PSD         = fig_psd_comparison(snr_val=0)
print("  PSD OK")
FIG_ACC_SNR     = fig_accuracy_vs_snr()
print("  acc vs SNR OK")
FIG_AIS_MAP, FIG_AIS_SPEED, FIG_AIS_TYPES, FIG_AIS_DENSITY = fig_ais_all()
print("  AIS OK")
print("Tous les graphiques pré-calculés.\n")


# ══════════════════════════════════════════════════════════════════════════════
# LAYOUT DASH
# ══════════════════════════════════════════════════════════════════════════════

def _build_vessel_table():
    """Table HTML des 15 navires les plus actifs (plus de messages)."""
    named = [(mmsi, info) for mmsi, info in ais_vessels.items() if info.get("name")]
    top = sorted(named, key=lambda x: x[1].get("positions", 0), reverse=True)[:15]
    rows = []
    for mmsi, info in top:
        rows.append(html.Tr([
            html.Td(str(mmsi), style={"fontSize":"0.7rem","color":"#8b949e","padding":"3px 6px"}),
            html.Td(info.get("name","?")[:18], style={"fontSize":"0.75rem","color":"#cdd9e5","padding":"3px 6px"}),
            html.Td(info.get("destination","")[:12], style={"fontSize":"0.7rem","color":"#8b949e","padding":"3px 6px"}),
            html.Td(str(info.get("positions",0)), style={"fontSize":"0.7rem","color":"#00d4ff","padding":"3px 6px","textAlign":"right"}),
        ]))
    return html.Table(
        [html.Thead(html.Tr([
            html.Th("MMSI",   style={"color":"#484f58","fontSize":"0.7rem","padding":"3px 6px"}),
            html.Th("Nom",    style={"color":"#484f58","fontSize":"0.7rem","padding":"3px 6px"}),
            html.Th("Dest.",  style={"color":"#484f58","fontSize":"0.7rem","padding":"3px 6px"}),
            html.Th("Pos.",   style={"color":"#484f58","fontSize":"0.7rem","padding":"3px 6px"}),
        ]))] + rows,
        style={"width":"100%","borderCollapse":"collapse","backgroundColor":"#161b22",
               "border":"1px solid #2d3748","borderRadius":"6px"},
    )


app = dash.Dash(
    __name__,
    external_stylesheets=[dbc.themes.CYBORG],
    title="RF Fingerprinting Dashboard"
)

CARD = {"backgroundColor": "#161b22", "border": "1px solid #2d3748",
        "borderRadius": "8px", "padding": "12px", "marginBottom": "16px"}

HEADER = dbc.Navbar(
    dbc.Container([
        html.Div([
            html.Span("RF Fingerprinting", style={"fontSize": "1.4rem",
                      "fontWeight": "700", "color": "#00d4ff"}),
            html.Span(" — Dashboard Hackathon", style={"fontSize": "1rem",
                      "color": "#8b949e", "marginLeft": "8px"}),
        ]),
        html.Div([
            dbc.Badge(f"{len(rml_mods)} modulations", color="info", className="me-2"),
            dbc.Badge(f"{len(rml_snrs)} SNR", color="secondary", className="me-2"),
            dbc.Badge("220 000 vecteurs IQ", color="success"),
        ]),
    ], fluid=True),
    color="#0d1117", dark=True, sticky="top",
)

# KPI Cards
def kpi_card(label, value, color="#00d4ff"):
    return dbc.Col(
        html.Div([
            html.P(label, style={"color": "#8b949e", "margin": "0", "fontSize": "0.8rem"}),
            html.H4(value, style={"color": color, "margin": "0", "fontWeight": "700"}),
        ], style=CARD),
        width=2
    )

KPIS = dbc.Row([
    kpi_card("Modulations RF", "11 classes"),
    kpi_card("Vecteurs IQ", "220 000"),
    kpi_card("Devices IoT", "10 — 99% acc", "#00ff88"),
    kpi_card("GFSK F1-score", "0.89", "#f0a500"),
    kpi_card("Navires AIS", f"{len(ais_vessels):,}", "#a78bfa"),
    kpi_card("Positions AIS", f"{len(ais_positions):,}", "#a78bfa"),
], className="mb-2")

# Onglets
TABS = dbc.Tabs([

    # ── Tab 1 : Vue globale ────────────────────────────────────────────────────
    dbc.Tab(label="Vue globale", tab_id="tab-overview", children=[
        dbc.Row([
            dbc.Col(dcc.Graph(figure=FIG_SCORES), width=12),
        ]),
        dbc.Row([
            dbc.Col(dcc.Graph(figure=FIG_HEATMAP), width=12),
        ]),
    ]),

    # ── Tab 2 : Analyse signal RadioML ────────────────────────────────────────
    dbc.Tab(label="Analyse signal RadioML", tab_id="tab-signal", children=[
        dbc.Row([
            dbc.Col([
                html.Label("Modulation", style={"color": "#8b949e"}),
                dcc.Dropdown(
                    id="dd-mod",
                    options=[{"label": m, "value": m} for m in rml_mods],
                    value=rml_mods[3] if rml_mods else None,  # BPSK
                    clearable=False,
                    style={"backgroundColor": "#161b22", "color": "#fff"},
                ),
            ], width=4),
            dbc.Col([
                html.Label("SNR (dB)", style={"color": "#8b949e"}),
                dcc.Slider(
                    id="sl-snr",
                    min=min(rml_snrs) if rml_snrs else -20,
                    max=max(rml_snrs) if rml_snrs else 18,
                    step=2,
                    value=0,
                    marks={s: f"{s}" for s in rml_snrs[::4]},
                    tooltip={"placement": "bottom", "always_visible": False},
                ),
            ], width=8),
        ], className="mb-3"),
        dbc.Row([
            dbc.Col(dcc.Graph(id="graph-constellation"), width=4),
            dbc.Col(dcc.Graph(id="graph-waveform"),      width=8),
        ]),
        dbc.Row([
            dbc.Col(dcc.Graph(id="graph-spectrogram"), width=6),
            dbc.Col(dcc.Graph(figure=FIG_PSD),          width=6),
        ]),
    ]),

    # ── Tab 3 : Accuracy vs SNR ───────────────────────────────────────────────
    dbc.Tab(label="Accuracy vs SNR", tab_id="tab-accuracy", children=[
        dbc.Row([
            dbc.Col([
                html.Label("Modulations à afficher", style={"color": "#8b949e"}),
                dcc.Checklist(
                    id="chk-mods",
                    options=[{"label": f"  {m}", "value": m} for m in rml_mods],
                    value=["GFSK", "BPSK", "QPSK", "QAM16", "AM-DSB", "WBFM"],
                    inline=True,
                    inputStyle={"marginRight": "4px"},
                    labelStyle={"marginRight": "16px", "color": "#cdd9e5"},
                ),
            ], width=12),
        ], className="mb-3"),
        dbc.Row([
            dbc.Col(dcc.Graph(id="graph-acc-snr"), width=12),
        ]),
        dbc.Row([
            dbc.Col(dcc.Graph(figure=FIG_HEATMAP), width=12),
        ]),
    ]),

    # ── Tab 4 : RF IoT Fingerprinting ─────────────────────────────────────────
    dbc.Tab(label="RF IoT Fingerprinting", tab_id="tab-iot", children=[
        dbc.Row([
            dbc.Col([
                html.Label("Réduction dimensionnelle", style={"color": "#8b949e"}),
                dcc.RadioItems(
                    id="radio-reducer",
                    options=[{"label": "  PCA", "value": "PCA"},
                             {"label": "  t-SNE", "value": "t-SNE"}],
                    value="PCA",
                    inline=True,
                    inputStyle={"marginRight": "4px"},
                    labelStyle={"marginRight": "20px", "color": "#cdd9e5"},
                ),
            ], width=6),
        ], className="mb-3"),
        dbc.Row([
            dbc.Col(dcc.Graph(id="graph-pca"), width=6),
            dbc.Col(dcc.Graph(figure=FIG_CONFUSION), width=6),
        ]),
        dbc.Row([
            dbc.Col(dcc.Graph(figure=FIG_FEAT_IMP), width=12),
        ]),
    ]),

    # ── Tab 5 : Données navires AIS ───────────────────────────────────────────
    dbc.Tab(label="🚢 Navires AIS", tab_id="tab-ais", children=[
        # KPIs AIS
        dbc.Row([
            dbc.Col(html.Div([
                html.P("Messages décodés", style={"color":"#8b949e","margin":"0","fontSize":"0.8rem"}),
                html.H4(f"{len(ais_positions):,} positions", style={"color":"#a78bfa","margin":"0","fontWeight":"700"}),
            ], style={"backgroundColor":"#161b22","border":"1px solid #2d3748","borderRadius":"8px","padding":"12px"}), width=3),
            dbc.Col(html.Div([
                html.P("Navires uniques", style={"color":"#8b949e","margin":"0","fontSize":"0.8rem"}),
                html.H4(f"{len(ais_vessels):,} MMSI", style={"color":"#a78bfa","margin":"0","fontWeight":"700"}),
            ], style={"backgroundColor":"#161b22","border":"1px solid #2d3748","borderRadius":"8px","padding":"12px"}), width=3),
            dbc.Col(html.Div([
                html.P("Navires nommés (Type 5)", style={"color":"#8b949e","margin":"0","fontSize":"0.8rem"}),
                html.H4(f"{sum(1 for v in ais_vessels.values() if v.get('name'))} navires", style={"color":"#00ff88","margin":"0","fontWeight":"700"}),
            ], style={"backgroundColor":"#161b22","border":"1px solid #2d3748","borderRadius":"8px","padding":"12px"}), width=3),
            dbc.Col(html.Div([
                html.P("Couverture", style={"color":"#8b949e","margin":"0","fontSize":"0.8rem"}),
                html.H4("Mondiale", style={"color":"#f0a500","margin":"0","fontWeight":"700"}),
            ], style={"backgroundColor":"#161b22","border":"1px solid #2d3748","borderRadius":"8px","padding":"12px"}), width=3),
        ], className="mb-3"),
        # Carte mondiale
        dbc.Row([
            dbc.Col(dcc.Graph(figure=FIG_AIS_MAP), width=12),
        ]),
        # Densité + vitesse + types
        dbc.Row([
            dbc.Col(dcc.Graph(figure=FIG_AIS_SPEED),   width=4),
            dbc.Col(dcc.Graph(figure=FIG_AIS_TYPES),   width=4),
            dbc.Col([
                html.H6("Top navires par activité", style={"color":"#8b949e","marginBottom":"8px"}),
                html.Div(id="ais-vessel-table", children=_build_vessel_table()),
            ], width=4),
        ]),
    ]),

], id="main-tabs", active_tab="tab-overview")

app.layout = dbc.Container([
    HEADER,
    html.Div(style={"height": "16px"}),
    KPIS,
    TABS,
    html.Hr(style={"borderColor": "#2d3748"}),
    html.P(
        "Hackathon RF Fingerprinting Maritime — Albert School / Mines Paris PSL",
        style={"color": "#484f58", "textAlign": "center", "fontSize": "0.75rem"},
    ),
], fluid=True, style={"backgroundColor": "#0d1117", "minHeight": "100vh",
                       "paddingTop": "8px"})


# ══════════════════════════════════════════════════════════════════════════════
# CALLBACKS
# ══════════════════════════════════════════════════════════════════════════════

@app.callback(
    Output("graph-constellation", "figure"),
    Output("graph-waveform",      "figure"),
    Output("graph-spectrogram",   "figure"),
    Input("dd-mod", "value"),
    Input("sl-snr",  "value"),
)
def update_signal_tab(mod, snr):
    return (
        fig_constellation(mod, snr),
        fig_waveform(mod, snr),
        fig_spectrogram(mod, snr),
    )


@app.callback(
    Output("graph-acc-snr", "figure"),
    Input("chk-mods", "value"),
)
def update_acc_snr(selected_mods):
    if not selected_mods:
        return go.Figure()
    return fig_accuracy_vs_snr(selected_mods)


@app.callback(
    Output("graph-pca", "figure"),
    Input("radio-reducer", "value"),
)
def update_pca(method):
    return fig_pca_devices(method)


# ══════════════════════════════════════════════════════════════════════════════
# LANCEMENT
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    print("=" * 55)
    print("  Dashboard RF Fingerprinting")
    print("  http://127.0.0.1:8050")
    print("=" * 55)
    app.run(debug=False, host="127.0.0.1", port=8050)
