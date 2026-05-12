#!/usr/bin/env python3
"""
generate_radioml_synthetic.py
==============================
Génère un dataset synthétique au format RadioML 2016.10a EXACT
sans avoir besoin de GNU Radio ni Docker.

Sortie : RML2016.10a_synthetic.pkl  (compatible avec le format original)

Usage : python generate_radioml_synthetic.py
"""

import sys
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import numpy as np
import pickle
from pathlib import Path

# ── Configuration ─────────────────────────────────────────────────────────────
N_VECS      = 1000    # vecteurs par (modulation, SNR) — comme l'original
VEC_LEN     = 128     # samples IQ par vecteur — comme l'original
SPS         = 8       # samples per symbol
SNR_RANGE   = range(-20, 20, 2)   # -20 dB à +18 dB, pas 2
OUTPUT_FILE = Path("./RML2016.10a_synthetic.pkl")
SEED        = 42

rng = np.random.default_rng(SEED)


# ══════════════════════════════════════════════════════════════════════════════
# MODULATEURS (approximations mathématiques pures, pas GNU Radio)
# ══════════════════════════════════════════════════════════════════════════════

def add_channel(signal, snr_db):
    """Canal simplifié : AWGN + CFO + léger multipath."""
    # Normaliser
    signal = signal / (np.sqrt(np.mean(np.abs(signal)**2)) + 1e-10)

    # Bruit AWGN
    noise_amp = 10 ** (-snr_db / 20.0)
    noise = noise_amp * (rng.standard_normal(len(signal)) +
                         1j * rng.standard_normal(len(signal))) / np.sqrt(2)

    # Carrier Frequency Offset (CFO) aléatoire
    cfo = rng.uniform(-0.01, 0.01)
    t = np.arange(len(signal))
    signal = signal * np.exp(2j * np.pi * cfo * t)

    # Multipath simple (2 rayons)
    delay = 2
    alpha = rng.uniform(0.1, 0.4)
    if delay < len(signal):
        signal[delay:] += alpha * signal[:-delay]

    return signal + noise


def normalize_and_slice(iq_complex, n_vecs, vec_len):
    """Découpe en vecteurs normalisés (2, vec_len)."""
    vecs = np.zeros((n_vecs, 2, vec_len), dtype=np.float32)
    step = max(1, (len(iq_complex) - vec_len) // n_vecs)
    for i in range(n_vecs):
        start = i * step
        seg = iq_complex[start:start + vec_len]
        if len(seg) < vec_len:
            seg = np.pad(seg, (0, vec_len - len(seg)))
        # Normalisation énergie (comme l'original)
        energy = np.sum(np.abs(seg)) + 1e-10
        vecs[i, 0, :] = np.real(seg) / energy
        vecs[i, 1, :] = np.imag(seg) / energy
    return vecs


def gen_bits(n):
    return rng.integers(0, 2, n)


# ── Modulations numériques ────────────────────────────────────────────────────

def mod_bpsk(n_sym):
    bits = gen_bits(n_sym)
    syms = 1.0 - 2.0 * bits  # {-1, +1}
    return syms.astype(complex)

def mod_qpsk(n_sym):
    bits = gen_bits(2 * n_sym).reshape(n_sym, 2)
    I = 1.0 - 2.0 * bits[:, 0]
    Q = 1.0 - 2.0 * bits[:, 1]
    return (I + 1j * Q) / np.sqrt(2)

def mod_8psk(n_sym):
    idx = rng.integers(0, 8, n_sym)
    angles = idx * 2 * np.pi / 8
    return np.exp(1j * angles)

def mod_pam4(n_sym):
    idx = rng.integers(0, 4, n_sym)
    levels = np.array([-3, -1, 1, 3]) / 3.0
    return levels[idx].astype(complex)

def mod_qam16(n_sym):
    levels = np.array([-3, -1, 1, 3]) / 3.0
    I = rng.choice(levels, n_sym)
    Q = rng.choice(levels, n_sym)
    return (I + 1j * Q) / np.sqrt(10)

def mod_qam64(n_sym):
    levels = np.array([-7,-5,-3,-1,1,3,5,7]) / 7.0
    I = rng.choice(levels, n_sym)
    Q = rng.choice(levels, n_sym)
    return (I + 1j * Q) / np.sqrt(42)

def mod_gfsk(n_sym):
    """GFSK : FM avec filtre gaussien (≈ AIS/VHF)."""
    bits = gen_bits(n_sym)
    phase = np.cumsum(np.pi * 0.5 * (2 * bits - 1))
    samples = np.exp(1j * phase)
    # Interpolation SPS
    samples_up = np.repeat(samples, SPS)
    # Filtre gaussien
    from scipy.ndimage import gaussian_filter1d
    I = gaussian_filter1d(np.real(samples_up), sigma=1.5)
    Q = gaussian_filter1d(np.imag(samples_up), sigma=1.5)
    return I + 1j * Q

def mod_cpfsk(n_sym):
    """CPFSK : phase continue."""
    bits = gen_bits(n_sym)
    freq = 0.5 * (2 * bits - 1)
    phase = np.cumsum(2 * np.pi * freq / SPS)
    samples = np.exp(1j * np.repeat(phase, SPS))
    return samples

# ── Modulations analogiques ───────────────────────────────────────────────────

def mod_wbfm(n_samp):
    """Wide-band FM : signal audio → FM."""
    audio = rng.standard_normal(n_samp // SPS)
    audio = np.repeat(audio, SPS)[:n_samp]
    phase = np.cumsum(2 * np.pi * 0.005 * audio)
    return np.exp(1j * phase)

def mod_am_dsb(n_samp):
    """AM Double Side Band."""
    audio = rng.standard_normal(n_samp // SPS)
    audio = np.repeat(audio, SPS)[:n_samp]
    carrier = np.exp(1j * 2 * np.pi * 0.0 * np.arange(n_samp))
    return (1.0 + 0.5 * audio) * carrier

def mod_am_ssb(n_samp):
    """AM Single Side Band (filtre Hilbert)."""
    from scipy.signal import hilbert
    audio = rng.standard_normal(n_samp // SPS)
    audio = np.repeat(audio, Sms := SPS)[:n_samp]
    analytic = hilbert(audio)
    return analytic.astype(complex)


# ── Table des modulateurs ─────────────────────────────────────────────────────

MODULATORS = {
    "BPSK":   lambda: mod_bpsk(N_VECS * VEC_LEN),
    "QPSK":   lambda: mod_qpsk(N_VECS * VEC_LEN),
    "8PSK":   lambda: mod_8psk(N_VECS * VEC_LEN),
    "PAM4":   lambda: mod_pam4(N_VECS * VEC_LEN),
    "QAM16":  lambda: mod_qam16(N_VECS * VEC_LEN * 2),  # QAM need more symbols
    "QAM64":  lambda: mod_qam64(N_VECS * VEC_LEN * 3),
    "GFSK":   lambda: mod_gfsk(N_VECS * VEC_LEN // SPS),
    "CPFSK":  lambda: mod_cpfsk(N_VECS * VEC_LEN // SPS),
    "WBFM":   lambda: mod_wbfm(N_VECS * VEC_LEN * SPS),
    "AM-DSB": lambda: mod_am_dsb(N_VECS * VEC_LEN * SPS),
    "AM-SSB": lambda: mod_am_ssb(N_VECS * VEC_LEN * SPS),
}


# ══════════════════════════════════════════════════════════════════════════════
# GÉNÉRATION
# ══════════════════════════════════════════════════════════════════════════════

def generate():
    print("=" * 60)
    print("  Génération RadioML 2016.10a synthétique (format exact)")
    print("=" * 60)

    dataset = {}
    total = len(MODULATORS) * len(list(SNR_RANGE))
    done  = 0

    for mod_name, mod_fn in MODULATORS.items():
        for snr in SNR_RANGE:
            done += 1
            print(f"  [{done:3d}/{total}] {mod_name:8s} SNR={snr:+3d} dB ...", end=" ", flush=True)

            # Générer signal modulé
            raw = mod_fn()

            # Appliquer canal
            noisy = add_channel(raw, snr)

            # Découper en vecteurs normalisés
            vecs = normalize_and_slice(noisy, N_VECS, VEC_LEN)

            dataset[(mod_name, snr)] = vecs
            print(f"shape={vecs.shape}")

    print()
    print(f"Dataset généré : {len(dataset)} clés, {total * N_VECS} vecteurs")

    # Sauvegarder
    with open(OUTPUT_FILE, "wb") as f:
        pickle.dump(dataset, f)

    size_mb = OUTPUT_FILE.stat().st_size / 1024 / 1024
    print(f"Sauvegardé : {OUTPUT_FILE}  ({size_mb:.1f} Mo)")
    return dataset


# ══════════════════════════════════════════════════════════════════════════════
# CHARGEMENT + VÉRIFICATION
# ══════════════════════════════════════════════════════════════════════════════

def load_and_verify(path=OUTPUT_FILE):
    """Charge le dataset et affiche les statistiques."""
    with open(path, "rb") as f:
        ds = pickle.load(f)

    mods = sorted(set(m for m, _ in ds.keys()))
    snrs = sorted(set(s for _, s in ds.keys()))

    print(f"\n=== Vérification du dataset ===")
    print(f"  Clés     : {len(ds)}")
    print(f"  Modulations ({len(mods)}) : {mods}")
    print(f"  SNR range : {min(snrs)} dB à {max(snrs)} dB")
    print(f"  Shape ex. : {ds[(mods[0], snrs[0])].shape}")

    # Vérifier que I et Q sont présents
    sample = ds[(mods[0], 0)]
    print(f"  Canal I   : mean={sample[:,0,:].mean():.4f}, std={sample[:,0,:].std():.4f}")
    print(f"  Canal Q   : mean={sample[:,1,:].mean():.4f}, std={sample[:,1,:].std():.4f}")

    return ds


def build_ml_arrays(ds, snr_min=0):
    """
    Construit X et y pour scikit-learn / PyTorch.

    X shape : (N, 2, 128)  → reshape en (N, 256) pour sklearn
    y shape : (N,)          → entiers 0..10
    """
    X_list, y_list = [], []
    mod_to_idx = {m: i for i, m in enumerate(sorted(set(m for m, _ in ds.keys())))}

    for (mod, snr), samples in ds.items():
        if snr >= snr_min:
            X_list.append(samples)
            y_list.extend([mod_to_idx[mod]] * len(samples))

    X = np.vstack(X_list)               # (N, 2, 128)
    y = np.array(y_list, dtype=np.int64)

    print(f"\n=== Arrays ML ===")
    print(f"  X shape : {X.shape}")
    print(f"  y shape : {y.shape}")
    print(f"  Classes : {mod_to_idx}")
    return X, y, mod_to_idx


if __name__ == "__main__":
    import time
    t0 = time.time()

    # Générer
    ds = generate()

    # Vérifier
    ds = load_and_verify()

    # Builder pour ML
    X, y, class_map = build_ml_arrays(ds, snr_min=0)

    # Benchmark rapide
    print("\n=== Benchmark RandomForest (SNR >= 0 dB) ===")
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import accuracy_score

    X_flat = X.reshape(len(X), -1)  # (N, 256)
    X_tr, X_te, y_tr, y_te = train_test_split(X_flat, y, test_size=0.2, random_state=42)
    clf = RandomForestClassifier(n_estimators=50, n_jobs=-1, random_state=42)
    clf.fit(X_tr, y_tr)
    acc = accuracy_score(y_te, clf.predict(X_te))
    idx_to_mod = {v: k for k, v in class_map.items()}
    print(f"  Accuracy : {acc*100:.1f}%  (baseline aléatoire : {100/len(class_map):.0f}%)")

    elapsed = time.time() - t0
    print(f"\nTotal : {elapsed:.1f}s — Dataset prêt pour le hackathon!")
    print(f"Fichier : {OUTPUT_FILE.resolve()}")
