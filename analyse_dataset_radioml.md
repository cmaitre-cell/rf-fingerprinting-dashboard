# Analyse — dataset-master.zip (radioML/dataset)

## Identité du dépôt

**Ce ZIP est le générateur officiel de RadioML**, le dataset de référence mondial pour RF fingerprinting.
- Repo GitHub : `https://github.com/radioML/dataset`
- Auteurs : T.J. O'Shea, J. Corgan (DeepSig / Virginia Tech)
- Papier de référence : *"Radio Machine Learning Dataset Generation with GNU Radio"* (2016)

> **Il ne contient pas les données** — il contient le code Python 2 + GNU Radio pour les générer.

---

## Ce que fait chaque fichier

| Fichier | Rôle |
|---------|------|
| `generate_RML2016.10a.py` | Générateur principal — produit `RML2016.10a_dict.dat` |
| `generate_RML2016.04c.py` | Variante earlier — produit `RML2016.04c.dat` |
| `transmitters.py` | 11 modulateurs GNU Radio (BPSK, QPSK, 8PSK, PAM4, QAM16, QAM64, GFSK, CPFSK, WBFM, AM-DSB, AM-SSB) |
| `source_alphabet.py` | Sources de données : texte Shakespeare (discret) + MP3 audio (continu) |
| `timeseries_slicer.py` | Découpe des timeseries IQ en vecteurs normalisés |
| `analyze_stats.py` | Calcul énergie, bias, stddev par modulation/SNR |
| `build_dataset` | Commande Docker one-liner pour tout lancer |
| `.gitmodules` | Le dossier `source_material/` est un submodule (Shakespeare + MP3) |

---

## Format de données produit

```python
# Fichier : RML2016.10a_dict.dat  (cPickle Python 2, ~215 Mo)
dataset = {
    ('BPSK',  -20): np.array(shape=(1000, 2, 128), dtype=float32),
    ('BPSK',  -18): np.array(...),
    ...
    ('AM-SSB', 18): np.array(shape=(1000, 2, 128), dtype=float32),
}
# Dimension 0 : 1000 vecteurs IQ par (modulation, SNR)
# Dimension 1 : 2 canaux — index 0 = I (In-phase), index 1 = Q (Quadrature)
# Dimension 2 : 128 samples consécutifs (fenêtre temporelle)
```

### Statistiques

| Paramètre | Valeur |
|-----------|--------|
| Modulations | 11 classes |
| SNR | -20 dB à +18 dB, pas 2 dB → 20 valeurs |
| Vecteurs par (mod, SNR) | 1 000 |
| **Total vecteurs** | **220 000** |
| Longueur vecteur | 128 samples IQ |
| Format fichier | cPickle Python 2 |
| Taille disque | ~215 Mo |

---

## Pipeline de génération (interne)

```
Source alphabet
  ├─ Discret : Shakespeare text → bits aléatoires
  └─ Continu : MP3 audio → float

       ↓
Modulateurs GNU Radio
  BPSK/QPSK/8PSK/PAM4 : transmitter_mapper (Root Raised Cosine, 8 sps)
  QAM16/QAM64          : transmitter_mapper (avec constellation Gray)
  GFSK                 : digital.gfsk_mod (BT=0.35)
  CPFSK                : analog.cpfsk_bc (h=0.5)
  WBFM                 : analog.wfm_tx (44.1 kHz → 200 kHz)
  AM-DSB               : multiply_cc + carrier
  AM-SSB               : hilbert_fc (filtre Hilbert 401 taps)

       ↓
Canal dynamique GNU Radio
  channels.dynamic_channel_model(
      samp_rate=200 kHz,
      pfo=0.01, pfo_std=50,    # Phase/freq offset
      cfo=0.01, cfo_std=0.5e3, # Carrier freq offset
      N_sinusoids=8,            # Doppler multipath
      fD=1,                     # Doppler spread
      delays=[0.0, 0.9, 1.7],  # Multipath delays
      mags=[1, 0.8, 0.3],      # Multipath gains
      ntaps=8,
      noise_amp=10^(-SNR/10)   # AWGN
  )

       ↓
Normalisation énergie : vecteur / sum(|I+jQ|)

       ↓
Sauvegrade cPickle : RML2016.10a_dict.dat
```

---

## Comment générer le dataset

### Option 1 — Docker (recommandé, si Docker Desktop démarré)

```bash
# Extraire le ZIP dans un dossier
unzip dataset-master.zip
cd dataset-master

# Lancer la génération (prend ~30 min)
docker run --rm -v %CD%:/code -w /code radioml/minsdr \
    /bin/bash -c "source /gr/setup_env.sh && python generate_RML2016.10a.py"

# Output : RML2016.10a_dict.dat (~215 Mo)
```

> Note : l'image `radioml/minsdr` est ancienne, elle peut ne plus être sur Docker Hub.
> Alternative : `docker pull gnuradio/gnuradio:latest` puis adapter le script.

### Option 2 — Téléchargement direct (quand DeepSig revient)

```bash
wget https://opendata.deepsig.io/datasets/2016.10/RML2016.10a.tar.bz2
# Taille : ~60 Mo compressé / ~215 Mo décompressé
```

### Option 3 — Synthèse Python 3 sans GNU Radio

Voir le fichier `generate_radioml_synthetic.py` dans ce dossier.

---

## Chargement du dataset (Python 3)

```python
import pickle
import numpy as np

# Charger le fichier pkl (généré ou téléchargé)
with open("RML2016.10a_dict.dat", "rb") as f:
    dataset = pickle.load(f, encoding="latin1")  # encoding pour compat Python 2

# Lister les clés
mods = sorted(set(mod for mod, snr in dataset.keys()))
snrs = sorted(set(snr  for mod, snr in dataset.keys()))
print(f"Modulations : {mods}")
print(f"SNR range   : {snrs}")

# Accéder aux données
X_bpsk_0db = dataset[('BPSK', 0)]  # shape (1000, 2, 128)
I_channel = X_bpsk_0db[:, 0, :]    # (1000, 128) — partie réelle
Q_channel = X_bpsk_0db[:, 1, :]    # (1000, 128) — partie imaginaire

# Construire X et y pour le hackathon
X_list, y_list = [], []
for (mod, snr), samples in dataset.items():
    if snr >= 0:  # garder SNR >= 0 dB pour signal de bonne qualité
        X_list.append(samples)
        y_list.extend([mod] * len(samples))

X = np.vstack(X_list)   # (N, 2, 128)
y = np.array(y_list)    # (N,)
print(f"Shape X: {X.shape}, Classes: {np.unique(y)}")
```

---

## Pertinence pour le hackathon RF fingerprinting maritime

### Transposabilité RadioML → AIS/VHF

| Aspect | RadioML 2016.10a | AIS/VHF maritime |
|--------|-----------------|-----------------|
| Type de signal | IQ échantillons complexes | IQ échantillons complexes |
| Canal | AWGN + multipath Doppler | Propagation maritime + Doppler |
| Modulation principale | GMSK ≈ GFSK (présent) | FM-MSK (≈ GFSK) |
| Identification | par type de modulation | par émetteur (navire) |
| Pipeline ML | identique | identique |

**Stratégie hackathon** : Entraîner sur RadioML (classification par modulation comme proxy), puis fine-tuner sur données AIS réelles si disponibles.

---

## Recommandation finale

Pour le hackathon, utiliser dans cet ordre :

1. **`RF_fingerprinting_IoT/RadioSpin_RF_fingerprinting.h5`** — déjà téléchargé, 10 devices, 99% accuracy
2. **Synthetic RadioML** — `generate_radioml_synthetic.py` — données IQ réalistes en 30 secondes
3. **RadioML 2016.10a réel** — dès que DeepSig est de retour ou Docker disponible
