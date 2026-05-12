# Rapport datasets RF — 2026-05-11 18:46

---
> **PRIORITÉ ABSOLUE** — Dataset recommandé pour le hackathon : **RadioML 2018.01** (score 75/100)
> Référence absolue pour RF fingerprinting. 2.5M échantillons IQ étiquetés, 24 modulations à différents SNR. Transposable directement pour VHF/AIS.
---

## Résumé exécutif
- **207** datasets analysés au total
- **28** datasets retenus (score ≥ 40/100)
- **0** datasets téléchargés automatiquement
- **28** datasets à télécharger manuellement (voir `datasets_a_telecharger_manuellement.txt`)

## Top datasets recommandés

| # | Nom | Source | Score | Taille | Format | Domaine | Statut |
|---|-----|--------|-------|--------|--------|---------|--------|
| 1 | RadioML 2018.01 | DeepSig | **75/100** | 4200 Mo | hdf5 | RF générique | Manuel requis |
| 2 | ADS-B RF Fingerprinting Dataset | IEEE DataPort | **70/100** | ? | mat/csv | ADS-B (transposable AIS) | Manuel requis |
| 3 | LoRa RF Fingerprinting Dataset (IEEE) | IEEE DataPort | **70/100** | ? | csv/mat | RF générique | Manuel requis |
| 4 | LoRa Device Fingerprinting Dataset (Danev et  | Semantic Schola | **70/100** | ? | csv | RF générique | Manuel requis |
| 5 | ORACLE WiFi RF Fingerprinting (Oxford) | Semantic Schola | **68/100** | ? | hdf5 | RF générique | Manuel requis |
| 6 | RadioML 2016.10A | DeepSig | **55/100** | 60 Mo | pickle | RF générique | Manuel requis |
| 7 | RUFF --  Rotating UWB For Fingerprint | Zenodo | **55/100** | 3657.4 Mo | zip | Hors domaine | Manuel requis |
| 8 | Dataset for "SatIQ: Extensible and Stable Sat | Harvard Dataver | **55/100** | ? | inconnu | RF générique | Manuel requis |
| 9 | OpenSky ADS-B Historical Data (Impala) | OpenSky Network | **55/100** | 999999 Mo | parquet/csv | ADS-B (transposable AIS) | Manuel requis |
| 10 | INRIA I/Q Signal Dataset for RF Fingerprintin | Zenodo | **50/100** | 677.8 Mo | zip | RF générique | Manuel requis |
| 11 | AIS data | Zenodo | **50/100** | 247.3 Mo | zip | Maritime direct | Manuel requis |
| 12 | HawaiiCoast_GT: Curated AIS for Hawaii's coas | Zenodo | **50/100** | 2824.8 Mo | zip | Maritime direct | Manuel requis |
| 13 | AIS nmea sample dataset | Zenodo | **50/100** | 4.0 Mo | txt | Maritime direct | Manuel requis |
| 14 | Ship-S2-AIS dataset | Zenodo | **50/100** | ? | inconnu | Maritime direct | Manuel requis |
| 15 | MARTTS: Maritime Radio Text-To-Speech Synthet | Zenodo | **50/100** | 967.9 Mo | md, csv, zip | Hors domaine | Manuel requis |

## Datasets maritimes directs

### AIS data — 50/100
- **Source** : Zenodo
- **URL** : https://zenodo.org/record/8064564
- **Format** : zip | **Taille** : 247.3 Mo
- **Justification** : Terrestrial vessel automatic identification system (AIS) data was collected around &Aring;lesund, Norway in 2020, from multiple receiving stations with unsynchronized clocks. Features are ' mmsi ', ' 
- **GitHub** : https://github.com/WenjieDu/TSDB

### HawaiiCoast_GT: Curated AIS for Hawaii's coast correlated with ground truth incidents — 50/100
- **Source** : Zenodo
- **URL** : https://zenodo.org/record/8253611
- **Format** : zip | **Taille** : 2824.8 Mo
- **Justification** : Because of the high-risk nature of emergencies and illegal activities at sea, it is critical that algorithms designed to detect anomalies from maritime traffic data be robust. However, there exist no 

### AIS nmea sample dataset — 50/100
- **Source** : Zenodo
- **URL** : https://zenodo.org/record/7611498
- **Format** : txt | **Taille** : 4.0 Mo
- **Justification** : AIS nmea sample dataset used for testing AIS decoding library. This dataset was originally published in https://github.com/aduvenhage/ais-decoder as a sample test dataset. The original dataset can be 
- **GitHub** : https://github.com/aduvenhage/ais-decoder, https://github.com/aduvenhage/ais-decoder, https://github.com/aduvenhage/ais-decoder, https://github.com/aduvenhage/ais-decoder

### Ship-S2-AIS dataset — 50/100
- **Source** : Zenodo
- **URL** : https://zenodo.org/record/7229756
- **Format** : inconnu | **Taille** : 0.0 Mo
- **Justification** : The DB is providing an ARD classification dataset, automatically labelled using AIS data and manually checked. It is composed of 13k tiles extracted from 29 free Sentinel-2 products. 2k images showing

### Anonymised AIS dataset — 48/100
- **Source** : Zenodo
- **URL** : https://zenodo.org/record/3342090
- **Format** : inconnu | **Taille** : 0.0 Mo
- **Justification** : This dataset contains anonymised ships' information, of a number of vessels traveling towards the Port of Rotterdam collected though the Automatic Identification System by MarineTraffic.

### Final dataset of Trajectory Synopses over AIS kinematic messages in Brest area (ver. 0.8) — 45/100
- **Source** : Zenodo
- **URL** : https://zenodo.org/record/2563256
- **Format** : zip | **Taille** : 1901.3 Mo
- **Justification** : Data provided by NARI (Institut de Recherche de l'�cole Navale) contains AIS kinematic messages from vessels sailing in the Atlantic Ocean around the port of Brest, Brittany, France and span a period 

## Datasets RF génériques transposables

La technique de RF fingerprinting s'applique indépendamment du protocole radio.
Un modèle entraîné sur des IQ WiFi ou LoRa se transpose directement à AIS/VHF avec fine-tuning.

### RadioML 2018.01 — 75/100
- **Source** : DeepSig
- **URL** : https://www.deepsig.ai/datasets
- **Format** : hdf5 | **Taille** : 4200 Mo
- **Transposabilité** : Référence absolue pour RF fingerprinting. 2.5M échantillons IQ étiquetés, 24 modulations à différents SNR. Transposable directement pour VHF/AIS.

### ADS-B RF Fingerprinting Dataset — 70/100
- **Source** : IEEE DataPort
- **URL** : https://ieee-dataport.org/open-access/ads-b-rf-fingerprinting-dataset
- **Format** : mat/csv | **Taille** : 0 Mo
- **Transposabilité** : ADS-B et AIS partagent la même logique de modulation radio. Dataset étiquetté par émetteur, directement transposable pour AIS maritime.

### LoRa RF Fingerprinting Dataset (IEEE) — 70/100
- **Source** : IEEE DataPort
- **URL** : https://ieee-dataport.org/open-access/lorarffp
- **Format** : csv/mat | **Taille** : 0 Mo
- **Transposabilité** : Fingerprinting de devices LoRa par analyse IQ. Même technique applicable aux émetteurs VHF/AIS.

### LoRa Device Fingerprinting Dataset (Danev et al.) — 70/100
- **Source** : Semantic Scholar / Zenodo
- **URL** : https://zenodo.org/record/4106373
- **Format** : csv | **Taille** : 0 Mo
- **Transposabilité** : 30 devices LoRa fingerprinted. Technique directement transposable pour VDES/AIS. Open access Zenodo.

### ORACLE WiFi RF Fingerprinting (Oxford) — 68/100
- **Source** : Semantic Scholar / GitHub
- **URL** : https://ora.ox.ac.uk/objects/uuid:5e5df20c-c498-4fc8-b947-45ae3acff60b
- **Format** : hdf5 | **Taille** : 0 Mo
- **Transposabilité** : RF fingerprinting de 16 devices WiFi par IQ. Méthodologie identique pour VHF/AIS. Référence académique.
- **GitHub** : https://github.com/Stanford-Mobisocial-IoT-Lab/ARES

### RadioML 2016.10A — 55/100
- **Source** : DeepSig
- **URL** : https://www.deepsig.ai/datasets
- **Format** : pickle | **Taille** : 60 Mo
- **Transposabilité** : Dataset IQ classique, 11 modulations, différents SNR. Idéal pour prototypage rapide (60 Mo).
- **GitHub** : https://github.com/radioML/dataset

### RUFF --  Rotating UWB For Fingerprint — 55/100
- **Source** : Zenodo
- **URL** : https://zenodo.org/record/11083153
- **Format** : zip | **Taille** : 3657.4 Mo
- **Transposabilité** : RUFF (Rotating UWB For Fingerprint) is a dataset for exploring the UWB device authentication through radio frequency fingerprinting. This dataset is composed of more then 1.5 million measurments of Ch

### Dataset for "SatIQ: Extensible and Stable Satellite Authentication using Hardware Fingerprinting" — 55/100
- **Source** : Harvard Dataverse
- **URL** : https://doi.org/10.7910/DVN/P5FUAW
- **Format** : inconnu | **Taille** : 0 Mo
- **Transposabilité** : This dataset contains the data used in the paper “SatIQ: Extensible and Stable Satellite Authentication using Hardware Fingerprinting”. This work demonstrates the authentication of Iridium satellites 
- **GitHub** : https://github.com/ssloxford/SatIQ

## Datasets rejetés (score < 40)

*179 datasets écartés*

| Nom | Source | Score | Raison |
|-----|--------|-------|--------|
| A unified template for sediment source finger | Zenodo | 35/100 | Potentiellement utile mais données RF/IQ insuffisamment documentées |
| Recording of Hera X-band telemetry with the A | Zenodo | 35/100 | Potentiellement utile mais données RF/IQ insuffisamment documentées |
| Recording of Psyche with the Allen Telescope  | Zenodo | 35/100 | Potentiellement utile mais données RF/IQ insuffisamment documentées |
| Recording of Europa Clipper X-band telemetry  | Zenodo | 35/100 | Potentiellement utile mais données RF/IQ insuffisamment documentées |
| Recordings of Artemis I LunaH-Map with the Al | Zenodo | 35/100 | Potentiellement utile mais données RF/IQ insuffisamment documentées |
| AN OPEN-SOURCED TIME-FREQUENCY DOMAIN RF CLAS | Zenodo | 35/100 | Potentiellement utile mais données RF/IQ insuffisamment documentées |
| LoRadar: A Raw IQ Dataset of Satellite-Ground | Zenodo | 35/100 | Potentiellement utile mais données RF/IQ insuffisamment documentées |
| Bluetooth Channel Sounding IQ Dataset Across  | Zenodo | 35/100 | Potentiellement utile mais données RF/IQ insuffisamment documentées |
| LpC | Zenodo | 35/100 | Potentiellement utile mais données RF/IQ insuffisamment documentées |
| Limitless per Customer: Understanding and Bre | Zenodo | 35/100 | Potentiellement utile mais données RF/IQ insuffisamment documentées |
| Limitless per Customer: Understanding and Bre | Zenodo | 35/100 | Potentiellement utile mais données RF/IQ insuffisamment documentées |
| MoniCrowd: A Real-World WiFi Probe Labelled D | Zenodo | 35/100 | Potentiellement utile mais données RF/IQ insuffisamment documentées |
| RF UAV | Zenodo | 35/100 | Potentiellement utile mais données RF/IQ insuffisamment documentées |
| Large aircraft landing dataset at 20 large eu | Zenodo | 35/100 | Potentiellement utile mais données RF/IQ insuffisamment documentées |
| ADS-B flight paths of landings and takeoffs a | Zenodo | 35/100 | Potentiellement utile mais données RF/IQ insuffisamment documentées |
| How Unique is Whose Web Browser? Browser attr | Harvard Dataver | 35/100 | Potentiellement utile mais données RF/IQ insuffisamment documentées |
| Model Weights for "SatIQ: Extensible and Stab | Harvard Dataver | 35/100 | Potentiellement utile mais données RF/IQ insuffisamment documentées |
| Dataset (Switzerland) for "SatIQ: Extensible  | Harvard Dataver | 35/100 | Potentiellement utile mais données RF/IQ insuffisamment documentées |
| Dataset (Germany) for "SatIQ: Extensible and  | Harvard Dataver | 35/100 | Potentiellement utile mais données RF/IQ insuffisamment documentées |
| RF Fingerprinting WLAN Dataset | Zenodo | 30/100 | Potentiellement utile mais données RF/IQ insuffisamment documentées |

## Recommandation finale

### 1er choix : **RadioML 2018.01** (75/100)
Référence absolue pour RF fingerprinting. 2.5M échantillons IQ étiquetés, 24 modulations à différents SNR. Transposable directement pour VHF/AIS.
- URL : https://www.deepsig.ai/datasets
- Format : hdf5 | Taille : 4200 Mo

### 2e choix (backup) : **ADS-B RF Fingerprinting Dataset** (70/100)
ADS-B et AIS partagent la même logique de modulation radio. Dataset étiquetté par émetteur, directement transposable pour AIS maritime.
- URL : https://ieee-dataport.org/open-access/ads-b-rf-fingerprinting-dataset

### Stratégie recommandée pour le hackathon
1. Télécharger le 1er choix et vérifier le format IQ
2. Entraîner un modèle CNN/LSTM sur les paires (IQ, device_id)
3. Évaluer l'accuracy de classification par émetteur
4. Si dataset maritime disponible : fine-tuner le modèle dessus

---
*Rapport généré automatiquement le 2026-05-11 18:46 — Pipeline RF Fingerprinting Maritime*