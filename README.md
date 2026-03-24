# SoH Predictor - CNN-BiLSTM (Battery State of Health)

Application web et pipeline data/ML pour predire le **SoH (State of Health)** de batteries Li-ion a partir de signaux electriques.

Ce projet couvre:

- la preparation des donnees,
- l'entrainement du modele,
- l'inference via API Flask,
- une interface web complete (upload CSV, tableaux, courbes, export rapport).

---

## 1) Objectif du projet

Predire le **SoH (%)** d'une batterie a partir de:

- `Voltage_measured`
- `Current_measured`
- `Temperature_measured`
- `SoC`
- `cycle_number`
- `battery_id`

Puis fournir une restitution metier claire:

- SoH moyen,
- etat global (`bon` / `moyen` / `mauvais`),
- detail par cycle,
- etat actuel par batterie,
- courbe SoH par batterie,
- export d'un rapport professionnel.

---

## 2) Datasets: original vs etendu

### `data/battery_health_dataset.csv` (jeu de base)

- Lignes: **29180**
- Colonnes: 7  
  (`Voltage_measured`, `Current_measured`, `Temperature_measured`, `SoC`, `cycle_number`, `battery_id`, `SoH`)
- Batteries: **24**
- Plage SoH observee: **[70.02, 122.01]**

Ce dataset couvre surtout des batteries saines/moderement degradees.

### `data/battery_health_dataset_extended.csv` (jeu etendu)

- Lignes: **48380**
- Colonnes: 7 (meme schema)
- Batteries: **32**
- Plage SoH observee: **[33.62, 100.00]**
- Batteries degradees ajoutees: **`BAD_00` a `BAD_07`**
  - 8 batteries artificielles
  - 120 cycles chacune
  - 19200 lignes au total

### Pourquoi avoir cree le dataset etendu ?

L'objectif est de mieux couvrir les zones **SoH faibles** (batteries degradees), pour:

- eviter un biais "trop optimiste" du modele,
- ameliorer la robustesse sur cas critiques,
- mieux separer les classes metier (`bon` / `moyen` / `mauvais`).

Le script `add_degraded_batteries.py` genere ces batteries degradees artificielles de facon physiquement plausible (degradation progressive SoH, tension/courant/temperature/SoC coherents avec l'usure).

---

## 3) Modele et artefacts

Le modele principal est un **CNN-BiLSTM** (regression SoH).

Artefacts sauvegardes dans `output_model/`:

- `soh_model.h5` / `soh_model.keras`
- `scaler_X.joblib`
- `scaler_y.joblib`
- `config.json`
- `training_history.json`

Configuration active (`output_model/config.json`):

- `USE_INTRA_CYCLE_WINDOWS = true`
- `BIN_WINDOW = 3`
- `WINDOW_SIZE = 3`
- `feature_cols = [Voltage_measured, Current_measured, Temperature_measured, SoC, cycle_number]`

Performances de reference (documentation du modele):

- **R2 = 0.9735**
- **MAE = 1.4331 %**
- **RMSE = 2.2400 %**

---

## 4) Deux modes de calcul (les deux predisent le SoH)

Les 2 modes servent a predire le meme SoH, avec une logique differente.

### Mode INTRA-CYCLE

- Prediction a partir de petites fenetres dans un meme cycle (`BIN_WINDOW`).
- SoH final du cycle = aggregation (mediane) des predictions des fenetres.
- Avantage: stable, simple, peu d'historique requis.
- Limite: courbe parfois lissee (variations cycle-a-cycle moins agressives).

### Mode INTER-CYCLES

- Prediction a partir d'une sequence de cycles consecutifs (`WINDOW_SIZE`).
- Utilise aussi des features derivees (Power, deltas, moyennes mobiles) quand necessaire.
- Avantage: suit mieux la tendance long terme.
- Limite: demande plus d'historique.

### Comment le mode est choisi ?

Le mode est deduit automatiquement depuis `output_model/config.json` (pas de switch manuel dans l'UI).

Pour une explication detaillee, voir:

- `DOCUMENTATION_MODES_CALCUL_SOH.md`

### Pourquoi le choix INTRA dans ce projet ?

Le choix actif est **INTRA-CYCLE** (`USE_INTRA_CYCLE_WINDOWS=true`) car il est aligne
avec la demande pedagogique:

- mesures en bins successifs dans un meme cycle,
- fenetres glissantes de type 3 bins,
- prediction du SoH du cycle observe.

Ce choix est pertinent pour une application web de prediction SoH cycle par cycle,
avec une sortie stable et interpretable.

### Pourquoi garder INTER dans le code ?

Le mode **INTER-CYCLES** est conserve pour l'evolutivite:

- il permet une extension future vers l'analyse de degradation long terme,
- il facilite l'experimentation sans re-ecrire toute l'application,
- il permet de re-entrainer un modele plus oriente tendance inter-cycles si besoin.

### 4.1 Feature engineering (ajout de variables derivees)

Le feature engineering est surtout utilise en **mode INTER-CYCLES** pour enrichir
l'information temporelle au-dela des mesures brutes.

Variables derivees principales:

- `Power = Voltage_measured * Current_measured`
  - represente la puissance instantanee et son evolution avec l'usure.
- `dV`
  - variation de tension entre deux cycles consecutifs d'une meme batterie.
- `dT`
  - variation de temperature entre deux cycles consecutifs.
- `dSoC`
  - variation de SoC entre cycles.
- `cycle_progress`
  - progression normalisee dans la vie de la batterie (debut -> fin).
- `Voltage_ma`, `Current_ma`, `Temperature_ma`, `SoC_ma`
  - moyennes mobiles (fenetre `MA_WINDOW`) pour lisser le bruit et capter la tendance.

Pourquoi c'est utile:

- mieux capter la dynamique de degradation long terme,
- reduire l'impact des fluctuations ponctuelles,
- donner au modele des signaux de tendance plus informatifs.

---

## 5) Application web (Flask + front custom)

### Backend

Fichier principal: `app_web.py`

Routes:

- `GET /` -> interface web
- `POST /api/predict` -> prediction CSV
- `GET /example-csv` -> telechargement de `test_battery.csv`

Fonctionnalites backend:

- validation forte du fichier (format, vide, colonnes)
- harmonisation intelligente des noms de colonnes (FR/EN/typos)
- gestion d'erreurs claire (messages retournes au front)
- prediction par cycle + agregation par batterie
- etiquetage etat (`bon`, `moyen`, `mauvais`)

### Frontend

Template: `templates/index.html`

Fonctionnalites UI:

- drag & drop CSV + bouton de deselection fichier
- modals d'erreur explicites
- tableau `3.1 Etat actuel batterie`
- tableau `3.2 Detail par cycle` (6 lignes par defaut + voir plus/moins)
- courbe `3.3 SoH par batterie`
- explication automatique du mode (INTRA/INTER)
- export d'un rapport complet `03 -> 3.3` en HTML

---

## 6) Regles metier de classification

- `bon` si SoH >= 80%
- `moyen` si 60% <= SoH < 80%
- `mauvais` si SoH < 60%

Code couleur:

- vert = bon
- orange = moyen
- rouge = mauvais

---

## 7) Schema CSV attendu (inference)

Colonnes minimales requises:

- `Voltage_measured`
- `Current_measured`
- `Temperature_measured`
- `SoC`
- `cycle_number`
- `battery_id` (**obligatoire**)

`SoH` est optionnelle en inference (utile seulement pour benchmark/verification, pas pour "donner la reponse" au modele).

Exemple de fichier:

- `test_battery.csv`

Etat actuel de `test_battery.csv`:

- 3180 lignes
- batteries: `B001`, `B0047`, `BAD_06`
- colonnes: signaux + cycle + battery_id (sans `SoH`)

---

## 8) Installation et execution

## Prerequis

- Python 3.10+ recommande
- Environnement virtuel (`venv`) conseille

## Installation

```bash
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

Si `requirements.txt` n'est pas present, installer au minimum:

- `flask`
- `pandas`
- `numpy`
- `tensorflow`
- `joblib`

## Lancer l'application

```bash
python app_web.py
```

Puis ouvrir:

- `http://127.0.0.1:5000`

---

## 9) Pipeline entrainement

Notebook principal:

- `battery_cycle.ipynb`

Script de generation degradee:

- `add_degraded_batteries.py`

Documentation modele complete:

- `DOCUMENTATION_MODELE_SOH.md`

---

## 10) Limites et bonnes pratiques

- Le modele predit bien globalement le SoH, mais aucun modele n'est parfait a 100%.
- Eviter les donnees hors distribution (capteurs tres differents, bruit extreme).
- Verifier la qualite des CSV d'entree (types, unites, colonnes).
- Si besoin d'un autre mode (INTRA vs INTER), il faut charger des artefacts entraines pour ce mode.

---

## 11) Structure du projet

```text
SOH/
|- app_web.py
|- soh_pipeline.py
|- battery_cycle.ipynb
|- add_degraded_batteries.py
|- test_battery.csv
|- DOCUMENTATION_MODELE_SOH.md
|- DOCUMENTATION_MODES_CALCUL_SOH.md
|- data/
|  |- battery_health_dataset.csv
|  |- battery_health_dataset_extended.csv
|- output_model/
|  |- config.json
|  |- scaler_X.joblib
|  |- scaler_y.joblib
|  |- soh_model.h5
|  |- soh_model.keras
|  |- training_history.json
|- templates/
|  |- index.html
|- notebook_functions/
|  |- __init__.py
|  |- normalize_raw_keys.py
|  |- split_cycle_indices.py
|  |- soh_to_class.py
```

---

## 12) Auteur

- **Fatoumata Siby**

