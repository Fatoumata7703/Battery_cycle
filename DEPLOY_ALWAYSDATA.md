# Deploiement sur Alwaysdata (Flask + modele SoH)

Ce guide deploie l'application web `app_web.py` sur Alwaysdata via WSGI.

## 1) Prerequis

- Le repo est pousse sur GitHub: `https://github.com/Fatoumata7703/Battery_cycle.git`
- Les fichiers suivants existent dans le projet:
  - `wsgi.py`
  - `requirements.txt`
  - `output_model/` (modele + scalers + config)
  - `templates/index.html`

## 2) Cote Alwaysdata (panel)

1. Creer un **site Python WSGI**.
2. Choisir une version Python compatible (3.10/3.11 selon dispo).
3. Definir le dossier applicatif (ex: `~/www/battery_cycle`).

## 3) Cote serveur Alwaysdata (SSH)

```bash
cd ~/www
git clone https://github.com/Fatoumata7703/Battery_cycle.git battery_cycle
cd battery_cycle
python -m venv venv
source venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

## 4) Configuration WSGI

Dans le panel Alwaysdata:

- **Working directory**: `~/www/battery_cycle`
- **WSGI file**: `~/www/battery_cycle/wsgi.py`
- **Application callable**: `application`

## 5) Redemarrer l'application

Dans le panel, redemarrer l'app WSGI.

## 6) Verification

- Ouvrir l'URL du site.
- Verifier:
  - chargement de la page,
  - upload CSV,
  - prediction,
  - export rapport.

## 7) Probleme frequents

### Erreur TensorFlow sur Alwaysdata

Selon l'offre Alwaysdata, TensorFlow peut etre trop lourd/non supporte.

Solutions:

- tester d'abord l'installation `pip install tensorflow`,
- si echec, basculer vers une offre supportant mieux les deps lourdes,
- ou migrer l'inference vers une API dediee (VM/Render/Railway) et garder Alwaysdata pour le front.

### Fichier modele introuvable

Verifier que `output_model/` est bien present sur le serveur et que `config.json` est lisible.

