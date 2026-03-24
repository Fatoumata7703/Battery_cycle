# Modes de calcul SoH (INTRA-CYCLE et INTER-CYCLES)

Ce document explique clairement les 2 modes de calcul utilises dans le projet pour predire le **SoH (State of Health)**.

## 1) Point cle

Les deux modes ont le meme objectif:

- **Predire le SoH**

La difference est **comment** les donnees sont regroupees avant la prediction.

---

## 2) Mode INTRA-CYCLE

### Idee simple

Le modele regarde des petites fenetres de mesures **dans un meme cycle**.

### Comment le calcul est fait

Pour chaque `battery_id` et `cycle_number`:

1. On trie les lignes du cycle (par `SoC` decroissant).
2. On cree des fenetres glissantes de taille `BIN_WINDOW` (ex: 3).
3. Le modele predit un SoH pour chaque fenetre.
4. On prend la **mediane** des predictions comme SoH final du cycle.

### Conditions de donnees

- Il faut au minimum `BIN_WINDOW` lignes par cycle.
- Colonnes de base requises:
  - `Voltage_measured`
  - `Current_measured`
  - `Temperature_measured`
  - `SoC`
  - `cycle_number`
  - `battery_id`

### Avantages

- Robuste quand on a des mesures detaillees dans chaque cycle.
- Stable pour l'affichage par cycle.

### Limite

- Peut **lisser** la courbe (variations cycle-a-cycle parfois moins agressives).

---

## 3) Mode INTER-CYCLES

### Idee simple

Le modele regarde une sequence de **plusieurs cycles consecutifs** pour predire le SoH du cycle suivant.

### Comment le calcul est fait

1. On agregue d'abord les mesures au niveau cycle (moyennes par cycle).
2. On calcule des features derivees (ex: `Power`, `dV`, `dT`, `dSoC`, moyennes mobiles).
3. On construit des fenetres temporelles de taille `WINDOW_SIZE`.
4. Le modele predit le SoH du cycle cible associe a chaque fenetre.

### Conditions de donnees

- Il faut assez de cycles (au moins `WINDOW_SIZE + 1`).
- Colonnes de base requises:
  - `Voltage_measured`
  - `Current_measured`
  - `Temperature_measured`
  - `SoC`
  - `cycle_number`
  - `battery_id`

### Avantages

- Capture mieux la tendance de degradation sur la duree.
- Bon pour le suivi long terme.

### Limite

- Si l'historique est court, la prediction est moins exploitable.

---

## 4) Comment le mode est choisi dans l'application

Le mode n'est pas choisi manuellement dans l'UI.

Il est deduit depuis `output_model/config.json`:

- `USE_INTRA_CYCLE_WINDOWS = true` -> **INTRA-CYCLE**
- sinon -> **INTER-CYCLES**

Donc le mode depend du type de modele entraine et charge.

## 4.1 Choix retenu pour ce projet

Dans ce projet, le mode retenu est **INTRA-CYCLE** (`USE_INTRA_CYCLE_WINDOWS=true`),
car il correspond au cadre du sujet:

- bins successifs a l'interieur d'un cycle,
- fenetres glissantes courtes (3 bins),
- prediction du SoH du cycle complet a partir d'une portion de cycle.

## 4.2 Pourquoi INTER est conserve dans le code

Le mode **INTER-CYCLES** est garde pour l'evolution future:

- etudier plus finement la tendance de degradation entre cycles,
- comparer les performances INTRA vs INTER sur d'autres jeux de donnees,
- reutiliser le meme socle applicatif si un modele inter-cycle est re-entraine.

---

## 5) Reponse rapide a la question frequente

### "Les deux modes predisent-ils le SoH ?"

**Oui.** Les deux modes predisent bien le SoH.  
Ils utilisent juste une logique de calcul differente.

### "Pour mon cas, c'est bien ?"

**Oui.** Ton pipeline est coherent:  
tu fournis les colonnes requises, le modele predit le SoH, puis l'app classe en `bon / moyen / mauvais`.

---

## 6) Resume en une ligne

- **INTRA-CYCLE**: prediction par cycle a partir de micro-fenetres dans le cycle (plus stable, plus lisse).
- **INTER-CYCLES**: prediction basee sur l'historique de cycles (meilleure lecture de tendance long terme).

