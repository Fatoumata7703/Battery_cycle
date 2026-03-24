# Documentation du modele SoH (construction complete)

## 1. Probleme traite

Le systeme estime le **SoH (State of Health)** d'une batterie Li-ion a partir des signaux electriques.

- Variable cible: `SoH` (en %)
- Vision physique:
  - batterie saine -> SoH eleve
  - batterie degradee -> SoH plus faible
- Objectif ML:
  - apprendre la relation entre profils electriques et etat de sante
  - fournir une estimation interpretable par cycle puis au niveau batterie

---

## 2. Donnees et justification des choix

## 2.1 Jeu de donnees principal

Le modele final est entraine a partir de:

- `data/battery_health_dataset_extended.csv`

Ce fichier combine:

- des batteries "bonnes / normales"
- des batteries "degradees"

L'objectif est de couvrir une plage de SoH suffisamment large pour eviter qu'un modele n'apprenne que des etats proches de 70-100%.

## 2.2 Pourquoi augmenter les batteries degradees

Sans extension degradee, un modele peut:

- mal representer les regimes de fin de vie,
- surestimer les batteries tres usees,
- et perdre en robustesse sur des cas reels critiques.

L'ajout de batteries degradees permet de:

- enrichir la distribution SoH bas,
- stabiliser l'apprentissage dans les zones faibles,
- ameliorer la separation bon vs mauvais.

---

## 3. Construction du pipeline (du debut a la fin)

Le pipeline dans `battery_cycle.ipynb` suit ces etapes:

1. Chargement et nettoyage
2. Verification des colonnes et types
3. Preparation des donnees selon le mode choisi (intra ou inter)
4. Feature engineering
5. Normalisation
6. Construction des sequences
7. Entrainement CNN-BiLSTM
8. Evaluation
9. Sauvegarde des artefacts

---

## 4. Feature engineering

Deux schemas existent selon le mode.

## 4.1 Features du modele final actif (intra)

D'apres `output_model/config.json`:

- `Voltage_measured`
- `Current_measured`
- `Temperature_measured`
- `SoC`
- `cycle_number`

### Pourquoi ces variables

- `Voltage`, `Current`, `Temperature`: signature electro-thermique de la degradation.
- `SoC`: position dans la decharge.
- `cycle_number`: usure cumulative (proxy temps d'usage).

## 4.2 Features derivees (mode inter)

Le mode inter construit en plus des variables comme:

- `Power`, `dV`, `dSoC`, `cycle_progress`
- moyennes mobiles (`Voltage_ma`, `Current_ma`, `Temperature_ma`, `SoC_ma`)

Ces derivees servent a modeliser la tendance entre cycles.

---

## 5. Prediction depuis le debut de SoC

Le choix methodologique est de predire le SoH a partir de la dynamique de decharge
des premiers points SoC (et plus globalement du profil SoC du cycle), sans attendre la fin complete.

Dans le mode intra:

- les mesures d'un cycle sont triees par SoC decroissant,
- des fenetres glissantes sont construites,
- chaque fenetre produit une estimation,
- le SoH du cycle est obtenu par aggregation des estimations de fenetres.

Cela permet une estimation exploitable tot dans le cycle, conforme a un usage terrain.

---

## 6. Les deux modes: INTRA vs INTER

## 6.1 Mode INTRA-cycle (principal)

- `USE_INTRA_CYCLE_WINDOWS = true`
- `BIN_WINDOW = 3`
- Unite d'entree: 3 mesures consecutives dans un meme cycle.
- Unite de sortie: SoH du cycle.

Avantages:

- fonctionne avec peu d'historique batterie,
- adapte aux CSV de mesures "cycle par cycle",
- bon compromis precision/simplicite.

## 6.2 Mode INTER-cycles (alternatif)

- `USE_INTRA_CYCLE_WINDOWS = false`
- `WINDOW_SIZE` plus grand (ex. 12)
- Unite d'entree: sequence de cycles.
- Unite de sortie: SoH d'un cycle cible suivant.

Avantages:

- exploite une dynamique long terme.

Limite:

- necessite davantage d'historique structure.

---

## 7. Architecture modele

Le coeur est un reseau **CNN-BiLSTM**:

- Conv1D: extraction de motifs locaux sur signaux
- BiLSTM: prise en compte de dependances sequence
- Dense final: regression SoH

Pourquoi cette architecture:

- CNN capte la forme locale des courbes,
- BiLSTM capte la dynamique temporelle,
- combinaison pertinente pour series electrochimiques.

---

## 8. Normalisation et non-fuite de cible

- Les features d'entree sont normalisees via `scaler_X`.
- La cible SoH est normalisee via `scaler_y` pour l'entrainement.
- En inference, si la colonne `SoH` est presente dans un CSV:
  - elle est retiree avant prediction,
  - elle ne sert qu'a benchmark (`SoH_true`, MAE),
  - donc pas de fuite de cible.

---

## 9. Niveau de prediction et aggregation

Le systeme predit:

1. **SoH par cycle** (`SoH_pred`)
2. **SoH global batterie** (`SoH_pred_pct`) par moyenne des cycles fournis

Interpretation:

- niveau local: etat cycle courant
- niveau global: indicateur synthese batterie

---

## 10. Resultats obtenus

Resultats du notebook (jeu test):

- `R2 = 0.9735`
- `MAE = 1.4331 %`
- `RMSE = 2.2400 %`

Signification:

- R2 eleve: bonne capacite explicative globale.
- MAE faible: erreur moyenne faible en points de SoH.
- RMSE controlee: pas d'explosion d'erreurs fortes.

En classes derivees, l'accuracy globale est autour de 0.90, avec une vigilance sur
la classe "Excellent", plus difficile (rappel plus bas).

---

## 11. Exemple de comportement attendu

Sur un fichier contenant:

- `B1` en cycles avances/degrades
- `B2` en cycles precoces/sains

Le modele retourne typiquement:

- `B1`: SoH bas -> `mauvais`
- `B2`: SoH eleve -> `bon`

Ce comportement confirme que le modele capture correctement les signatures de degradation.

---

## 12. Portee et limites

Le modele estime le SoH **au cycle observe**.

Il ne predit pas directement:

- "dans combien de jours/mois la batterie passera sous un seuil"
- la RUL calendaire

Pour cela, il faudrait un modele prognostic dedie avec variables temporelles reelles.

---

## 13. Conclusion

Le modele mis en place est coherent et robuste:

- construction claire de bout en bout,
- feature engineering pertinent,
- enrichissement degrade justifie,
- prediction exploitable des le debut du profil SoC,
- double logique intra/inter disponible,
- performances quantitatives solides,
- interpretation metier simple (SoH cycle et SoH global batterie).

