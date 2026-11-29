# NYSE Investor Studio — Projet ML Groupe 20
NYSE Investor Studio est accessible en ligne, sans installation :
https://studio-risque-portefeuille.netlify.app/

Cinq espaces : Portefeuille, Marchés & données, Prévisions IA, Risque & analytique, Recherche & rapports. Données historiques NYSE 2010-2016, aucun conseil en investissement.

Code source : Livrables_NYSE_Investor_Studio/01_Plateforme/nyse-investor-studio/.

#Modèles de diffusion probabilistes appliqués aux séries financières du jeu de données public#
**New York Stock Exchange 2010-2016** : au lieu de prédire une seule trajectoire de prix, les
modèles échantillonnent une distribution complète de scénarios futurs, ce qui donne des
intervalles de confiance exploitables pour la gestion du risque.

## Ce que fait le projet

- **Imputation probabiliste** — reconstruction de valeurs manquantes dans les séries de prix
  (masques aléatoires et par blocs), comparée à des baselines : interpolation linéaire, KNN.
- **Prévision multi-horizons** — scénarios joints sur plusieurs titres à la fois, bandes à
  90 % recalibrées par calibration conforme, évaluées en CRPS / nCRPS.
- **Deux architectures de diffusion**, en taille réduite mais fidèles aux publications
  d'origine :
  - **TimeGrad** — encodeur GRU + réseau de débruitage résiduel à convolutions dilatées,
    génération autorégressive.
  - **CSDI** — transformeur à attention temporelle puis inter-séries, avec information annexe.
- **Interprétabilité** — importance par permutation, SHAP, erreurs par action / horizon / mois,
  histogrammes PIT et couverture empirique, régimes de volatilité, backtest de VaR avec test
  de Kupiec, stabilité entre graines aléatoires.
- **Plateforme web d'analyse** — site statique (marchés, indicateurs techniques, portefeuilles,
  stress tests, frontière efficiente, atelier de diffusion pas à pas) adossé à une API FastAPI.

## Données

41 titres du NYSE (secteurs GICS), cotations OHLC quotidiennes de 2010 à 2016, issues du jeu
public *New York Stock Exchange* (Kaggle). Les données brutes ne sont pas versionnées : elles
se régénèrent avec `scripts/fetch_nyse.sh` puis `scripts/build_web_data.py`.

## Stack

Python (NumPy, JAX, pandas, scikit-learn, SHAP), FastAPI, JavaScript (site statique sans
framework), pytest et jsdom pour les tests, GitHub Actions pour l'intégration continue et le
déploiement.

## Arborescence

| Chemin | Contenu |
|---|---|
| `Livrables_NYSE_Investor_Studio/01_Plateforme/` | La plateforme : `web/`, `backend/`, `ml/`, `scripts/` |
| `Livrables_NYSE_Investor_Studio/04_Notebooks_et_donnees/` | Notebooks : EDA & prétraitement, imputation, prévision |
| `Livrables_NYSE_Investor_Studio/05_Interpretabilite/` | Notebook d'interprétabilité et artefacts (figures, CSV) |

## Démarrer

```bash
cd Livrables_NYSE_Investor_Studio/01_Plateforme/nyse-investor-studio

# Site : aucun build nécessaire, ouvrir web/index.html

# Backend
pip install -r backend/requirements.txt
uvicorn backend.main:app --reload
pytest backend/tests

# Tests du site
cd web && npm install && npm test
```

## Équipe

Projet ML — Groupe 20, 4 contributeurs.
