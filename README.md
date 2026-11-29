<div align="center">

# 📈 NYSE Investor Studio
### Projet ML Groupe 20

<br>

[![Live](https://img.shields.io/badge/▶_Ouvrir_la_plateforme-studio--risque--portefeuille.netlify.app-0A2540?style=for-the-badge&labelColor=00C389)](https://studio-risque-portefeuille.netlify.app/)

<br>

![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white)
![JAX](https://img.shields.io/badge/JAX-A8B9CC?style=flat-square&logo=google&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?style=flat-square&logo=fastapi&logoColor=white)
![JavaScript](https://img.shields.io/badge/JavaScript-F7DF1E?style=flat-square&logo=javascript&logoColor=black)
![pytest](https://img.shields.io/badge/pytest-0A9EDC?style=flat-square&logo=pytest&logoColor=white)
![GitHub Actions](https://img.shields.io/badge/GitHub_Actions-2088FF?style=flat-square&logo=githubactions&logoColor=white)
![Netlify](https://img.shields.io/badge/Netlify-00C7B7?style=flat-square&logo=netlify&logoColor=white)

</div>

---

> [!NOTE]
> NYSE Investor Studio est accessible en ligne, sans installation :
> **https://studio-risque-portefeuille.netlify.app/**

<table>
<tr>
<td align="center" width="20%">💼<br><b>Portefeuille</b></td>
<td align="center" width="20%">🌐<br><b>Marchés & données</b></td>
<td align="center" width="20%">🔮<br><b>Prévisions IA</b></td>
<td align="center" width="20%">🛡️<br><b>Risque & analytique</b></td>
<td align="center" width="20%">📑<br><b>Recherche & rapports</b></td>
</tr>
</table>

<p align="center"><sub>Cinq espaces : Portefeuille, Marchés & données, Prévisions IA, Risque & analytique, Recherche & rapports. Données historiques NYSE 2010-2016, aucun conseil en investissement.</sub></p>

> [!TIP]
> Code source : `Livrables_NYSE_Investor_Studio/01_Plateforme/nyse-investor-studio/`.

<br>

## 🧠 Modèles de diffusion probabilistes appliqués aux séries financières du jeu de données public

> **New York Stock Exchange 2010-2016** : au lieu de prédire une seule trajectoire de prix, les
> modèles échantillonnent une distribution complète de scénarios futurs, ce qui donne des
> intervalles de confiance exploitables pour la gestion du risque.

<br>

## ✨ Ce que fait le projet

| | |
|:---:|---|
| 🧩 | **Imputation probabiliste** — reconstruction de valeurs manquantes dans les séries de prix (masques aléatoires et par blocs), comparée à des baselines : interpolation linéaire, KNN. |
| 📊 | **Prévision multi-horizons** — scénarios joints sur plusieurs titres à la fois, bandes à 90 % recalibrées par calibration conforme, évaluées en CRPS / nCRPS. |
| 🌀 | **Deux architectures de diffusion**, en taille réduite mais fidèles aux publications d'origine : voir ci-dessous. |
| 🔍 | **Interprétabilité** — importance par permutation, SHAP, erreurs par action / horizon / mois, histogrammes PIT et couverture empirique, régimes de volatilité, backtest de VaR avec test de Kupiec, stabilité entre graines aléatoires. |
| 🖥️ | **Plateforme web d'analyse** — site statique (marchés, indicateurs techniques, portefeuilles, stress tests, frontière efficiente, atelier de diffusion pas à pas) adossé à une API FastAPI. |

<table>
<tr>
<th width="50%">⏱️ TimeGrad</th>
<th width="50%">🔀 CSDI</th>
</tr>
<tr>
<td>encodeur GRU + réseau de débruitage résiduel à convolutions dilatées, génération autorégressive.</td>
<td>transformeur à attention temporelle puis inter-séries, avec information annexe.</td>
</tr>
</table>

<br>

## 🗂️ Données

<table>
<tr>
<td align="center"><h3>41</h3><sub>titres du NYSE</sub></td>
<td align="center"><h3>GICS</h3><sub>secteurs</sub></td>
<td align="center"><h3>OHLC</h3><sub>quotidiennes</sub></td>
<td align="center"><h3>2010 → 2016</h3><sub>période</sub></td>
</tr>
</table>

41 titres du NYSE (secteurs GICS), cotations OHLC quotidiennes de 2010 à 2016, issues du jeu
public *New York Stock Exchange* (Kaggle). Les données brutes ne sont pas versionnées : elles
se régénèrent avec `scripts/fetch_nyse.sh` puis `scripts/build_web_data.py`.

<br>

## 🛠️ Stack

| Domaine | Outils |
|---|---|
| **Python** | NumPy, JAX, pandas, scikit-learn, SHAP |
| **API** | FastAPI |
| **Front** | JavaScript (site statique sans framework) |
| **Tests** | pytest et jsdom pour les tests |
| **CI/CD** | GitHub Actions pour l'intégration continue et le déploiement |

<br>

## 📁 Arborescence

| Chemin | Contenu |
|---|---|
| 📦 `Livrables_NYSE_Investor_Studio/01_Plateforme/` | La plateforme : `web/`, `backend/`, `ml/`, `scripts/` |
| 📓 `Livrables_NYSE_Investor_Studio/04_Notebooks_et_donnees/` | Notebooks : EDA & prétraitement, imputation, prévision |
| 🔬 `Livrables_NYSE_Investor_Studio/05_Interpretabilite/` | Notebook d'interprétabilité et artefacts (figures, CSV) |

<br>

## 🚀 Démarrer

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

<br>

---

<div align="center">

## 👥 Équipe

**Projet ML — Groupe 20, 4 contributeurs : Mohamed El Amoury , Mohammed Habbani , Saad Adlani , Yassine Afoud**

<sub>Données historiques NYSE 2010-2016 · aucun conseil en investissement</sub>

</div>
