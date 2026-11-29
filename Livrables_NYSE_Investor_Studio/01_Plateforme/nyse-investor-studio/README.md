# NYSE Investor Studio

Plateforme web d'analyse de portefeuille, de risque et de scénarios probabilistes sur le jeu public NYSE 2010-2016
(AAPL, MSFT, AMZN, JPM, XOM). Site statique (un seul `index.html`) + backend FastAPI + pipeline d'entraînement NumPy.

## Structure
| Dossier | Contenu |
|---|---|
| `web/index.html` | **Le site déployable** (généré). Accueil, page Espaces, 5 espaces de travail, modèles IA embarqués |
| `web/src/` | Sources lisibles : `orig.html`, `v2*` (données, IA, exports, persistance), `v3*` (accueil, navigation, design), `v4*` (assistant), `v5*` (41 titres, indicateurs, backtest, risque avancé, calibration), `build.py` |
| `web/data/` | `real.json` (OHLC de 41 titres, noms et secteurs GICS) et `models.json` (poids float32 base64, évaluations, calibration conforme, journaux d'entraînement) |
| `web/tests/` | Tests jsdom : navigation, onglets, inférence, expériences, PDF |
| `ml/training/` | Variantes MLP (NumPy) : `diffusion_np.py`, `run_all.py`, `calibrate.py`. Architectures fidèles (JAX) : `jax_models.py`, `train_orig.py`, `eval_orig.py` |
| `ml/baselines`, `ml/evaluation` | Interpolation linéaire, KNN, masques, CRPS / nCRPS, banc d'essai |
| `backend/` | API FastAPI : analytique, risque, optimisation, benchmark d'imputation (+ 14 tests) |
| `scripts/fetch_nyse.sh`, `scripts/build_web_data.py` | Télécharge le CSV d'origine ; génère `web/data/real.json` (41 titres) |

## Fonctions principales
- **Marchés & données** : 41 titres, recherche, filtre par secteur, chandeliers, moyennes mobiles, bandes de Bollinger, RSI, MACD, comparaison de deux titres (base 100, corrélation), import CSV.
- **Risque & analytique** : indicateurs, stress tests, optimisation avec plafond de poids ; **Backtest** (acheter-conserver, rééquilibrage à poids égaux ou actuels, variance minimale glissante, coûts) ; **Risque avancé** (contribution au risque, frontière efficiente, Monte Carlo par rééchantillonnage historique conjoint, test de la VaR avec test de Kupiec).
- **Deux familles de modèles** (sélecteur dans Prévisions IA) : **TimeGrad et CSDI, architectures fidèles en taille réduite** (TimeGrad : encodeur GRU + réseau de bruit résiduel à convolutions dilatées conditionné, génération autorégressive ; CSDI : transformeur à attention temporelle puis inter-séries, information annexe, activation à porte), entraînées en JAX ; ou **variantes MLP simplifiées** (NumPy). Les résultats, diagnostics et scénarios suivent la famille choisie.
- **Atelier de diffusion** (Prévisions IA) : bruitage et calendrier de bruit sur de vraies séries ; **débruitage pas à pas** de l'imputation et de la prévision (lecture animée, état bruité x_t ou estimation propre x̂₀, valeur réelle révélable) ; **diagnostics probabilistes** (histogrammes PIT, courbes de calibration, couverture 50/90 %, nCRPS par origine) ; **étude du nombre d'étapes et d'échantillons** (qualité et temps) ; **prévision conditionnelle** (rendement hypothétique de la dernière séance, comparé au bruit de simulation avec les mêmes tirages).
- **Prévisions IA** : scénarios joints, calibration conforme des bandes à 90 % (offsets estimés sur la validation, couverture mesurée sur le test : ~80 % -> ~87 %, sous le niveau visé de 90 %), imputation, benchmark CRPS.
- **Portefeuille** : portefeuilles multiples, portefeuilles modèles (illustratifs), liste de suivi. Un bouton « Expliquer » sous chaque graphique interroge l'assistant.

## Assistant IA
Bouton « Assistant » en bas à droite de chaque page. Sur claude.ai, il interroge Claude (capacité `sample`, sur le compte de l'utilisateur, avec son consentement)
avec le contexte courant (page, portefeuille, indicateurs, dernières expériences, scores des modèles) et quatre outils : `navigate`, `portfolio_metrics`, `stress_test`, `asset_stats`.
Hors claude.ai (GitHub Pages, local), aucune IA n'est appelée : il répond à une trentaine de questions fréquentes avec des réponses prédéfinies (mode annoncé dans l'en-tête).
Pour un vrai chatbot sur GitHub Pages, il faudrait un petit serveur proxy qui garde la clé d'API côté serveur : ne mettez jamais de clé dans le code du site.

## Déployer
Voir `DEPLOIEMENT.md` (Netlify Drop, GitHub Pages, Cloudflare Pages, domaine personnel). La version à déployer est `web/dist/index.html`, sans mention de claude.ai.

## Déployer sur GitHub Pages
1. Créez un dépôt, poussez ce dossier sur la branche `main`.
2. *Settings → Pages → Source : GitHub Actions*. Le workflow `.github/workflows/pages.yml` publie `web/index.html`.
3. Le site est servi sur `https://<utilisateur>.github.io/<dépôt>/`.

Aucun build n'est requis pour déployer : `web/dist/index.html` est déjà généré (la version `web/index.html` conserve les fonctions réservées à claude.ai). Pour le régénérer après modification des sources : `python web/src/build.py`.

## Lancer en local
    python -m http.server -d web 8000        # puis http://localhost:8000
    cd web && npm install && npm test         # tests jsdom
    pip install -r backend/requirements.txt && python -m pytest backend/tests
    uvicorn backend.main:app --reload         # API sur http://localhost:8000/docs

## Réentraîner les modèles
    sh scripts/fetch_nyse.sh
    python scripts/build_web_data.py          # web/data/real.json (41 titres)
    python ml/training/run_all.py 8000 6000   # pas CSDI, pas TimeGrad ; régénère web/data/models.json
    python ml/training/calibrate.py           # ajoute la calibration conforme à models.json
    python web/src/build.py

Architectures fidèles (nécessite `pip install -r ml/requirements-train.txt`) :

    python ml/training/train_orig.py tg 3000
    python ml/training/train_orig.py csdi 8000
    python ml/training/eval_orig.py imp random; python ml/training/eval_orig.py imp block
    python ml/training/eval_orig.py fc; python ml/training/eval_orig.py calib; python ml/training/eval_orig.py vectors; python ml/training/eval_orig.py merge
    python web/src/build.py

## Statut honnête
- **Données** : extrait figé du jeu NYSE 2010-2016 (clôtures ajustées des fractionnements). Aucune cotation en direct. Vérifiez la licence du jeu d'origine avant redistribution.
- **Architectures fidèles (réduites)** : TimeGrad (GRU 48 unités, 4 couches résiduelles dilatées, 21 526 paramètres) et CSDI (2 couches, 16 canaux, 2 têtes, 15 769 paramètres), réimplémentés et entraînés ici, pas le code ni les poids des auteurs. Imputation : nCRPS 0,57-0,62 contre 0,68-1,3 pour les références (couverture à 90 % ≈ 0,90). Prévision : à 1 jour 0,75 contre 0,72-0,73 pour les références (égalité statistique), à 5 jours 0,69 contre 0,69 ; couverture à 90 % : 83 %. Les passes avant JavaScript sont vérifiées contre JAX (écart ~1e-7, `web/tests/vectors_orig.json`). Inférence navigateur : ~9 s pour 3 fenêtres d'imputation (20 échantillons), ~40 s pour l'expérience complète.
- **CSDI simplifié** (imputation, variante MLP) : entraîné et évalué (nCRPS 0,63-0,69 contre 0,68-1,3 pour les références sur le test 2015-2016). Débruiteur MLP, pas l'architecture à attention de l'article. Une seule période de test, 5 titres : les petits écarts ne sont pas concluants.
- **TimeGrad simplifié** (prévision) : entraîné et évalué, **fait moins bien** que le rééchantillonnage historique (nCRPS 1 j 0,79 contre 0,73) et sous-estime l'incertitude (couverture 90 % : 79 %). Expérimental.
- **Échantillonnage accéléré** : les étapes de débruitage peuvent être sautées (50, 25, 10, 5, 2). Pour moins de 50 étapes, l'estimation x̂₀ est écrêtée à ±6 σ, sinon l'échantillonnage diverge ; le chemin à 50 étapes n'est pas écrêté et reproduit exactement les résultats de `ml/training` (CRPS identique). À 2 étapes la qualité se dégrade nettement. Le modèle n'a été entraîné qu'avec les 50 étapes.
- **Diagnostics** : le PIT des baselines calibrées est calculé analytiquement ; celui du CSDI et du prévisionniste vient des échantillons. Les chiffres du navigateur sont recoupés avec ceux de Python dans `web/tests/diffusion.test.js`.
- **Backtest et Monte Carlo** : univers = positions actuelles (biais de survie) ; les décisions n'utilisent que des données passées. Monte Carlo = rééchantillonnage de l'historique, pas une prévision. Les modèles IA ne couvrent toujours que 5 titres.
- **Non réalisé** : transactions datées et ventes partielles, anglais/français, export Excel, PWA, partage en lecture seule, parcours guidé.
- **Comptes** : hors claude.ai, la sauvegarde est locale (navigateur). La sauvegarde par compte n'existe que lorsque la page est hébergée sur claude.ai.
- **Backend FastAPI** : n'expose pas les modèles NumPy ; ses entrées `/models` indiquent « unavailable » faute de point de contrôle PyTorch. Pas encore fournis : base PostgreSQL, Docker Compose, authentification propre.
- Les scénarios et stress tests ne sont pas des prédictions ; ce n'est pas un conseil en investissement.
