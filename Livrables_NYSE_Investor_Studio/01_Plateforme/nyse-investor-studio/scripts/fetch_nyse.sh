#!/usr/bin/env sh
# Télécharge le jeu public NYSE 2010-2016 (prices-split-adjusted.csv, ~50 Mo) pour réentraîner les modèles.
# Vérifiez la licence du jeu d'origine (Kaggle "New York Stock Exchange") avant toute redistribution.
set -e
mkdir -p data/raw
curl -L --fail -o data/raw/prices-split-adjusted.csv \
  "https://raw.githubusercontent.com/ashishpatel26/NYSE-STOCK_MARKET-ANALYSIS-USING-LSTM/master/nyse/prices-split-adjusted.csv"
curl -L --fail -o data/raw/securities.csv \
  "https://raw.githubusercontent.com/ashishpatel26/NYSE-STOCK_MARKET-ANALYSIS-USING-LSTM/master/nyse/securities.csv"
echo "OK -> data/raw/prices-split-adjusted.csv, data/raw/securities.csv"
