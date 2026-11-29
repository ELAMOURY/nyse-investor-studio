# Déployer la plateforme sur un lien à vous

Le site est **un seul fichier statique** : `web/dist/index.html` (version neutre, sans aucune mention de claude.ai).
Aucun serveur, aucune base de données, aucune clé d'API. Les données de l'utilisateur restent dans son navigateur.

## Option 1 : Netlify Drop (le plus rapide, 2 minutes)
1. Allez sur https://app.netlify.com/drop et glissez le fichier `index.html` (ou le dossier `web/dist`).
2. Netlify donne une adresse du type `https://xxxx.netlify.app`. Dans *Site configuration > Change site name*, choisissez un nom neutre, par exemple `portefeuille-studio` -> `https://portefeuille-studio.netlify.app`.

## Option 2 : GitHub Pages
1. Créez un dépôt **public** dont le nom est neutre (par exemple `portefeuille-studio`) et poussez ce dossier sur `main`.
2. *Settings > Pages > Source : GitHub Actions*. Le workflow `.github/workflows/pages.yml` publie `web/dist/index.html`.
3. L'adresse est `https://<votre-utilisateur>.github.io/<nom-du-depot>/`. Elle contient votre nom d'utilisateur GitHub et le nom du dépôt : choisissez-les sans les mots que vous voulez éviter.

## Option 3 : Cloudflare Pages ou Vercel
Importez le dépôt, répertoire de sortie `web/dist`, aucune commande de build.

## Nom de domaine personnel
Chaque hébergeur permet d'ajouter un domaine (par exemple `monsite.fr`) dans ses réglages. L'achat du domaine se fait chez un registrar.

## À savoir
- Le site charge deux ressources externes : les polices Google Fonts (facultatif, une police de secours existe) et la bibliothèque jsPDF depuis cdnjs (nécessaire pour les rapports PDF). Sans connexion à ces deux sites, le reste fonctionne.
- Hors ligne ou en autonome, l'assistant répond avec des réponses prédéfinies ; il n'appelle aucun service externe.
- Les noms de fonctions comme « Prévisions IA » ou « Assistant IA » sont conservés dans l'interface. Pour les renommer, modifiez `web/src/v3.js` (objet `WS`) et relancez `python web/src/build.py`.
- Vérifiez la licence du jeu de données NYSE d'origine avant de rendre le dépôt public.
