"""Version « neutre » pour hébergement autonome : aucun texte affiché ne cite claude.ai.
Lit web/index.html, écrit web/dist/index.html (un seul fichier déployable)."""
import pathlib, re
root = pathlib.Path(__file__).resolve().parent.parent
h = (root / 'index.html').read_text(encoding='utf-8')
R = [("L’authentification est celle de claude.ai : quand vous êtes connecté, vos portefeuilles, listes de suivi et expériences sont enregistrés dans un espace privé que les autres personnes ne peuvent pas lire. Hors connexion, ils sont gardés dans ce navigateur.",
      "Vos portefeuilles, listes de suivi et expériences sont gardés dans ce navigateur (stockage local) et ne sont envoyés nulle part. Effacer les données du site dans le navigateur les supprime."),
     ("Sur claude.ai, vos portefeuilles et expériences sont enregistrés dans un espace privé ; ailleurs, ils restent dans ce navigateur.","Vos portefeuilles et expériences restent dans ce navigateur."),
     ("Ouvrez la plateforme sur claude.ai pour poser des questions libres.","Reformulez avec l’un de ces thèmes."),
     ("L’IA n’est pas disponible ici : je réponds à des questions fréquentes avec des réponses prédéfinies. Ouvrez la plateforme sur claude.ai pour des questions libres.","Je réponds à des questions fréquentes sur la plateforme : indicateurs, modèles, données, exports.")]
for a, b in R:
    assert h.count(a) == 1, ('absent ou multiple', a[:60]); h = h.replace(a, b)
(root / 'dist').mkdir(exist_ok=True); (root / 'dist' / 'index.html').write_text(h, encoding='utf-8')
vis = re.sub(r'<script.*?</script>', '', h, flags=re.S)
print('dist/index.html', round(len(h) / 1e6, 2), 'Mo ; mentions « claude » hors scripts :', len(re.findall('claude', vis, flags=re.I)))
