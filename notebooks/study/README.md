# Notebooks d'étude

Le travail de `notebooks/notebook_1.ipynb` et `notebooks/notebook_2_wiener.ipynb`, découpé en
un notebook par objectif. Le code partagé (chemins, chargement, filtres, autocorrélation,
résidus Wiener, méthodes d'upsampling, tracés) est dans `common.py`.

| notebook | objectif | origine |
|---|---|---|
| `00_donnees.ipynb` | Télécharger et décrire les données : Firefly (Synthbuster), COCO `test2017` | nb1 §1 et §C |
| `01_moyenne_et_filtres.ipynb` | Signal commun : moyenne des images, filtre passe-haut (gaussien / laplacien), autocorrélation, pics | nb1 §A |
| `02_residus_wiener.ipynb` | Signal commun : moyenne des résidus Wiener (`noise_extract`, `extract_single`), spectre, comparaison au gaussien | nb2 §A |
| `03_upsampling.ipynb` | Simulations : interpolation, convolution transposée, cascade, comparées à Firefly avec les deux analyses | nb1 §B + nb2 §B |
| `04_comparaison_coco.ipynb` | Contrôle sur des photos réelles (COCO) avec les deux analyses | nb1 §C + nb2 §C |

## Ordre d'exécution

`00` → `01` → `02` → `03` / `04`.

Les notebooks 01 et 02 mettent leurs moyennes en cache (`results/01_mean_autocorr/` et
`results/02_wiener_residuals/`, mêmes fichiers que les anciens notebooks) ; 03 et 04 relisent
ces caches pour tracer la référence Firefly. Toutes les images d'une taille sont tirées dans le
même ordre aléatoire (`SEED` dans `common.py`), donc les caches existants restent valides.
