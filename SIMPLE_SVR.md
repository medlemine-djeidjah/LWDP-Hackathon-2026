# Humectation foliaire avec un bilan d’eau et un SVR

[Diapositives avec notes](artifacts/Soutenance_SVR.pptx) · [PDF](artifacts/Soutenance_SVR.pdf) · [Modèle autonome](simple_svr/model.py) · [Prédictions](artifacts/submission_simple_svr.csv)

## À dire en 30 secondes

« Une feuille peut rester mouillée plusieurs heures après la pluie. Nous simulons donc, heure par heure, l’eau qui se dépose et celle qui s’évapore. Une métaheuristique appelée évolution différentielle règle les paramètres de ce bilan sur les données d’entraînement. Ensuite, un SVR à noyau gaussien apprend à corriger les erreurs du bilan à partir de journées similaires. Nous avons aussi testé la sensibilité au seuil de rosée. Sur 35 stations, cette méthode réduit l’erreur moyenne de 17 minutes par jour par rapport au SVR météo seul. »

## Comment fonctionne le modèle ?

1. **Simuler la persistance de l’eau.** Un stock entre 0 et 1 représente l’humidité de la feuille. La pluie et la condensation l’alimentent. Le vent, le rayonnement et l’écart au point de rosée influencent le séchage. Le modèle additionne les fractions d’heures humides sur 24 h. Les huit heures précédentes servent à initialiser le stock si les jours se suivent dans la même année.
2. **Régler neuf coefficients.** Le seuil de rosée, l’effet du refroidissement près du sol, du vent, du soleil, du gel et de la pluie, deux vitesses de mouillage et de séchage et un seuil de détection. L’évolution différentielle teste 54 candidats pendant au plus 40 générations sur 6 000 journées tirées au sort. Elle utilise les écarts entre candidats pour proposer de nouvelles valeurs et conserve celles qui réduisent la MAE. Les seuils et la saturation rendent une recherche sans dérivées intéressante. Aucun optimum global n’est garanti.
3. **Corriger la durée.** Le SVR apprend la différence entre durée observée et durée simulée. On ajoute la correction à la durée simulée, puis on borne la prédiction entre 0 et 24 h. Le noyau gaussien mesure la proximité de deux journées standardisées par `exp(−γ‖x−z‖²)`. Le modèle utilise C = 5, γ = 0,25 divisé par le nombre de variables et ε = 0 pour pénaliser tous les écarts absolus. La standardisation est apprise sur le seul échantillon d’entraînement. La taille est limitée à 10 000 jours pour maîtriser le coût du noyau exact.

Le SVR reçoit **11 variables**. Quatre décrivent la nuit (température, vent, refroidissement près du sol, durée sous faible rayonnement). Quatre décrivent l’humidité et la pluie (heures proches du point de rosée, heures pluvieuses, cumul de pluie plafonné à 4 mm par heure et transformé par log1p, heures pluvieuses des huit heures précédentes). Les trois dernières sont les durées simulées au seuil calibré et à ±0,5 °C.

## Ce que l’on peut défendre

**Où est l’originalité ?** Dans la façon de corriger un bilan physique et de transmettre au SVR sa sensibilité au seuil de rosée. Les deux algorithmes sont classiques. Les deux durées perturbées indiquent si une petite variation du seuil peut fortement changer le résultat. Ce sont des scénarios, sans interprétation probabiliste.

**Comment vérifier l’apport de chaque choix ?** En retirant un élément à la fois sur les mêmes journées. Les résultats ci-dessous concernent la validation locale sur 25 332 journées des années 2023 et 2025. Les stations sont réparties en cinq groupes. Chaque groupe est évalué après entraînement sur les quatre autres en 2019–2022, avec des tirages reproductibles. Les essais de sélection des variables ont utilisé les scores de 2023. L’évaluation reste exploratoire.

| Variante | 2023 | 2025 | MAE globale (h) |
|---|---:|---:|---:|
| Bilan fixe | 2,813 | 3,283 | 3,048 |
| SVR sur les huit variables météo | 2,806 | 3,136 | 2,972 |
| Sans SVR, bilan optimisé | 2,611 | 3,031 | 2,822 |
| Sans évolution différentielle, bilan fixe corrigé | 2,551 | 2,967 | 2,759 |
| Sans les deux simulations de sensibilité | 2,505 | 2,907 | 2,706 |
| **Modèle complet** | **2,492** | **2,882** | **2,687** |

La MAE globale pondère chaque journée de la même façon, comme le score officiel. La moyenne à poids égal par climat et année vaut 2,777 h. Le modèle complet bat le SVR météo sur les 35 stations et le bilan optimisé sur 33 stations. La sensibilité apporte environ 1,1 minute par jour en moyenne. La correction peut dégrader une journée particulière.

**Pourquoi 2019 ?** Les données historiques présentent un changement de distribution autour de 2018. Nous avons choisi les années récentes et les stations métropolitaines. Le modèle final tire ses exemples dans toutes les années d’entraînement disponibles à partir de 2019, dont 2023 et 2025. Les mesures horaires d’humectation et les identifiants de station ne servent jamais d’entrées au SVR. Aucune source externe n’est requise.

**Pourquoi préférer cette solution ?** Elle se décrit par un bilan et une correction et se réentraîne sur CPU. La cible de 1,7 à 2,0 h reste hors d’atteinte dans ces essais. L’ancien ensemble a obtenu environ 2,50 h avec un autre protocole. Les chiffres ne démontrent aucun avantage sur cet ensemble. Le score Kaggle de cette version reste inconnu.

## Reproduire les résultats

Depuis la racine du dépôt, avec les données fournies et les dépendances de [simple_svr/requirements.txt](simple_svr/requirements.txt) installées dans l’environnement Python.

```bash
.venv/bin/python benchmark_simple_svr.py
.venv/bin/python generate_simple_svr.py
.venv/bin/python data/code_kit/run.py --team simple_svr --train data/train --test data/test --out artifacts/check_simple_svr.csv
```

Le benchmark enregistre les prédictions de validation dans `artifacts/simple_svr_oof.csv`. Le deuxième script produit `artifacts/submission_simple_svr.csv` dans l’ordre des 9 898 identifiants attendus. Le kit officiel produit les 37 468 lignes des 53 stations. Pour les ablations, ajouter séparément `--params '{"use_evolution":false}'`, `--params '{"use_svr":false}'` ou `--params '{"use_sensitivity":false}'` au troisième appel.

Le dossier autonome à fournir pour cette variante est `simple_svr/`. Conserver le même modèle pour les prédictions et le code remis. Mentionner l’aide de l’IA pour le développement, les expériences et la préparation des diapositives dans la déclaration demandée par le sujet.
