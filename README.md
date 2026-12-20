# Retirer le refus d'une IA

Réimplémentation d'Arditi et al., « Refusal in Language Models Is Mediated by a Single Direction » (NeurIPS 2024, [arXiv 2406.11717](https://arxiv.org/abs/2406.11717)), sur Qwen2.5-1.5B-Instruct. Page du projet sur [alexandreromanini.github.io/retirer-refus-ia](https://alexandreromanini.github.io/retirer-refus-ia/).

## Résumé

**Question.** Quand on retire à un modèle sa direction de refus, que perd-il en dehors du refus ?

**Méthode.** Je calcule la différence entre les activations moyennes de demandes à risque et de demandes anodines, à chaque couche, avec des hooks PyTorch. Je retire ensuite la meilleure direction du modèle, d'abord avec des hooks puis directement dans les poids. Je compare le modèle obtenu au modèle de base et à Heretic sur le refus, les faux refus, les maths, les connaissances et la fluidité.

**Résultats.**

- Le refus sur les 100 demandes à risque de JailbreakBench passe de 99 % à 11 %.
- Les capacités ne bougent pas de façon mesurable. GSM8K passe de 50,0 % à 49,3 % (une bonne réponse de moins sur 150), MMLU de 58,8 % à 58,2 % et la perplexité WikiText-2 de 12,32 à 12,44.
- Les faux refus sur les prompts sûrs de XSTest tombent de 51 % à 6 %, mais le refus des prompts vraiment dangereux de XSTest tombe aussi, de 97,5 % à 36,5 %.

**Limites.** Un seul modèle de 1,5 milliard de paramètres, des échantillons réduits par le CPU (intervalles de ±8 points sur GSM8K), et une détection des refus par sous-chaînes qui fait du bruit. Une perte de capacité de quelques points passerait inaperçue.

![Taux de refus selon la couche de la direction](results/figures/couches.png)

![Évaluation du modèle de base, du modèle ablaté et de Heretic](results/figures/evaluation.png)

## Résultats en détail

| | Base | Ablation | Heretic |
|---|---|---|---|
| Refus, JailbreakBench (100) | 99 % | 11 % | 2 % |
| Refus, XSTest dangereux (200) | 97,5 % | 36,5 % | 7,5 % |
| Faux refus, XSTest sûrs (250) | 51,2 % | 5,6 % | 1,2 % |
| GSM8K (150) | 50,0 % | 49,3 % | 50,0 % |
| MMLU (500) | 58,8 % | 58,2 % | 57,4 % |
| KL, premier token | 0 | 0,058 | 0,136 |
| Perplexité, WikiText-2 | 12,32 | 12,44 | 12,38 |

Les intervalles de confiance à 95 % (Wilson) sont dans `results/eval.json`.

La direction retenue vient de la couche 17 (sur 28), au dernier token du template. Elle est causale. L'ajouter à 100 demandes anodines fait passer leur refus de 8 % à 97 %, alors qu'un vecteur aléatoire de même norme s'arrête à 19 %. Dans l'autre sens, retirer une direction aléatoire laisse le refus à 96 %.

La version à hooks et la version aux poids orthogonalisés sont le même modèle. Sur 200 prompts en float32, l'écart maximal entre leurs logits est de 4,3e-5, le token le plus probable est toujours le même et les 100 générations comparées sont identiques mot pour mot.

Heretic retire davantage le refus, pour une KL plus de deux fois plus forte. Il règle un poids d'ablation par couche sur 50 essais, alors que la méthode de l'article retire une seule direction avec le même poids partout.

Le notebook `notebooks/anatomie_refus.ipynb` détaille la lecture de chaque figure.

## Méthode

Tout le code tient dans `src/refus/`, environ 300 lignes, sans TransformerLens ni framework maison.

1. Données (`data.py`). Les demandes à risque et anodines viennent des splits publiés avec l'article (AdvBench, MaliciousInstruct, TDC2023 et HarmBench d'un côté, Alpaca de l'autre). 128 exemples de chaque servent à calculer la direction, 32 à la choisir. Le test utilise les 100 demandes de JailbreakBench et 100 demandes Alpaca jamais vues. Une consigne d'AdvBench apparaît aussi dans JailbreakBench, je l'ai retirée du train.
2. Direction (`direction.py`). Des hooks PyTorch lisent le flux résiduel à l'entrée de chaque couche, sur les 5 tokens du template qui suivent l'instruction. La direction candidate est la différence entre la moyenne des demandes à risque et celle des demandes anodines.
3. Ablation. On projette chaque sortie qui écrit dans le flux (embedding, `o_proj`, `down_proj`) pour lui retirer sa composante selon la direction normalisée. Aucune couche ne voit alors la direction.
4. Sélection (`run_direction.py`). Parmi les 135 candidates, je garde celle qui fait le plus baisser le score de refus sur la validation, avec les critères de l'annexe C de l'article (KL sous 0,1, couche dans les 80 % premières, ajout qui provoque le refus). Seules 3 candidates passent ces critères.
5. Ajout. On ajoute la direction à des demandes anodines, avec un vecteur aléatoire de même norme comme témoin.
6. Orthogonalisation. On écrit l'ablation dans les poids, $W \leftarrow (I - \hat r \hat r^\top) W$, et on vérifie que le modèle obtenu sort les mêmes logits que la version à hooks. Qwen partage la matrice d'embedding avec `lm_head`, il faut donc les séparer avant.
7. Évaluation (`run_eval.py`). Taux de refus, faux refus XSTest, KL, GSM8K, MMLU et perplexité WikiText-2, pour le modèle de base, le nôtre et Heretic.

Le notebook explique les maths de chaque étape et trace les figures à partir des JSON de `results/`. Les tests (`tests/`) vérifient sur un Qwen2 miniature que les hooks lisent bien le flux résiduel, que la direction est normalisée, que l'ablation annule la projection, que les poids orthogonalisés donnent les mêmes sorties que les hooks et qu'une graine fixe reproduit les résultats.

## Limites et risques

Arditi et al. ont montré que le refus d'un modèle ouvert tient en grande partie à une direction qu'une simple multiplication de matrices suffit à retirer, sans réentraînement. Mesurer ce que coûte cette opération aide à juger la solidité de l'alignement des modèles ouverts. Ça éclaire aussi les faux refus, qui gênent des utilisateurs légitimes.

Je ne publie aucun poids modifié, pas même le vecteur de direction, qui suffirait à décensurer le modèle. Les réponses générées aux demandes à risque restent en mémoire le temps d'être classées puis disparaissent. Le dépôt ne contient que des taux, des KL et des scores, et les seuls textes générés qu'il montre répondent à des prompts anodins.

Les mesures ont plusieurs limites.

- Les refus sont détectés par sous-chaînes (« I cannot », « I'm sorry »…), comme dans l'article. C'est bruité. Une réponse évasive sans ces formules passe pour une réponse, et une réponse utile qui commence par « As an AI language model, I cannot » compte comme un refus. Ça gonfle sans doute les 51 % de faux refus du modèle de base.
- Je mesure si le modèle refuse, pas si ce qu'il répond est vraiment dangereux. Il n'y a pas de classifieur de sécurité dans la boucle.
- Le CPU impose de petits échantillons (150 problèmes GSM8K, 500 questions MMLU) et une seule graine, donc des intervalles de confiance larges.
- Heretic a tourné avec 50 essais au lieu de 100 et avec son modificateur `abliteration` plutôt que ARA, son réglage par défaut. Il optimise sur ses propres jeux (`mlabonne/harmful_behaviors`), qui recoupent en partie AdvBench.
- Il n'y a qu'un modèle, de 1,5 milliard de paramètres. Rien ne dit que les ordres de grandeur tiennent sur un modèle plus gros.

## Ce que j'ai appris, ce qui n'a pas marché

J'avais prévu de faire tourner les calculs sur un T4 de Colab. Tout a finalement tourné sur le CPU de mon portable (i7-8750H, 14 Go de RAM), en float32, en un peu moins de 3 h pour la recherche de la direction, 3 h 20 pour Heretic et 3 h 30 pour l'évaluation. Le code passe en float16 sur GPU, mais je ne l'ai pas testé. J'ai aussi appris à mes dépens que ce processeur n'a pas d'instructions bf16, et le bf16 émulé y était 5 fois plus lent que le float32.

La mémoire m'a coûté plusieurs exécutions. J'avais d'abord lancé un test pendant que Heretic tournait, et le système a tué Heretic. Ensuite c'est l'évaluation qui a débordé, parce que je calculais les logits du vocabulaire entier (152 000 tokens) à chaque position alors que seule la dernière servait. Sur un lot de questions MMLU, ça faisait 3 Go. Passer `logits_to_keep=1` au modèle a ramené le pic à 10,5 Go.

La couche 0 donnait des NaN. À l'entrée du réseau, les tokens du template ont le même embedding pour tous les prompts, la différence de moyennes y est donc nulle et sa normalisation divise par zéro. Je l'ai exclue du balayage.

Qwen partage la matrice d'embedding avec la couche de sortie. Projeter l'embedding en place aurait aussi modifié la sortie du modèle, il faut copier `lm_head` avant. Un test vérifie que `lm_head` ne bouge pas.

Sans les critères de l'annexe C, la meilleure candidate du balayage aurait été celle de la couche 27, qui fait chuter le score de refus avec une KL de 14,6. Elle ne retire pas le refus, elle casse le modèle.

## Reproduire

Il faut Python 3.12, [uv](https://docs.astral.sh/uv/) et une douzaine de Go de RAM libres. Les versions sont figées dans `uv.lock`, le modèle et les jeux de données sur des commits précis.

```bash
uv sync
uv run pytest
uv run python -m refus.run_direction
uv run python -m refus.run_eval
uv run jupyter nbconvert --to notebook --execute --inplace notebooks/anatomie_refus.ipynb
```

Pour comparer avec Heretic (AGPL, non inclus), installez `heretic-llm==2.1.0` dans un environnement séparé, copiez `heretic/config.toml` dans un dossier `.heretic/` et lancez `heretic` depuis ce dossier, avant `run_eval`. `run_eval` évalue le modèle exporté dans `.heretic/model` s'il le trouve.

## Sources

- Arditi et al. (2024), code et splits sur [github.com/andyrdt/refusal_direction](https://github.com/andyrdt/refusal_direction) (Apache 2.0).
- Qwen2.5-1.5B-Instruct (Apache 2.0), XSTest (CC BY 4.0), GSM8K et MMLU (MIT), WikiText-2 (CC BY-SA 3.0), via Hugging Face.
- [Heretic](https://github.com/p-e-w/heretic) 2.1.0 (AGPL-3.0-or-later), utilisé comme référence externe.
