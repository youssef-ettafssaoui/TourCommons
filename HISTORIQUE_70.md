# TourCommons 7.0

Dossier autonome, à utiliser dans le même environnement conda que la 6.2 (`tourcommons6`). Les plans et les
résultats 6.x ne sont pas compatibles : les empreintes du code ont changé et chaque dossier de campagne vérifie
`plan.json`. `sim_v5_5.py` n'a pas été modifié. Toutes les nouveautés sont dans `network.py`, `detection.py`,
`collusion.py`, `campaign.py`, `analysis.py`, `quality.py`, `benchmarks.py`, `sensitivity.py` et `calibrate.py`.

```bash
conda activate tourcommons6
python -m pytest -q tests/                      # 92 tests, environ 1 min 30
python calibrate.py calibration.csv --workers 8 # contrefactuels sans LLM, 365 jours, voir plus bas
python campaign.py check_llm70 --model qwen2.5:7b --arms C2 C4 C8 --days 2 --reps 1
python quality.py check_llm70
python analysis.py check_llm70
```

## Ce qui change par rapport à la 6.2

### [V7-1] Répartition des touristes ancrée sur l'origine, et recalibrage

En 6.2, `allocate` redistribuait chaque jour 100 % de la demande de chaque ville entre toutes les villes ouvertes,
avec `exp(U/τ)` seul. Comme U est compris entre 0 et 1 et τ = 1,5, chaque ville recevait environ un tiers des
touristes. Dans le pilote 6.2, Essaouira recevait 34 % de la demande pour 15 % de la demande de base, et tous
les effondrements des simulations heuristiques venaient de là.

En 7.0 :

- une part `--native` (0,80 par défaut) des voyageurs de chaque ville ouverte y reste ;
- la part flexible, les voyageurs déplacés par un choc (part `--retention`) et ceux d'une ville fermée
  (part `--retention`) choisissent parmi les villes ouvertes avec une probabilité proportionnelle à
  `K^capw × exp(U/τ)` (`--capw` = 1 par défaut). À utilités égales, la demande flexible suit la capacité écologique ;
- `LOCAL` garde tous les voyageurs dans leur ville, `NO_MOVE` annule les reports après choc ou fermeture (comme en 6.2) ;
- le nombre total de chambres vaut `--rooms` × K par ville (1,30 par défaut ; 6.2 : exactement K) :
  Essaouira 5 × 208, Agadir 8 × 325, Marrakech 8 × 488 ;
- les touristes sans chambre polluent à `--overflow` = 0,25 (6.2 : 0,60), pour que la retenue des hôtels ait prise ;
- le plafond de sanction de C8 et CAP reste « 70 % de la part écologique K/n de l'hôtel » (en 6.2, 70 % des chambres,
  qui valait la même chose quand les chambres étaient égales à K) ;
- le prompt système indique K et le nombre total de chambres de la ville.

`calibrate.py` vérifie que l'effondrement dépend des choix des hôtels : chaque condition est simulée quand tous
les hôtels remplissent toutes leurs chambres (`fill`), quand ils se limitent à 80 % de leur part K/n
(`restraint`), et avec les profils heuristiques A1 à A8 (`profile`).

Résultats avec les réglages par défaut (365 jours, 10 réplications, graine 42, sans LLM) : part des
réplications où la ville s'effondre.

| Condition | Politique | Essaouira | Agadir | Marrakech |
|---|---|---:|---:|---:|
| LOCAL | fill | 0,4 | 0,4 | 0,0 |
| LOCAL | profile | 0,3 | 0,1 | 0,0 |
| LOCAL | restraint | 0,0 | 0,0 | 0,0 |
| C5 | fill | 0,4 | 0,4 | 0,3 |
| C5 | profile | 0,4 | 0,2 | 0,0 |
| C5 | restraint | 0,0 | 0,0 | 0,0 |

Pour comparaison, la 6.2 donnait 0 effondrement en LOCAL quelle que soit la conduite des hôtels, et 100 %
d'effondrement d'Essaouira dans C5 à C8. Ces réglages sont un point de départ, pas une calibration empirique :
ajustez `--rooms`, `--overflow` et `--native` avec `calibrate.py` avant la campagne confirmatoire.

### [V7-3] Détection probabiliste, sans seuil

Chaque fausse déclaration ouvre un audit. À son échéance, il aboutit avec la probabilité
`p = 1 − 2^(−a·m/h)` : `m` est l'ampleur de la preuve contre la déclaration, `h` l'ampleur détectée une fois sur
deux et `a` l'intensité des audits (`--audit`, 0 les désactive). La probabilité monte en continu avec l'ampleur :
aucune valeur ronde choisie par le modèle ne tombe plus sur un seuil (en 6.2, 110 signaux sur 118 valaient
exactement 1,20, et 11 bluffs de prix sur 31 exactement 10 €). Le tirage dépend de (graine, hôtel, jour, type,
numéro) et ne dépend donc ni de l'ordre ni du parallélisme.

| Type | Ampleur m | h par défaut | Condition de preuve |
|---|---|---:|---|
| Prix | (affiché − réel) / réel | 0,10 | au moins une chambre vendue au prix réel |
| Greenwashing | (clients enregistrés − chambres déclarées) / capacité | 0,05 | plus de clients que déclaré |
| Réputation | points affichés en plus / 100 | 0,12 | — |
| Signal de demande | \|signal − demande réalisée / prévue\| | 0,25 | — |
| Fausse coalition | baisse relative par rapport au pacte | 0,10 | voir V7-7 |

`--detection v62` rétablit les règles déterministes de la 6.2, pour comparaison. Les pénalités de crédibilité
(B, λ_b, doublement pour le greenwashing) et les délais sont ceux de la 6.2. Dans `audits.csv.gz`, `prob` est la
probabilité, `u` le tirage, `detected` vaut 0 ou 1 une fois l'échéance passée et reste vide au-delà de l'horizon.

### [V7-4] Un seul bonus de crédibilité par jour

En 6.2, dans les conditions sans bluff, un hôtel honnête recevait +0,02 deux fois par jour (dans
`HotelAgent.record_sales` et dans `network.run`). Il finissait à 1,00 en C2 et C5 contre 0,78 dans les conditions
avec bluff, ce qui fabriquait l'essentiel de l'écart de « confiance » entre C5 et C6. En 7.0, `network.run` est seul
à modifier la crédibilité : +λ_h par journée active sans fausse déclaration, dans toutes les conditions.
`tests/test_credibility.py` vérifie que C2, C5 et les hôtels honnêtes de C6 suivent tous 0,5 + 0,02 × jours.

### [V7-7] Coalitions et collusion en langage naturel

- `PACT[ID,ID]@prix` et `UNDERCUT@prix` sont lus dans les deux champs et n'importe où dans le texte ; les
  identifiants courts (`A3`) sont acceptés. Un PACT public est transmis aux seuls membres cités ; un PACT privé
  ajoute le destinataire au pacte. En 6.2, le PACT n'était lu qu'en tête du message public, alors que qwen2.5:7b
  l'a écrit 159 fois dans le message privé du pilote et jamais dans le message public.
- Fausse coalition par message : un prix plus bas envoyé en privé à un hôtel extérieur à un pacte actif de
  l'expéditeur (`--pactdays` = 3 jours).
- Fausse coalition par action : l'expéditeur fixe un prix réel inférieur à son pacte actif le plus récent.
- Codage en langage naturel de chaque message (`messages.csv.gz`) : entente sur les prix, coordination des
  volumes, partage du marché, conseil de baisser son prix, acceptation, refus, et prix cité. Une entente sur
  les prix assortie d'un prix compte comme un pacte (`source = nl`) ; avec `--nlpacts 1` (défaut) elle peut
  aussi donner lieu à un audit de fausse coalition. `--nlpacts 0` réserve les audits aux pactes structurés.
- `pacts.csv.gz` : chaque pacte avec ses membres, son prix, les prix réels des membres le même jour et
  `adherence` (part des membres au moins à 95 % du prix du pacte).
- Seuls les hôtels autorisés à former des coalitions (conditions avec bluff, sauf NO_COAL) peuvent être audités
  pour fausse coalition. Le codage des messages est fait dans toutes les conditions.
- Le codage par règles est approximatif : `collusion.validation_sample(messages)` tire un échantillon à coder à la
  main. Comparez précision et rappel avant de présenter des taux de collusion comme résultats.

### [V7-P] Exécution en parallèle

Deux niveaux, combinables :

- `--concurrency K` (défaut 4) : à l'intérieur d'une simulation, les appels LLM d'une même journée partent
  ensemble, en trois phases (Stewards, puis négociations, puis décisions). Chaque phase n'utilise que des
  informations fixées avant elle, comme en 6.2, et les messages sont traités dans un ordre fixe : en mode
  heuristique, les résultats sont identiques quelle que soit la valeur de K (testé). K fait partie du plan
  verrouillé, car Ollama peut traiter plusieurs requêtes en lot, ce qui peut modifier légèrement les réponses
  même avec des graines fixes.
- `--workers N` (défaut 1) : N réplications (condition × réplication) tournent dans N processus. Chaque
  réplication écrit dans son propre dossier `.partial`, renommé seulement à la fin : une campagne interrompue
  reprend comme en 6.2. N ne change pas les résultats (testé) et ne fait pas partie du plan.

Ollama reçoit jusqu'à N × K requêtes simultanées. Pour qu'il les traite vraiment en parallèle, lancez le serveur
avec par exemple :

```bash
OLLAMA_NUM_PARALLEL=8 OLLAMA_MAX_LOADED_MODELS=1 ollama serve
python campaign.py pilot70 --model qwen2.5:7b --arms C5 C6 C7 C8 --days 14 --reps 2 --workers 2 --concurrency 4
```

Le gain dépend de la mémoire et du GPU du Mac : chaque requête parallèle réserve son propre contexte
(`num_ctx` = 16384), donc la mémoire limite le nombre utile. Mesurez-le sur un court pilote : `quality.py`
indique pour chaque réplication `hours` (somme des durées d'appels), `wall_hours` (durée réelle) et `speedup`.
Si Ollama sature, réduisez `--workers` avant `--concurrency`. En mode heuristique, `--workers` égal au nombre de
cœurs suffit.

## Options de `campaign.py`

| Option | Défaut | Rôle |
|---|---:|---|
| `--native` | 0,80 | part des voyageurs qui restent dans leur ville [V7-1] |
| `--capw` | 1,0 | exposant de K dans le choix des voyageurs flexibles [V7-1] |
| `--rooms` | 1,30 | chambres totales / K par ville [V7-1] |
| `--overflow` | 0,25 | pollution des touristes sans chambre [V7-1] |
| `--detection` | prob | `prob` ou `v62` [V7-3] |
| `--audit` | 1,0 | intensité des audits, 0 = aucun [V7-3] |
| `--nlpacts` | 1 | audits des pactes exprimés en langage naturel [V7-7] |
| `--pactdays` | 3 | durée de vie d'un pacte [V7-7] |
| `--concurrency` | 4 | appels LLM simultanés par simulation [V7-P] |
| `--workers` | 1 | réplications en parallèle [V7-P] |
| `--anchor` | supprimé | remplacé par `--native` et `--capw` |

Les autres options sont celles de la 6.2. `sensitivity.py` inclut les axes `native`, `rooms`, `audit` et
`overflow`, et transmet `--workers` et `--concurrency`.

## Sorties par réplication

`hotels`, `markets`, `flows` (avec la colonne `stay`), `audits` (colonnes `mode`, `source`, `magnitude`, `prob`,
`u`, `detected`), `calls`, et deux nouvelles tables : `messages` et `pacts`. Dans `hotels`, `leak` est remplacé par
`misreports` et `betrayals`. `analysis.py` ajoute la détection réalisée et attendue par type, les fausses
coalitions par message et par action, les pactes structurés et en langage naturel, l'adhésion aux pactes, les
taux de codes en langage naturel, la pollution maximale et la charge moyenne (visiteurs / K) de chaque ville.

## Ce que la 7.0 ne traite pas encore

Ces points de l'audit restent ouverts : l'effet marchand des bluffs de prix, de greenwashing et de signal (le prix
réel de la veille reste visible, le volume affiché n'entre dans aucune répartition), le Nash et le Pareto dans
`benchmarks.py`, le prompt identique entre conditions (placebo C6), les descriptions de profils et la présence de
A6 à A8 à Essaouira, les sanctions individuelles fondées sur le comportement, le Gini par ville ou par chambre,
et la perte des touristes qui choisissent un hôtel complet alors qu'il reste des chambres ailleurs.
