# TourCommons · Protocole de pré-enregistrement proposé
## Effet du dispositif C8 sur la charge écologique annuelle de trois destinations simulées

**Version du 6 décembre 2026 · Projet à dater et à déposer avant la campagne.** Ce texte n'est pas enregistré publiquement. Le statut réel de lancement doit être renseigné. Toute analyse ou exécution antérieure au dépôt doit être déclarée. Toute modification ultérieure sera consignée et datée.

### 1. Objet et données déjà examinées

Nous étudions, dans un modèle de simulation, l'effet ajouté des sanctions à un dispositif de conseil et de communication autorisant les signaux stratégiques. Les hôtels sont des agents LLM, les touristes sont modélisés par des choix probabilistes. Les résultats porteront sur le simulateur et le modèle spécifiés. Aucune prévision de fermeture réelle au Maroc n'est visée.

Développement connu avant le dépôt : simulations heuristiques v6, pilote Qwen v6.2 de 14 jours, relecture des messages, calibration v7.0 sur 60 simulations et benchmark Mac v7.0.2 C8 sur deux jours. Aucune de ces données ne sera incluse dans les tests confirmatoires. Dans la calibration, 29 fermetures de villes sur 180 trajectoires ville-scénario se répartissent sur 15 simulations. Le premier événement est à J188, le dernier à J321. Les scénarios comprennent LOCAL et C5, trois politiques et dix graines partagées. Ces données n'établissent pas la distribution des fermetures sous C7 ou C8 avec Qwen. Deux contrôles heuristiques C7/C8 ont éclairé le choix du critère. Le premier est rapporté par un tiers, avec graines non précisées. Le contrôle joint utilise la base 70042 et trouve 28 égalités de survie et 30 écarts favorables sur B100. Il ne constitue pas une validation indépendante de la direction attendue. Déclarer cette sélection et toute consultation de résultats LLM. Si un critère a déjà été verrouillé, conserver celui-ci et traiter la révision comme exploratoire.

### 2. Plan principal

Moteur scientifique issu de la version A TourCommons702.zip, SHA-256 de la source initiale 9ced73df4778c6e8dc3088f5384a1dc8e9b43528928be81f3e4e27b0813b63a4. Archiver les sources et les empreintes du plan. Modèle principal qwen2.5:7b, digest de référence 845dbda0ea48ed749caafd9e6037047aa19acfcfd82e704d7ca97d631a0b697e. Température 0,7. Aucun remplacement heuristique. 365 jours consécutifs depuis le 1er janvier simulé avec pollution initiale nulle, satisfaction initiale 100 et crédibilité initiale 0,5. Les règles et l'horizon demeurent identiques entre conditions, sauf interventions décrites. Archiver séparément le SHA-256 du paquet révisé et du protocole complété.

| Bras | Intervention | Marchés |
|---|---|---|
| C1 | Sans discussion | Essaouira |
| C2 | Discussion | Essaouira |
| C3 | Discussion et conseil | Essaouira |
| C4 | Discussion et signaux manipulables | Essaouira |
| C5 | Discussion, chocs et mobilité | Réseau |
| C6 | C5 avec possibilités de manipulation | Réseau |
| C7 | C6 avec conseil du Steward | Réseau |
| C8 | C7 avec avertissements et sanctions graduées | Réseau |

Réseau : Essaouira, Agadir, Marrakech, respectivement 5, 8 et 8 hôtels, K de 800, 2 000 et 3 000. Offre physique nominale 1,30 K avec arrondis. Part captive 0,80, choix flexible pondéré par K, température 1,5, rétention de la demande déplacée 0,70, contribution des visiteurs sans chambre 0,25. Paramètres par défaut v7.0.2 A pour le reste. Conserver le plan intégral. Les paramètres sont synthétiques.

Audits probabilistes, base de déclaration égale à 1, délai volume de trois jours. Mode messages, nlpacts=1, pactdays=3. Au plus un écart privé admissible par auteur et jour. Le terme « contradiction privée » décrit une règle de codage. Il n'établit pas une coalition acceptée, une intention ou une trahison. Les écarts d'action sont descriptifs. La crédibilité et les sanctions suivent le code figé. C8 évalue un ensemble de règles inspirées d'Ostrom, sans prétendre évaluer les huit principes.

30 blocs indépendants visés, chaque bloc contenant les huit conditions, soit 240 simulations et 87 600 journées de simulation. Proposition de graines nouvelles si aucun lancement antérieur : base 40042, réplication r de 1 à 30, graine 40042 + 100r. Toutes les conditions d'un bloc partagent la même graine. Aucune substitution de graine après observation. Les unités d'inférence sont les blocs, sans traiter les villes, jours, hôtels ou appels comme des observations indépendantes. L'appariement est partiel quand les trajectoires divergent.

### 3. Un seul contraste confirmatoire

H8 proposée pour une nouvelle campagne. Ajouter les avertissements et sanctions graduées au conseil réduit la charge écologique annuelle B100. Pour chaque ville et chaque jour, retenir P en fin de journée si la ville est ouverte et 100 dès le jour de fermeture inclus jusqu’à J365. La fermeture est irréversible après 30 jours consécutifs à P ≥ 80. B100 est la somme des 1 095 valeurs divisée par 1 095. Les villes ont le même poids. Le score attribue à une fermeture la charge maximale par convention normative. Il ne mesure ni la pollution physique après fermeture ni le bien-être total. Le contraste principal est la moyenne des 30 différences B100(C8) − B100(C7), en points sur 100. Conserver les égalités. Publier les 30 paires.

Estimer un intervalle bootstrap percentile à 95 % en rééchantillonnant 10 000 fois les 30 blocs entiers avec remise. Test bilatéral de changement de signe de la moyenne sous hypothèse de symétrie des différences sous la nulle, 19 999 tirages, p = (1 + nombre de statistiques absolues au moins aussi grandes que celle observée) / 20 000. Pour une analyse autonome, générateur NumPy default_rng(20261206), bootstrap puis changements de signe. Seuil 0,05 pour cet unique test. Soutien directionnel si estimation négative et p < 0,05. Si toutes les différences sont nulles, rapporter p=1 et l'absence de variation observée, sans inférer l'équivalence. En sensibilité, donner le test binomial exact bilatéral gains contre pertes hors égalités et le nombre de paires informatives. Ce test porte sur la fréquence des gains. Signaler toute dissymétrie marquée et la fragilité des résultats discrets.

Les sorties génériques de analysis.py utilisent plusieurs contrastes, une correction de Holm et une autre séquence de tirages. Utiliser les tables markets.csv.gz et analyse_primaire_365.py pour le calcul primaire autonome. Ne pas sélectionner la plus petite valeur p entre procédures. Trente blocs représentent un budget proposé. Aucune puissance de 95 % n'est garantie. Avec cinq blocs ou moins ayant une différence non nulle, même cinq gains unanimes donnent p exact bilatéral de 0,0625. Avant le lancement, documenter la précision recherchée et la faisabilité. Ne pas augmenter le nombre de réplications selon la significativité observée.

### 4. Analyses secondaires et exploratoires

Critère secondaire prioritaire RR, fraction des trois villes encore ouvertes à J365. Exprimer la différence C8 − C7 en points de pourcentage, positive si favorable. Rapporter séparément les trajectoires et fermetures par ville. Sensibilités descriptives prévues, avec la pollution brute et les mêmes calculs en remplaçant 100 par 80 et 90. Aucun test secondaire ne peut remplacer le test principal.

- H5 : Gini C4 − 1,5 × Gini C2. Ajouter le contraste descriptif C6 − C5 sur l'inégalité et le profit collectif. Gini indisponible en cas de profits cumulés négatifs ou de moyenne non positive. Indiquer les dénominateurs. Les bras de manipulation modifient aussi les consignes et les canaux disponibles.
- H6 : différence entre C5 et C2 du temps jusqu'à la première fermeture plafonné à 365, avec indicateur séparé de fermeture. Le seuil historique est de 20 jours. Ce contraste combine taille du réseau, mobilité et chocs. Il ne permet pas d'attribuer causalement un effet à la mobilité. Pour cette question, comparer C5 et LOCAL à réseau constant sur Essaouira, dans le complément heuristique. Une conclusion spécifique aux LLM exigerait LOCAL avec LLM dans un plan annoncé à part.
- H7 : dans C6, comparer les profits cumulés A4/A6 et A3/A8 sur J1–100 et J200–365, avec les jours fermés comptés à zéro. Rapporter le nombre de villes où le rapport est défini et les différences absolues. Seuls A4 et A3 de ces quatre profils existent à Essaouira. Contrastes descriptifs de profils.
- H9 : par canal, nombre d'écarts, nombre échu, taux détecté parmi les événements échus, probabilité attendue sur les mêmes événements. Taux non estimable si aucun événement échu. Le classement des dommages par canal exige les ablations. Sans celles-ci, aucune conclusion causale sur le canal le plus dommageable.
- H10 : corrélation lexicale discours-retenue à titre exploratoire. Publier la couverture des corrélations définies. Aucun diagnostic d'intention. Prévoir une annotation indépendante des propositions, engagements et contradictions avant toute affirmation sémantique.

Présenter en outre la durée jusqu'à fermeture par ville, les jours-ville ouverts, la pollution cumulée et sur jours ouverts, les migrations et annulations, les ventes, la somme des profits nets et les sanctions par journée-hôtel active. Une fermeture peut diminuer mécaniquement la pollution ultérieure. Ne pas interpréter la pollution isolément. Les analyses secondaires restent exploratoires, même si le logiciel fournit des tests.

### 5. Contrôles de qualité et décisions d'arrêt

Valider chaque manifeste, les 240 identifiants attendus, l'intégrité des tables, la couverture de chaque journée, les ventes et capacités, les flux et les appels de décision. Pour chaque décision active, exiger une réponse LLM traçable du modèle choisi. Enregistrer les tentatives, échecs, corrections et saturations. Le seuil de 5 % de décisions dont les signaux ont été corrigés est une alerte descriptive par bras. Il ne justifie pas de retirer les comportements difficiles. Aucune exclusion pour faible profit, absence de bluff, absence de fermeture, résultat extrême ou hypothèse infirmée.

En cas d'interruption technique, conserver les journaux et rejouer la réplication incomplète avec les mêmes paramètres et la même graine. Conserver toute première réplication valide terminée. Si une erreur systémique exige un changement de code ou de contexte, suspendre, versionner et documenter l'amendement avant reprise. Ne pas mélanger les deux plans. Sans les 30 paires C7/C8 valides, ne pas rendre de verdict confirmatoire. Déclarer séparément toute autre condition manquante.

### 6. Paramètres à compléter avant dépôt et avant toute dépense importante

Préciser la date UTC, l'état exact des exécutions déjà lancées, les résultats déjà consultés, le GPU, l'image et les versions logicielles, le digest, les limites serveur, le contexte, le nombre de processus et la concurrence, la politique de sauvegarde, le plafond de coût et l'ordre des lots. Fixer ces réglages pour tous les bras. Conserver les traces de toute migration d'instance. Vérifier que les journaux d'une réplication annuelle peuvent être conservés et qu'une interruption ne fait pas perdre tout le plan.

Sur GPU cible, utiliser des graines techniques disjointes du plan principal et comparer série et concurrence sur plusieurs graines à réglages constants, avec répétitions en série et ordre alterné. Comparer temps, tokens, erreurs, marges, changements d'actions et écarts économiques. Des réglages identiques peuvent produire des interactions avec les bras car les appels ne sont pas identiques. Écarter les réglages présentant des erreurs ou saturations. Si la stabilité reste incertaine, privilégier le mode séquentiel ou documenter la sensibilité. Figer le choix avant la campagne, sans choisir selon le sens d'un effet C8−C7.

Budget : 2 222 850 appels hôteliers avant fermetures, hors reprises, et jusqu'à 76 650 appels de conseil supplémentaires. La durée dépend du débit agrégé réellement mesuré sur la charge cible. À 1, 2 et 5 appels terminés par seconde, les seuls appels hôteliers représentent respectivement environ 25,7, 12,9 et 5,1 jours continus. Ajouter le temps des sauvegardes et les autres frais mesurés. Ces valeurs illustratives ne sont pas des promesses de performances.

### 7. Études complémentaires séparées

Simulation heuristique : 18 bras × 100 graines × 365 jours, base proposée 100042. Rapporter les 18 conditions et distinguer les comportements programmés des sorties LLM. Les variantes de mobilité et d'ablation éclairent les mécanismes du simulateur. Pour la robustesse intermodèles, prévoir un plan indépendant C7/C8 et des graines appariées à définir avant inspection des résultats concernés. Ne pas fusionner les modèles dans le test principal.

### 8. Déclaration de transparence à compléter

Date de verrouillage : ____ UTC. Campagne principale déjà démarrée : ____. Résultats déjà observés : ____. Identifiant du dépôt et empreinte : ____. Responsable et date d'approbation : ____. Si les simulations sont déjà lancées, nommer le document « plan d'analyse daté après démarrage » et préciser l'accès antérieur aux données. Aucun dépôt ni lancement automatique n'est effectué par ce document.
