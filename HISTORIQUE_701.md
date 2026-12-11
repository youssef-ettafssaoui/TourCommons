# TourCommons 7.0.1 — vérification avant campagne

Le fichier HISTORIQUE_70.md décrit la version reçue. Les règles ci-dessous prévalent pour cette variante. Les anciens résultats restent séparés. Conserver les dossiers d'origine.

## Test Mac

Depuis le dossier décompressé dans l'environnement tourcommons6, lancer

    python -m pytest -q tests
    caffeinate -i python compare_mac.py check701
    zip -r check701.zip check701

Le script exécute C8 sur deux jours avec une réplication et un seul processus, successivement à 1, 2 et 4 appels simultanés autorisés. La première exécution peut subir le chargement du modèle. Précharger Qwen avant le test si possible. Relancer la même commande reprend les dossiers terminés sans les chronométrer à nouveau. Pour une nouvelle mesure utiliser un nouveau nom. Le test est exploratoire. Pour une estimation robuste, répéter et alterner l'ordre des conditions, en tenant compte du nombre de tokens et des appels réels. Le plafond de concurrence ne garantit pas le parallélisme côté serveur.

Le rapport comparison.csv compare les durées par réplication, la proportion d'actions numériques modifiées par rapport à la série, les tentatives et les tokens. mean_inflight mesure le chevauchement, pas le gain. runtime.json est une mesure locale hors export et hors empreintes scientifiques. Le nombre de processus est désormais verrouillé pour les plans LLM. Les simulations heuristiques conservent la possibilité de changer de nombre de processus.

## Modifications scientifiques à examiner

- Le système conserve les écarts à des propositions dans candidate_gaps et gap_details, sans pénalité automatique par défaut. Une proposition ne démontre pas l'acceptation. Les champs historiques betray_action et betray_message ne comptent que les audits institutionnels. --coalition-penalties réactive cette règle expérimentale. --nlpacts 0 exclut les propositions libres du calcul des écarts. Les messages et propositions restent disponibles pour annotation. Aucune reconstruction automatique d'un contrat accepté.
- --signal-basis declared (défaut) mesure la distance du multiplicateur à 1 conformément aux consignes des agents. --signal-basis realised reprend le calcul 7.0, distance au rapport entre demande réalisée et prévue. Les deux conventions répondent à des questions différentes.
- Les tirages d'audit dépendent de l'hôtel, du jour, du type et du rang dans ce type au sein de l'hôtel-jour. Une insertion sans rapport ne décale plus toutes les probabilités tirées. Les taux observés et les probabilités moyennes portent sur les mêmes événements échus. Les événements futurs sont censurés.
- La probabilité de détection reste une hypothèse du simulateur. Le plafond environnemental, la demande captive et la capacité hôtelière sont des paramètres de scénario. Les résultats n'établissent ni causalité empirique, ni validité externe pour le Maroc.

## Vérification

verification/calibration70.csv contient les 60 trajectoires de 365 jours de la version reçue, réparties sur 180 lignes ville-trajectoire. verification/ecarts62.csv contient les 141 candidats détectés en reclassant les messages de la version 6.2 avec les règles de la 7.0. Ces messages synthétiques peuvent inclure des propositions privées. Pour reproduire, décompresser pilot62.zip dans ce répertoire et lancer python replay62.py. Le script suppose les douze dossiers d'origine.

Pour publier une prévalence de trahison, documenter proposition, réception, acceptation explicite, période, exécution et éventuelle divulgation. Prévoir une double annotation humaine en aveugle incluant des négatifs. Les 159 propositions structurées et 239 libres ne sont pas nécessairement disjointes. Le classement ne change pas rétroactivement les décisions de 6.2.

Les tests de la variante incluent des réponses simulées. Le comportement réel d'Ollama doit être mesuré sur le Mac. Ne pas lancer le plan annuel sur cette seule base.
