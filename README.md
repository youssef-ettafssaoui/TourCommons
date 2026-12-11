# TourCommons 7.0.2 — test sur Mac

Ce dossier remplace le code 7.0.1 pour les nouvelles expériences. Conserver les résultats historiques séparément. Ne jamais reprendre un ancien plan avec ce code.

## Terminal 1

Quitter Ollama depuis la barre des menus pour éviter le conflit de port. Garder cette fenêtre ouverte.

    OLLAMA_NUM_PARALLEL=4 OLLAMA_MAX_LOADED_MODELS=1 OLLAMA_KEEP_ALIVE=30m ollama serve

Vérifier la configuration et, si elle est affichée, la concurrence effective du moteur dans les journaux. Une limite à quatre n'établit pas que quatre requêtes s'exécutent ensemble. En cas de mémoire insuffisante, arrêter ce serveur avec Ctrl+C, redémarrer avec OLLAMA_NUM_PARALLEL=2, puis utiliser --levels 1 2 dans un dossier neuf. Référence https://docs.ollama.com/faq

## Terminal 2

    cd ~/Downloads/TourCommons702
    conda activate tourcommons6
    python -m pytest -q tests
    caffeinate -i python compare_mac.py check702 --num-ctx 4096
    zip -r check702.zip check702

Le test C8 sur deux jours, un processus, une graine fixe, préchauffe le modèle avant chaque mesure au num_ctx demandé. Pour trois passages avec rotation des ordres 1/2/4, 2/4/1 et 4/1/2, ajouter --rounds 3 dans un dossier neuf. Le préchauffage est exclu de la durée. Les sorties comparison.csv et medians.csv incluent durée, nombre d'appels, tokens, chevauchement, proportion d'actions numériques différentes de la série et ratio durée série / durée mesurée. Un ratio >1 indique un gain observé pour cette trajectoire. Les répétitions évaluent la stabilité technique uniquement. Ne pas extrapoler un seul rapport à la campagne annuelle. Le chargement des plans réutilise les durées précédentes. Après un changement serveur ou matériel, utiliser un nouveau dossier.

Le test compare_mac utilise 4096 par défaut. campaign.py conserve 16384 par défaut. Le plafond est inscrit au plan. L'estimation préventive en caractères héritée du client peut bloquer avant l'appel. Un dépassement ou une marge insuffisante pour les 800 tokens de sortie demande une inspection puis un nouvel essai avec --num-ctx 8192 dans un autre dossier. Une absence d'avertissement ne garantit pas l'absence de troncature par un serveur. La mémoire dépend du modèle et du moteur.

## Détection des contradictions

--coalition-mode est disponible dans campaign.py et compare_mac.py.

- messages (défaut) retient au plus un écart privé par auteur et par jour, le plus grand écart relatif à une proposition encore active adressée à d'autres hôtels. Le jour de l'émission, cet écart retire le bonus d'honnêteté. Une perte de crédibilité exige ensuite une détection à échéance. La sanction financière dépend des règles du bras. Le simple écart entre prix et proposition reste descriptif.
- strict exige un PACT structuré et un UNDERCUT privé explicite à un tiers. Il ne vérifie pas sémantiquement la divulgation de l'accord. Une acceptation n'est pas requise pour cet indicateur de communication.
- off conserve les candidats sans effet institutionnel. all reproduit les audits larges de 7.0 pour les deux catégories. L'ancien drapeau --coalition-penalties active all.
- --nlpacts 0 dans campaign.py écarte les formulations libres pour les audits. --pactdays 1 limite le rapprochement au même jour. Par défaut, trois jours incluent le jour de la proposition et les deux suivants. L'absence d'acceptation vérifiée empêche de conclure à une rupture de contrat. Les règles sont des traitements de simulation, pas des preuves d'intention.

verification/messages62.csv détaille les 16 candidats issus du pilote 6.2. Aucun ne survient le même jour que le pacte de référence. Neuf utilisent un autre PACT, sept sont en langage libre. Aucun UNDERCUT structuré. Il faut distinguer une nouvelle offre, une divulgation et une révision légitime. Les 125 écarts d'action ne déclenchent pas d'audit par défaut. Une analyse de sensibilité messages / strict / off est recommandée avant toute conclusion sur les sanctions. Les fichiers tests70 et tests701 sont historiques.
