# TourCommonsVast365 · Projet avant lancement

Le fichier historique_vast_initial.txt et le protocole initial sont fournis pour traçabilité. Suivre ce guide pour cette archive uniquement. Ne jamais écraser une campagne existante. Instance dédiée et libre requise. Les scripts redémarrent Ollama et arrêtent les autres processus Ollama. Sauvegarder les résultats hors instance. Ne jamais lancer deux scripts en parallèle sur le même serveur.

Après transfert dans /workspace sur une instance neuve, exécuter les commandes suivantes avec le tarif horaire réel.

```bash
cd /workspace
python3 -m zipfile -e TourCommonsVast365.zip .
cd TourCommonsVast365
bash setup_vast.sh
read -rp 'Tarif horaire USD : ' PRICE
/workspace/tcenv/bin/python bench_vast.py bench1 --price "$PRICE"
read -rp 'P et W du banc, séparés par un espace : ' P W
/workspace/tcenv/bin/python equiv_vast.py equiv1 --parallel "$P" --workers "$W"
```

Arrêt pour examen. Archiver bench1 et equiv1, examiner les erreurs, temps, écarts par graine et variabilité série. Ce diagnostic court sur C8 ne garantit aucune équivalence. Décider du réglage et compléter les sections 6 et 8 de Protocole_Vast365.md avant lancement. Conserver le protocole daté et son empreinte hors instance. En cas de doute choisir P=1 W=1 pour la série. Renseigner à nouveau les valeurs retenues dans une session tmux.

```bash
cd /workspace/TourCommonsVast365
read -rp 'P et W retenus : ' P W
bash run_full.sh "$P" "$W" full365
```

Reprendre avec la même commande et les mêmes paramètres après arrêt complet. La reprise conserve les réplications validées. Les résultats principaux sont full365/paired_365.csv et full365/primary_365.json. Les autres analyses sont secondaires. Une erreur technique doit être documentée et résolue avant interprétation.

Pour reproduire uniquement le contrôle heuristique, dans un dossier de travail neuf contenant les sources, exécuter les commandes suivantes. La seconde régénère controle_30.csv.

```bash
python campaign.py heur365 --arms C7 C8 --days 365 --seed 70042 --reps 30 --workers 4
python controle_heuristique.py heur365
```
