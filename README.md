# SmartNet Diagnostic

Système intelligent de surveillance, d'analyse et de diagnostic des performances réseau,
par Machine Learning. Projet de portfolio (cybersécurité et data science).

## Problématique

Comment exploiter l'analyse de données et le Machine Learning pour surveiller un réseau,
détecter automatiquement les anomalies et identifier la cause probable d'un dysfonctionnement ?

## Architecture

    collector (ping) -> MySQL -> dataset étiqueté -> modèles ML -> tableau de bord Streamlit

- collector/ : mesure toutes les 10 s la latence, le jitter, la perte de paquets et la disponibilité de 3 cibles
- bench/ : banc d'essai de pannes simulées avec tc netem (latence élevée, perte de paquets, congestion, indisponibilité), journalisées dans une table
- src/ : étiquetage automatique, comparaison des modèles, entraînement final
- app/ : tableau de bord (graphiques dynamiques, diagnostic, alertes, export Excel)

## Données

Environ 3 h de collecte sur une VM de test, 34 pannes valides, 2 773 mesures étiquetées.
Les mesures à cheval sur une panne ou prises pendant une veille de la VM sont écartées.

## Méthode

- Diagnostic (supervisé) : régression logistique, KNN, Random Forest, Gradient Boosting
- Détection d'anomalies (non supervisée, entraînée sur le trafic normal) : One-Class SVM, Isolation Forest, Local Outlier Factor
- Validation par groupes : un épisode de panne n'est jamais à la fois dans l'entraînement et le test
- Latences normalisées par cible (références calculées sur l'entraînement uniquement, avec un plancher pour éviter d'amplifier le bruit)

## Résultats

Diagnostic des 5 états (validation croisée par épisodes) :

| Modèle | Accuracy | F1 macro |
|---|---|---|
| Random Forest | 0,969 | 0,956 |
| Gradient Boosting | 0,964 | 0,947 |
| KNN | 0,963 | 0,943 |
| Régression logistique | 0,928 | 0,879 |

Détection d'anomalies (ROC-AUC moyen par pli) : Isolation Forest 0,967, One-Class SVM 0,965, LOF 0,953.

![Matrice de confusion](reports/confusion_matrix.png)

## Limites

- Jeu de données petit et pannes simulées sur une seule VM : les résultats montrent que la méthode fonctionne, pas qu'elle généralise à un réseau réel
- Le trafic dit normal contient des anomalies naturelles, ce qui limite la précision de la détection
- Les pannes sont brutales et aléatoires : la prédiction à l'avance n'est pas évaluée ici

## Lancer

    python -m venv venv && source venv/bin/activate
    pip install -r requirements.txt
    streamlit run app/app.py

Le mode Démo utilise data/dataset.csv. Le mode MySQL demande un fichier .env (DB_HOST, DB_USER, DB_PASSWORD, DB_NAME), jamais publié.
