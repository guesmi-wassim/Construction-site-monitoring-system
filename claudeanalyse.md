# Analyse des problèmes et solutions — Construction Site Monitoring

> Document court : chaque problème trouvé dans le projet, avec une solution proposée.
> Aucun fichier de code n'a été modifié.

---

## 1. Le fichier « pipeline » : est-ce qu'il pose vraiment problème ?

Il y a **deux** fichiers pipeline dans `app/services/` :

| Fichier | Lignes | Utilisé ? | Effet sur les prédictions | Effet sur l'avancement |
|---|---|---|---|---|
| `pipeline_backup.py` | 617 | **Non** (importé nulle part) | **Aucun**, il ne s'exécute jamais | Négatif : sème la confusion, risque de modifier le mauvais fichier |
| `pipeline.py` | 832 | **Oui** (le cœur du projet) | **Indirect** | **Très négatif** : fichier qui fait tout, difficile à modifier et à tester |

### Verdict

- **Ton intuition est juste pour l'avancement du projet.** `pipeline.py` mélange 6 rôles différents :
  lecture/écriture vidéo OpenCV, appels YOLO, dessin des annotations et crops, logique zones/événements,
  écriture en base par lots, et appels Gemini/Groq. Chaque changement touche tout le fichier, donc on
  avance lentement et on casse facilement quelque chose.
- **Pour la qualité des prédictions, la taille n'est pas la cause directe.** Un fichier long ne change pas
  ce que YOLO détecte. Les vraies causes des mauvais résultats (ex. `cow`, `boat`, `airplane`,
  `fire hydrant` détectés sur des vidéos de chantier dans `construction.db`) sont :
  1. les poids **COCO génériques**, non entraînés sur des chantiers ;
  2. l'affectation à une zone via le **centre de la bbox** (et non les pieds/la base) ;
  3. une vitesse en **px/s non calibrée**, faussée par la perspective ;
  4. `frame_skip=2`, qui réduit la précision du tracking.
- **Mais le fichier monolithique nuit quand même aux résultats, indirectement :**
  - dans `_process_video`, `worker_count` / `machinery_count` comptent les **détections brutes**, alors que
    `moving_*` et `ZoneActivityMonitor` utilisent les **pistes confirmées et lissées** : les chiffres du
    rapport ne sont donc pas cohérents entre eux ;
  - l'encodage vidéo et les commits en base sont dans la même boucle que l'inférence, d'où 5,5 FPS en 4K ;
  - tester une meilleure règle de zone ou un autre tracker devient risqué : on peut casser la base ou le `VideoWriter`.

### Solution

1. **Supprimer `pipeline_backup.py`** (Git garde l'historique).
2. **Découper `pipeline.py`** en petits modules d'environ 100 à 150 lignes chacun :

| Nouveau module | Rôle |
|---|---|
| `video_io.py` | Lecture vidéo, redimensionnement (1080p max), écriture de la vidéo annotée |
| `annotation.py` | Dessin des zones/boîtes, crops zone et objet |
| `zone_analytics.py` | Association détection ↔ zone, compteurs unifiés, événements |
| `persistence.py` | Écriture en base par lots (frames, détections, pistes, observations, rapports) |
| `pipeline.py` | Orchestrateur seul (~150 lignes), qui appelle les modules ci-dessus |

Chaque module pourra alors être testé seul, et on pourra améliorer la partie ML sans toucher à la base ni à la vidéo.

---

## 2. Liste des problèmes et solutions

### 🔴 Critique

| # | Problème | Où | Solution |
|---|---|---|---|
| 1 | Faux positifs (`cow`, `boat`…) et aucune classe chantier (pelle, grue, casque, gilet) | `config.py`, `models/` | Entraîner YOLO sur un dataset chantier avec `scripts/train_yolo.py`, et ne garder qu'une liste blanche de classes utiles |
| 2 | Jobs bloqués en `PROCESSING` après un redémarrage (analyses `#7` et `#10`) | `routers/analysis.py`, `pipeline.py` | Remplacer `BackgroundTasks` par une vraie file (**Celery/RQ + Redis**) ; au démarrage, passer les jobs bloqués en `FAILED` ou les relancer |
| 3 | La config CORS bloque `PUT /zones/{id}` | `main.py` L24 | Ajouter `"PUT"` (et plus tard `"DELETE"`) dans `allow_methods` ; restreindre `allow_origins` via `.env` |
| 4 | Le nom de modèle Gemini `gemini-3.8-flash` doit être vérifié | `config.py`, `.env.example`, `docker-compose.yml` | Mettre un identifiant de modèle dont la disponibilité est confirmée, et le tester au démarrage |
| 5 | Pas d'authentification ; mot de passe Postgres en dur | `main.py`, `docker-compose.yml` | JWT/OAuth2 (au minimum une clé d'API), limitation du débit, mot de passe lu depuis `.env` |

### 🟠 Important

| # | Problème | Où | Solution |
|---|---|---|---|
| 6 | 4K très lent sur CPU (5,5 FPS, environ 2,7× plus lent que la durée de la vidéo) | `pipeline.py`, `detector.py` | GPU (CUDA/ONNX/TensorRT), vidéo annotée limitée à 1080p ou rendue optionnelle |
| 7 | Compteurs bruts et pistes confirmées mélangés | `pipeline.py` (`_process_video`) | Tout compter sur les pistes confirmées, ou séparer clairement `raw_*` et `confirmed_*` |
| 8 | Zone choisie selon le centre de la bbox | `pipeline.py` (`_find_zone`) | Utiliser le point bas-centre `(cx, y2)`, c'est-à-dire la position au sol, ou le recouvrement bbox/polygone |
| 9 | Vitesse en px/s faussée par la perspective | `tracking.py`, `activity.py` | Calibrer chaque caméra par homographie (vitesse en m/s), ou au moins diviser la vitesse par la hauteur de la bbox |
| 10 | `/detections` et `/tracks` renvoient tout d'un coup (plus de 5 000 lignes) | `routers/analysis.py` | Ajouter `limit` et `offset` (maximum 1000) |
| 11 | Requêtes N+1 et chargement de toutes les zones | `routers/activity.py` L31, `routers/reports.py` L14 | Une seule requête avec sous-requête `max(created_at)` par zone ; filtrer les zones par le `site_id` de l'analyse |

### 🟡 Moyen

| # | Problème | Où | Solution |
|---|---|---|---|
| 12 | Code mort `pipeline_backup.py` (617 lignes) | `app/services/` | Le supprimer |
| 13 | `YOLO_MODEL` vaut `yolo26m.pt` dans `config.py` mais `yolo26n.pt` ailleurs | `config.py`, `.env.example`, `docker-compose.yml`, `README.md` | Choisir une seule valeur par défaut, identique partout |
| 14 | La doc sur `INACTIVE` décrit encore l'ancienne règle | `docs/activity-classification.md` | Décrire l'hystérésis actuelle : ≤ 4 px/s pendant 3 s → `INACTIVE` |
| 15 | Aucun endpoint `DELETE` ; les fichiers s'accumulent dans `storage/` | `routers/*.py` | Ajouter `DELETE` pour sites, zones, médias et analyses, en supprimant aussi les fichiers sur disque |
| 16 | Une caméra masquée ou floue est classée `INACTIVE` | `activity.py`, `pipeline.py` | Contrôler la qualité de l'image (variance du Laplacien pour le flou, luminosité/histogramme) et renvoyer `UNKNOWN` avec une alerte |

---

## 3. Ordre d'action conseillé

1. **Nettoyage (1–2 h)** : supprimer `pipeline_backup.py`, corriger CORS, aligner `YOLO_MODEL` / `GEMINI_MODEL`, ajouter la pagination, corriger les requêtes SQL.
2. **Refactoring (½ à 1 jour)** : découper `pipeline.py` en 5 modules et unifier les compteurs.
3. **Qualité IA (2–5 jours)** : dataset chantier et fine-tuning, zone selon le point bas-centre, GPU, sortie en 1080p.
4. **Production (1–2 semaines)** : Celery + Redis, authentification, endpoints `DELETE`, détection d'obstruction, flux RTSP.
