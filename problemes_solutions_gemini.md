# Problèmes Identifiés & Solutions Proposées — Construction Site Monitoring

> **Document synthétique** : liste de tous les problèmes détectés dans le projet avec une solution concrète pour chacun, suivie d'une analyse dédiée aux fichiers `pipeline.py` / `pipeline_backup.py` et de leur impact réel sur l'avancement et la qualité des prédictions.  
> *(Aucune modification effectuée sur le code source.)*

---

## 1. Zoom spécial : `pipeline_backup.py` (617 L) et `pipeline.py` (832 L)

Il y a deux fichiers distincts dans `app/services/` :

| Fichier | Lignes | Statut | Impact sur les prédictions | Impact sur l'avancement du projet |
|---|---|---|---|---|
| `app/services/pipeline_backup.py` | **617 L** | **Code mort** (jamais importé) | **Aucun (0 %)** — il n'est jamais exécuté. | **Négatif** : crée de la confusion, du bruit dans les recherches et risque d'éditer le mauvais fichier. |
| `app/services/pipeline.py` | **832 L** | **Actif** (cœur du projet) | **Indirect** (voir ci-dessous). | **Fortement négatif** : fichier monolithique ("God module") difficile à faire évoluer et tester. |

### Est-ce que la taille de `pipeline.py` dégrade directement la qualité des prédictions ?
**Non directement, mais oui indirectement :**
1. **La taille du fichier ne change pas les calculs de YOLO.** Les vrais responsables des erreurs de prédiction observées (`cow`, `boat`, `airplane`, `fire hydrant` dans `construction.db`) sont :
   - les **poids COCO généralistes** (non fine-tunés sur le BTP),
   - le **saut de frames** (`frame_skip=2`),
   - l'assignation de zone par le **centre de la bounding box** (au lieu de la base/pieds ou de l'IoU),
   - la vitesse exprimée en **px/s** sans calibration caméra (perspectives faussées).
2. **En revanche, le couplage fort dans `pipeline.py` nuit indirectement aux résultats et à la vélocité :**
   - **Mélange de 6 responsabilités** dans un seul fichier (lecture/écriture OpenCV, inférence YOLO, dessin d'annotations, logique métier zones/événements, batching SQLAlchemy, orchestration VLM/LLM).
   - **Incohérence interne dans `_process_video`** : `worker_count` / `machinery_count` comptent les détections **brutes** (`_find_zone(item)`), tandis que `moving_*` et `ZoneActivityMonitor` utilisent les pistes **confirmées et lissées** (`stable_zone`).
   - **Frein à l'expérimentation ML** : impossible de tester facilement un nouveau filtre de classes, une meilleure association ROI ou un autre tracker sans risquer de casser la persistance DB ou le `VideoWriter`.
   - **Boucle synchrone bloquante** : l'encodage `mp4v` et les commits DB ralentissent la boucle (surtout en 4K : `5,5 FPS`), ce qui oblige à garder `frame_skip=2` et réduit la finesse du tracking.

### Solution recommandée : supprimer le backup et découper `pipeline.py`
1. **Supprimer** `app/services/pipeline_backup.py` (Git conserve l'historique).
2. **Découper `pipeline.py`** en 5 modules courts (~100–150 lignes chacun) :
   - `app/services/video_io.py` : lecture vidéo, redimensionnement optionnel (max 1080p), encodage annoté.
   - `app/services/annotation.py` : `_draw_zones`, `_draw_detections`, gestion des crops zone/objet.
   - `app/services/zone_analytics.py` : association détection ↔ zone (base bbox / IoU), compteurs unifiés (sur pistes confirmées), génération d'événements.
   - `app/services/persistence.py` : persistance SQLAlchemy par lots (`VideoFrame`, `Detection`, `TrackedObject`, `TrackObservation`, `ActivityAnalysis`, `VLMAnalysis`, `MonitoringReport`).
   - `app/services/pipeline.py` *(allégé à ~150 L)* : simple orchestrateur haut niveau qui enchaîne les étapes.

---

## 2. Catalogue des problèmes & solutions (par priorité)

### A. Priorité Critique (Bugs, Qualité IA & Fiabilité)

| # | Problème | Fichier(s) | Impact | Solution proposée |
|---|---|---|---|---|
| **1** | **Faux positifs & classes BTP manquantes** (`cow`, `boat`, `airplane` détectés) | `app/config.py`, `models/` | Prédictions peu fiables sur chantier réel ; engins (pelle, grue) et EPI non reconnus. | Fine-tuner YOLO sur un dataset chantier annoté via `scripts/train_yolo.py`, placer les poids dans `models/`, filtrer les classes non pertinentes (liste blanche). |
| **2** | **Jobs bloqués en `PROCESSING` après redémarrage** (runs `#7`, `#10` dans `construction.db`) | `app/routers/analysis.py`, `app/services/pipeline.py` | Pertes d'analyses silencieuses ; `BackgroundTasks` n'est pas persistant et `_analysis_lock` ne protège qu'un seul processus. | Remplacer `BackgroundTasks` par **Celery / RQ + Redis**, et ajouter au démarrage une tâche qui marque en `FAILED` (ou relance) les jobs bloqués en `PROCESSING`. |
| **3** | **CORS bloque `PUT /api/v1/zones/{zone_id}`** | `app/main.py` (L23) | Impossible de modifier une zone depuis un frontend navigateur (erreur CORS). | Ajouter `"PUT"` (et `"DELETE"` si ajouté plus tard) dans `allow_methods`, et restreindre `allow_origins` via une variable `.env` en production. |
| **4** | **Nom de modèle Gemini non standard** (`gemini-3.8-flash`) | `app/config.py`, `.env.example`, `docker-compose.yml` | Si une clé Gemini est activée, l'appel API risque d'échouer (`vlm_analyses.status = "error"`). | Remplacer par un identifiant de modèle Gemini valide et supporté par `google-genai` (ex. `gemini-2.5-flash`) et le vérifier au démarrage/test. |
| **5** | **Absence totale d'authentification & secrets par défaut** | `app/main.py`, `docker-compose.yml` | API ouverte à tous ; mot de passe Postgres en dur (`change_this_password`). | Ajouter une authentification **JWT / OAuth2** (ou API Key au minimum), du rate limiting, et injecter le mot de passe Postgres via `.env` / secrets. |

---

### B. Priorité Importante (Performance, Architecture & Précision)

| # | Problème | Fichier(s) | Impact | Solution proposée |
|---|---|---|---|---|
| **6** | **Goulot d'étranglement 4K sur CPU** (`5,5 FPS`, ~2,7× plus lent que le temps réel) | `app/services/pipeline.py`, `app/services/detector.py` | Traitement très lent sur vidéos 4K à cause du décodage/dessin/encodage `mp4v` sur CPU. | Activer un **GPU (CUDA / ONNX / TensorRT)** pour YOLO et redimensionner la vidéo annotée en sortie à **1080p max** (ou rendre l'export vidéo annoté optionnel). |
| **7** | **Incohérence compteurs bruts vs pistes confirmées** | `app/services/pipeline.py` (`_process_video`) | `worker_detections` compte les détections brutes alors que `moving_workers` et l'activité utilisent les pistes confirmées et lissées. | Unifier les compteurs de zone sur les **pistes confirmées** (ou nommer explicitement `raw_worker_detections` vs `confirmed_worker_detections`). |
| **8** | **Affectation de zone par le centre de la bbox uniquement** | `app/services/pipeline.py` (`_find_zone`) | Un ouvrier debout près du bord d'une zone peut être mal assigné à cause de la perspective. | Utiliser le **point bas-centre** `(cx, y2)` (position au sol / pieds) pour les personnes/engins, ou le taux de recouvrement (IoU) polygone/bbox. |
| **9** | **Vitesse en `px/s` non calibrée** | `app/services/tracking.py`, `app/services/activity.py` | Un objet loin de la caméra bouge moins en pixels qu'un objet proche → faux `INACTIVE` ou faux `ACTIVE`. | Introduire une **calibration homographique** par caméra (matrice 4 points → conversion en **m/s**), ou normaliser la vitesse par la hauteur de la bbox. |
| **10** | **Absence de pagination API** | `app/routers/analysis.py` (`/detections`, `/tracks`) | Retourne d'un coup 5 000+ objets JSON pour une vidéo de 24 s → lenteur réseau et surcharge RAM. | Ajouter `limit: int = 100` et `offset: int = 0` (avec `max <= 1000`) sur `/detections` et `/tracks`. |
| **11** | **Requêtes SQL inefficaces (N+1 et chargement complet)** | `app/routers/activity.py` (L31), `app/routers/reports.py` (L14) | `get_site_monitoring` fait 1 requête par zone ; `build_report_data` charge toutes les zones de tous les chantiers (`Zone.all()`). | Utiliser une sous-requête / `DISTINCT ON` (ou `GROUP BY`) dans `activity.py`, et filtrer `Zone.site_id == analysis.media.site_id` dans `reports.py`. |

---

### C. Priorité Moyenne (Maintenance, Cohérence & Complétude)

| # | Problème | Fichier(s) | Impact | Solution proposée |
|---|---|---|---|---|
| **12** | **Code mort `pipeline_backup.py` (617 L)** | `app/services/pipeline_backup.py` | Alourdit le dépôt et induit en erreur. | Supprimer le fichier. |
| **13** | **Incohérence de défaut `YOLO_MODEL`** | `app/config.py` vs `.env.example` / `docker-compose.yml` / `README.md` | `config.py` met `yolo26m.pt` alors que tout le reste annonce `yolo26n.pt`. | Aligner une seule valeur par défaut partout (ex. `yolo26n.pt` pour CPU / `yolo26m.pt` pour GPU). |
| **14** | **Documentation `INACTIVE` obsolète** | `docs/activity-classification.md` | Décrit encore l'ancienne règle v1 (absence d'objets) au lieu de l'hystérésis actuelle ($\le 4\text{ px/s}$ pendant 3 s). | Mettre à jour `docs/activity-classification.md` pour refléter `ZoneActivityMonitor`. |
| **15** | **Absence d'endpoints `DELETE`** | `app/routers/*.py` | Impossible de supprimer un chantier, une zone ou un média via l'API (les fichiers dans `storage/` s'accumulent). | Ajouter `DELETE` sur sites/zones/media/analyses avec suppression synchronisée des fichiers sur disque. |
| **16** | **Pas de détection d'obstruction caméra** | `app/services/activity.py`, `pipeline.py` | Une caméra masquée ou floue est classée `INACTIVE` par erreur. | Ajouter un contrôle qualité d'image OpenCV (variance Laplacienne pour le flou, histogramme/luminosité pour l'occultation) retournant `UNKNOWN` + alerte. |

---

## 3. Plan d'action rapide recommandé (dans l'ordre)

1. **Nettoyage immédiat (1–2 h) :** Supprimer `pipeline_backup.py`, corriger CORS (`PUT`), aligner `YOLO_MODEL` et `GEMINI_MODEL`, corriger les requêtes SQL dans `activity.py` / `reports.py`, ajouter la pagination.
2. **Refactorisation `pipeline.py` (0,5–1 jour) :** Découper en 5 modules (`video_io`, `annotation`, `zone_analytics`, `persistence`, `pipeline`) et unifier les compteurs sur les pistes confirmées.
3. **Qualité IA (2–5 jours) :** Fine-tuner YOLO sur dataset BTP, passer l'affectation de zone au point bas-centre `(cx, y2)`, activer le GPU et brider la vidéo annotée à 1080p.
4. **Passage en production (1–2 semaines) :** Celery + Redis, authentification JWT, endpoints `DELETE`, détection d'obstruction caméra et support RTSP.
