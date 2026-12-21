# Documentation Complète & Benchmarking — Construction Site Monitoring (CV & AI)

> **Analyse exhaustive du dépôt** (sans aucune modification du code source ni ajout d'autres fichiers).  
> **Contenu :** Inventaire complet des fichiers, architecture, schéma de base de données (12 tables), référence complète de l'API REST (22 endpoints), fonctionnement détaillé de tous les algorithmes (YOLO, ByteTrack, `TrackManager`, hystérésis d'activité, VLM Gemini, LLM Groq), couverture des tests, audit technique et **benchmarking** (mesures empiriques extraites de `construction.db` + comparatif marché + matrice de maturité).

---

## 1. Vue d'ensemble du projet

**Construction Site Monitoring – Computer Vision & AI** est une application backend Python modulaire basée sur **FastAPI** permettant de surveiller des zones de chantier (ROI polygonales normalisées) à partir d'images fixes et de vidéos.

### Stack technique
| Couche | Technologie | Versions / Détails |
|---|---|---|
| Framework API | FastAPI + Uvicorn | `fastapi>=0.115,<1.0`, `uvicorn[standard]>=0.30,<1.0` |
| Validation & Config | Pydantic v2 + `pydantic-settings` | `pydantic>=2.8,<3.0`, configuration via `.env` |
| ORM & Migrations | SQLAlchemy 2.0 + Alembic | SQLite (mode WAL en local) / PostgreSQL 16 (`psycopg[binary]`, Docker) |
| Computer Vision | OpenCV + Pillow + NumPy | `opencv-python>=4.10`, `Pillow>=10.0`, `numpy>=1.26` |
| Détection & Tracking | Ultralytics YOLO + ByteTrack | `ultralytics>=8.3`, checkpoints locaux : `yolo26n.pt` (5,5 Mo) et `yolo26m.pt` (44,3 Mo) |
| VLM (Vision) | Google GenAI (`google-genai>=1.0`) | Optionnel — 1 crop représentatif par zone (défaut configuré : `gemini-3.8-flash`) |
| LLM (Rapports) | Groq (`groq>=0.11`) + Fallback local | Optionnel (défaut : `openai/gpt-oss-20b`), sinon moteur local à règles |
| Tests & Conteneurs | Pytest + Docker / Docker Compose | Python 3.11-slim, FFmpeg, PostgreSQL 16-alpine |

### Volumétrie du code analysé
- **34 fichiers Python** répartis entre `app/`, `alembic/`, `scripts/` et `tests/` pour **4 002 lignes de code** au total :
  - **Code applicatif actif (`app/` hors `pipeline_backup.py`) :** **2 513 lignes** (22 fichiers).
  - **Archive non utilisée (`app/services/pipeline_backup.py`) :** **617 lignes**.
  - **Migrations Alembic (`alembic/`) :** **296 lignes** (2 fichiers).
  - **Scripts ML (`scripts/`) :** **78 lignes** (2 fichiers).
  - **Tests unitaires (`tests/`) :** **498 lignes** (7 fichiers, **18 tests**, **100 % passants** en `3.46s`).
- **Base locale observée (`construction.db`) :** 2 chantiers, 4 zones, 4 médias, 16 analyses, 5 389 frames vidéo, 31 547 détections, 643 pistes confirmées, 22 966 observations de piste, 633 crops, 26 résultats VLM, 26 analyses d'activité et 13 rapports.

---

## 2. Cartographie exhaustive des fichiers du projet

### 2.1 Noyau applicatif & Infrastructure
| Fichier | Lignes | Rôle exact |
|---|---|---|
| `app/main.py` | 46 | Point d'entrée FastAPI (`v1.0.0`), appel `settings.prepare_storage()`, middleware CORS, inclusion des 6 routeurs `/api/v1` et endpoint `GET /health` (test SQL `SELECT 1` + état des flags YOLO/Gemini/Groq). |
| `app/config.py` | 96 | Classe `Settings(BaseSettings)` mise en cache via `@lru_cache` : ~30 variables d'environnement (DB, stockage, limites vidéo, YOLO, tracking, hystérésis d'activité, Gemini, Groq) + propriétés de chemins et d'extensions autorisées. |
| `app/database.py` | 52 | Déclaration `Base`, `engine` (`pool_pre_ping=True`), `SessionLocal`, dépendance `get_db()`. Pour SQLite : `check_same_thread=False`, `timeout=30`, `PRAGMA journal_mode=WAL`, `busy_timeout=30000`, `synchronous=NORMAL`. |
| `app/models.py` | 207 | Modèle ORM complet de **12 tables SQLAlchemy** avec clés étrangères, index et cascades (`CASCADE` / `SET NULL`). |
| `app/schemas.py` | 137 | Schémas Pydantic v2 (entrée/sortie) dont `ZoneCreate.validate_polygon` (impose ≥ 3 points `[x, y]` normalisés dans `[0, 1]`). |
| `alembic/env.py` | 45 | Configuration Alembic branchée sur `settings.database_url` et `Base.metadata`. |
| `alembic/versions/0001_initial_initial_schema.py` | 251 | Migration initiale créant les 12 tables et tous les index. |
| `Dockerfile` | 21 | Image `python:3.11-slim` + `libgl1`, `libglib2.0-0`, `ffmpeg`, `libgomp1`. Lance `alembic upgrade head && uvicorn app.main:app --host 0.0.0.0 --port 8000`. |
| `docker-compose.yml` | 41 | 2 services : `db` (`postgres:16-alpine`, healthcheck `pg_isready`, volume `postgres_data`) et `api` (port `8000`, volumes `./storage` et `./models`). |
| `.env.example` / `requirements.txt` / `pytest.ini` / `alembic.ini` | — | Modèle de configuration, dépendances Python, configuration Pytest (`pythonpath = .`) et Alembic. |
| `yolo26n.pt` / `yolo26m.pt` / `bus.jpg` | — | Poids Ultralytics locaux (5,5 Mo et 44,3 Mo) et image de test. |

### 2.2 Routeurs API (`app/routers/`)
| Fichier | Lignes | Préfixe / Tag | Fonctionnalités |
|---|---|---|---|
| `sites.py` | 30 | `/api/v1/sites` | Création, listage (tri décroissant par `created_at`) et détail d'un chantier. |
| `zones.py` | 54 | `/api/v1` (Zones) | Création, listage par chantier, détail et **mise à jour (`PUT /zones/{zone_id}`)** des zones ROI. |
| `media.py` | 118 | `/api/v1/media` | Upload asynchrone en streaming par blocs de 1 Mo (quota défaut 500 Mo), contrôle d'extension, vérification d'intégrité Pillow (image) ou OpenCV (vidéo décodable sur ≥ 1 frame), nettoyage automatique en cas d'erreur, listage (filtre `site_id`) et détail. |
| `analysis.py` | 93 | `/api/v1/analysis` | Déclenchement `202 Accepted` (`BackgroundTasks`) d'une analyse image ou vidéo (exige ≥ 1 zone configurée sur le chantier), consultation du statut/résumé, téléchargement du média annoté (`FileResponse`), consultation des détections et des pistes. |
| `activity.py` | 45 | `/api/v1` (Activity) | Historique d'activité d'une zone (`limit` borné entre 1 et 100) et vue monitoring globale d'un chantier (dernière activité connue par zone). |
| `reports.py` | 76 | `/api/v1/reports` | Génération/regénération de rapport pour une analyse `COMPLETED` (409 sinon), listage (filtre optionnel `analysis_id`) et détail. |

### 2.3 Services métier (`app/services/`)
| Fichier | Lignes | Fonctionnalités détaillées |
|---|---|---|
| `detector.py` | 74 | Wrapper `ObjectDetector` autour d'Ultralytics `YOLO`. Expose `detect(frame)` (`model.predict`) et `track(frame)` (`model.track(persist=True, tracker=bytetrack.yaml)`). Une instance neuve est créée par analyse pour isoler l'état ByteTrack entre vidéos. |
| `tracking.py` | 150 | `TrackManager` & `TrackState` : confirmation temporelle sur fenêtre glissante (`min_hits=3`, `stability_window=10`, `min_stability=0.5`), lissage EMA des bounding boxes (`alpha=0.35`), calcul de vitesse en **px/s**, tolérance aux absences courtes, expiration après `lost_timeout_seconds=1.5s` et génération d'un `instance_id` distinct si un `tracker_id` réapparaît après expiration. |
| `activity.py` | 243 | Référentiels de classes `WORKER_CLASSES` (3 libellés) et `MACHINERY_CLASSES` (18 libellés normalisés), fonction statique `classify_zone_activity()` (utilisée pour les images) et machine à états `ZoneActivityMonitor` avec hystérésis (`UNKNOWN` / `ACTIVE` / `INACTIVE`), cumul de `active_duration_seconds` et émission d'événements `zone_activity_changed`. |
| `geometry.py` | 63 | `polygon_to_pixels`, `crop_polygon` (masquage noir hors polygone + bounding rect), `point_in_polygon` (`cv2.pointPolygonTest >= 0`), `crop_bbox` (marge proportionnelle de 10 %), `save_image`. |
| `files.py` | 21 | `relative_storage_path` et `absolute_storage_path` avec **protection anti path-traversal** vérifiant que le chemin résolu reste dans `settings.storage_path`. |
| `vlm.py` | 51 | `analyze_image(image_bytes, zone_name)` via `google-genai` avec sortie JSON contrainte par le schéma Pydantic `SceneInsight` (`scene_description`, `visible_activities`, `visible_equipment`, `uncertainties`). Retourne `disabled` sans clé ou `error` sans interrompre le pipeline. |
| `reporting.py` | 122 | `generate_report(analysis_data)` produisant un `ReportOutput` (`title`, `executive_summary`, `observations`, `recommendations`, `limitations`) via **Groq** (`temperature=0.2`, `json_object`) avec **fallback automatique** (`local` ou `local-fallback`) vers un générateur déterministe à règles. |
| `pipeline.py` | 832 | Orchestrateur principal : sérialisation intra-processus via `threading.Lock` (`_analysis_lock`), traitement image (`_process_image`), traitement vidéo (`_process_video`) avec persistance par lots (`VIDEO_PERSIST_BATCH_SIZE = 25`), rate-limiting des `TrackObservation` (`0.3s`), crops zone & objet, vidéo annotée (`mp4v`), événements d'entrée/sortie de zone, appels VLM, sauvegarde activité et rapport (DB + JSON dans `storage/reports/`), et gestion d'échec via session dédiée `failure_db`. |
| `pipeline_backup.py` | 617 | Ancienne version (v1) du pipeline conservée en sauvegarde (sans `TrackManager`, sans hystérésis, sans batching, sans verrou). Non importée. |

### 2.4 Scripts ML, Documentation & Suite de tests
- **`scripts/train_yolo.py` (46 L) & `scripts/evaluate_yolo.py` (32 L) :** CLI `argparse` pour fine-tuner un modèle YOLO sur un dataset chantier YAML (`--data`, `--base-model`, `--epochs`, `--imgsz`, `--batch`, `--device`) et calculer `mAP50`, `mAP50-95`, `Precision` et `Recall`.
- **`docs/` + `models/README.md` :** `architecture.md`, `activity-classification.md`, `models.md`, `limitations.md`, `troubleshooting.md`.
- **`tests/` (7 fichiers, 18 tests — 100 % passants en 3,46 s sans réseau ni poids YOLO) :**
  - `test_activity.py` (100 L) : règles conservatrices image/vidéo + transitions d'hystérésis `ZoneActivityMonitor`.
  - `test_geometry.py` (24 L) : conversion polygone, découpe ROI masquée, `point_in_polygon`.
  - `test_schemas.py` (17 L) : validation des coordonnées normalisées `[0, 1]`.
  - `test_tracking.py` (71 L) : confirmation temporelle, survie aux frames manquées, expiration/nouvelle instance, lissage EMA.
  - `test_reporting.py` (29 L) : rapport local, événements de transition, avertissements limites/EPI.
  - `test_pipeline_image.py` (90 L) : pipeline image complet avec `FakeDetector` et SQLite en mémoire.
  - `test_pipeline_video.py` (167 L) : pipeline vidéo complet (51 frames, `frame_skip=2`), batching DB (25 frames), rate-limiting des observations et gestion d'échec.

---

## 3. Architecture & Modèle de données

### 3.1 Flux de traitement d'une analyse

```text
Client HTTP
  ├─► POST /api/v1/sites & /zones         (Chantier + polygones ROI normalisés [0..1])
  ├─► POST /api/v1/media/upload           (Streaming 1 Mo + validation Pillow/OpenCV -> storage/uploads/)
  └─► POST /api/v1/analysis/{type}/{id}   (Job QUEUED -> HTTP 202 + FastAPI BackgroundTasks)
                                                │
                                                ▼ [Verrou intra-processus _analysis_lock]
                                    ┌─────────────────────────────┐
                                    │ 1. Lecture OpenCV           │
                                    │    Image ou Vidéo (skip=2)  │
                                    └──────────────┬──────────────┘
                                                   ▼
                                    ┌─────────────────────────────┐
                                    │ 2. Détection & Tracking     │
                                    │    YOLO + ByteTrack (vidéo) │
                                    └──────────────┬──────────────┘
                                                   ▼
                                    ┌─────────────────────────────┐
                                    │ 3. TrackManager (vidéo)     │
                                    │    Fenêtre glissante, EMA,  │
                                    │    Vitesse px/s, Timeout    │
                                    └──────────────┬──────────────┘
                                                   ▼
                                    ┌─────────────────────────────┐
                                    │ 4. Géométrie & Activité     │
                                    │    Centre bbox -> Zone ROI  │
                                    │    ZoneActivityMonitor      │
                                    │    (Hystérésis + Events)    │
                                    └──────────────┬──────────────┘
                                                   ▼
                                    ┌─────────────────────────────┐
                                    │ 5. Persistance & Médias     │
                                    │    Lots DB (25 frames)      │
                                    │    Crops zone & objets      │
                                    │    Média annoté (jpg / mp4) │
                                    └──────────────┬──────────────┘
                                                   ▼
                                    ┌─────────────────────────────┐
                                    │ 6. IA Générative (opt.)     │
                                    │    Gemini VLM (1 crop/zone) │
                                    │    Groq LLM / Local JSON    │
                                    └──────────────┬──────────────┘
                                                   ▼
                                         Status: COMPLETED (100%)
```

### 3.2 Schéma relationnel (12 tables)
| Table | Rôle | Relations & Cascades |
|---|---|---|
| `sites` | Chantiers surveillés | 1-N `zones`, 1-N `media` (`CASCADE`) |
| `zones` | Zones ROI polygonales (`polygon` JSON normalisé `[0..1]`) | N-1 `sites`, 1-N `activity_analyses` |
| `media` | Fichiers uploadés (`image` ou `video`, chemin relatif, taille) | N-1 `sites`, 1-N `analyses` (`CASCADE`) |
| `analyses` | Jobs d'analyse (`QUEUED`/`PROCESSING`/`COMPLETED`/`FAILED`, `progress`, `summary` JSON, `annotated_path`) | N-1 `media`, 1-N sur toutes les tables de sortie (`CASCADE`) |
| `video_frames` | Frames échantillonnées (`frame_number`, `timestamp_seconds`, `width`, `height`) | N-1 `analyses`, 1-N `detections` |
| `tracked_objects` | Pistes confirmées (`tracker_id`, `class_name`, `first/last_seen_seconds`, `max_speed_px_s`) | N-1 `analyses`, 1-N `track_observations` |
| `detections` | Détections brutes normalisées (`bbox`, `class_id/name`, `confidence`) | N-1 `analyses`, `zones` (`SET NULL`), `tracked_objects` (`SET NULL`), `video_frames` (`CASCADE`) |
| `track_observations` | Snapshots lissés périodiques (`0.3s`) des pistes confirmées (`center_x/y`, `bbox`, `speed_px_s`) | N-1 `tracked_objects`, `video_frames` |
| `crop_images` | Découpes sauvegardées (`crop_type`: `zone` ou `object`) | N-1 `analyses`, `zones`, `detections` |
| `vlm_analyses` | Sorties Gemini par zone (`status`: `completed`/`disabled`/`skipped`/`error`) | N-1 `analyses`, `zones`, `crop_images` |
| `activity_analyses` | Résultat d'activité par zone (`ACTIVE`/`INACTIVE`/`UNKNOWN`, `confidence`, `evidence` JSON) | N-1 `analyses`, `zones` |
| `monitoring_reports` | Rapports générés (`provider`: `groq`/`local`/`local-fallback`, `result_json`) | N-1 `analyses` |

---

## 4. Référence complète de l'API REST (22 endpoints)

| Méthode | Endpoint | Code | Description |
|---|---|---|---|
| `GET` | `/health` | 200 | Santé API, test SQL (`SELECT 1`), état YOLO / Gemini / Groq. |
| `POST` | `/api/v1/sites` | 201 | Crée un chantier (`name`, `address`, `description`). |
| `GET` | `/api/v1/sites` | 200 | Liste les chantiers (les plus récents en premier). |
| `GET` | `/api/v1/sites/{site_id}` | 200 | Récupère un chantier par ID. |
| `POST` | `/api/v1/sites/{site_id}/zones` | 201 | Crée une zone polygonale (≥ 3 points normalisés `[0..1]`). |
| `GET` | `/api/v1/sites/{site_id}/zones` | 200 | Liste les zones d'un chantier. |
| `GET` | `/api/v1/zones/{zone_id}` | 200 | Récupère une zone par ID. |
| `PUT` | `/api/v1/zones/{zone_id}` | 200 | Met à jour le nom et le polygone d'une zone *(absent du README et bloqué par CORS)*. |
| `POST` | `/api/v1/media/upload?site_id={id}` | 201 | Upload multipart validé (`.jpg/.jpeg/.png/.webp`, `.mp4/.mov/.avi/.mkv`, ≤ 500 Mo). |
| `GET` | `/api/v1/media` | 200 | Liste les médias (filtre optionnel `site_id`). |
| `GET` | `/api/v1/media/{media_id}` | 200 | Détails d'un média. |
| `POST` | `/api/v1/analysis/image/{media_id}` | 202 | Lance une analyse d'image en arrière-plan. |
| `POST` | `/api/v1/analysis/video/{media_id}` | 202 | Lance une analyse vidéo en arrière-plan. |
| `GET` | `/api/v1/analysis/{analysis_id}` | 200 | Statut, progression (`0–100`), résumé JSON et événements. |
| `GET` | `/api/v1/analysis/{analysis_id}/annotated` | 200 | Télécharge l'image (`.jpg`) ou la vidéo (`.mp4`) annotée. |
| `GET` | `/api/v1/analysis/{analysis_id}/detections` | 200 | Retourne toutes les détections brutes d'une analyse. |
| `GET` | `/api/v1/analysis/{analysis_id}/tracks` | 200 | Retourne toutes les pistes confirmées d'une analyse. |
| `GET` | `/api/v1/zones/{zone_id}/activity` | 200 | Historique d'activité d'une zone (`limit` défaut 20, max 100). |
| `GET` | `/api/v1/sites/{site_id}/monitoring` | 200 | Dernier état d'activité connu pour chaque zone d'un chantier. |
| `POST` | `/api/v1/reports/generate` | 201 | Génère/regénère un rapport pour une analyse `COMPLETED`. |
| `GET` | `/api/v1/reports` | 200 | Liste les rapports (filtre optionnel `analysis_id`). |
| `GET` | `/api/v1/reports/{report_id}` | 200 | Détail complet d'un rapport. |

> *Note : aucun endpoint `DELETE` n'est exposé pour les ressources (`sites`, `zones`, `media`, `analyses`, `reports`) bien que les cascades ORM soient définies.*

---

## 5. Algorithmes & Règles métier clés

1. **Confirmation et lissage des pistes (`TrackManager`) :**
   - Fenêtre glissante de `TRACK_STABILITY_WINDOW = 10` frames échantillonnées.
   - Une piste devient `confirmed` dès que `detection_count >= 3` (`TRACK_MIN_HITS`) et `stability_score >= 0.5` (`TRACK_MIN_STABILITY`).
   - Lissage EMA des boîtes englobantes : $B_t = \alpha \cdot B_{\text{raw}} + (1 - \alpha) \cdot B_{t-1}$ avec $\alpha = 0{,}35$. Les boîtes brutes restent persistées dans `Detection`, tandis que les annotations vidéo et `TrackObservation` utilisent `smoothed_bbox`.
   - Expiration après `TRACK_LOST_TIMEOUT_SECONDS = 1.5s` sans observation ; une réapparition du même `tracker_id` crée un nouvel `instance_id` distinct.
2. **Classification d'activité avec hystérésis (`ZoneActivityMonitor`) :**
   - **Image fixe :** toujours `UNKNOWN` (`confidence = 0.0`).
   - **Vidéo :** exige au moins `MIN_VIDEO_OBSERVATIONS = 5` échantillons et `MIN_VIDEO_DURATION_SECONDS = 5.0s`.
   - **Transition vers `ACTIVE` :** vitesse max d'une piste confirmée dans la zone $\ge 8{,}0\text{ px/s}$ maintenue pendant $\ge 1{,}0\text{ s}$.
   - **Transition vers `INACTIVE` :** mouvement $\le 4{,}0\text{ px/s}$ maintenu pendant $\ge 3{,}0\text{ s}$.
   - **Zone tampon d'hystérésis (`4.0 < v < 8.0 px/s`) :** conserve l'état courant et réinitialise les compteurs candidats, supprimant les oscillations parasites.
   - **Événements générés dans `summary.events` :** `zone_activity_changed`, `worker_entered_zone`, `worker_exited_zone`, `object_entered_zone`, `object_exited_zone`, `equipment_track_confirmed`.
3. **Garde-fous IA (VLM & LLM) :**
   - Gemini n'analyse qu'un seul crop par zone avec instruction explicite de ne pas déduire de mouvement d'une image fixe.
   - Groq reçoit exclusivement les faits JSON persistés (`temperature=0.2`) ; sans clé ou en cas d'erreur, le rapport local documente explicitement les limites (estimations de comptage, absence de contrôle EPI/casque).

---

## 6. Audit technique : Forces & Points d'attention

### Points forts
- **Architecture claire et maintenable** : séparation nette `routers` / `services` / `models` / `schemas`, code typé, 18 tests unitaires rapides et déterministes.
- **Résilience aux dépendances externes** : Gemini et Groq sont optionnels et encapsulés ; une panne réseau ne bloque jamais le cœur CV.
- **Pragmatisme SQLite** : mode WAL, batching par 25 frames (`VIDEO_PERSIST_BATCH_SIZE`), rate-limiting `TrackObservation` (`0.3s`), session dédiée `failure_db` en cas de rollback.
- **Sécurité des fichiers** : streaming upload avec limite de taille, validation réelle Pillow/OpenCV, protection anti-traversal dans `files.py`.
- **Honnêteté scientifique** : les rapports et docs précisent clairement les limites (vitesse en px/s non calibrée, pas de conformité EPI simulée).

### Anomalies et dettes techniques identifiées
1. **CORS bloquant pour `PUT /api/v1/zones/{zone_id}`** : `app/main.py` limite `allow_methods` à `["GET", "POST", "OPTIONS"]`.
2. **Incohérence de valeur par défaut `YOLO_MODEL`** : `app/config.py` utilise `"yolo26m.pt"`, alors que `.env.example`, `docker-compose.yml`, `README.md` et `docs/models.md` annoncent `"yolo26n.pt"`.
3. **Identifiant `GEMINI_MODEL` à vérifier** : `gemini-3.8-flash` est configuré par défaut ; vérifier sa disponibilité réelle sur l'API Google GenAI (sinon `vlm_analyses.status = "error"`).
4. **Code mort** : `app/services/pipeline_backup.py` (617 lignes) reste présent sans être utilisé.
5. **Requête non filtrée dans `app/routers/reports.py` (L14)** : `db.query(Zone).all()` charge toutes les zones de tous les chantiers au lieu de filtrer par le chantier de l'analyse.
6. **Requêtes N+1 dans `app/routers/activity.py` (`get_site_monitoring`)** : exécute une requête SQL par zone dans une boucle `for`.
7. **Absence de pagination** sur `GET /analysis/{id}/detections` et `GET /analysis/{id}/tracks` (jusqu'à 5 272 détections renvoyées d'un bloc sur les runs observés).
8. **Jobs orphelins après redémarrage** : 2 analyses réelles (`#7` et `#10`) dans `construction.db` sont restées bloquées en `PROCESSING` (progression `1–2 %`) suite à un arrêt serveur pendant un `BackgroundTask`.
9. **Cohérence compteurs vs monitoring vidéo** : dans `_process_video`, `worker_count`/`machinery_count` agrègent les détections brutes tandis que `ZoneActivityMonitor` et `moving_*` s'appuient sur les pistes confirmées et lissées.
10. **Écart documentation / code sur `INACTIVE`** : `docs/activity-classification.md` décrit encore la règle v1 (*"no supported worker/machinery class was detected"*), alors que `ZoneActivityMonitor` passe désormais en `INACTIVE` dès que le mouvement reste $\le 4{,}0\text{ px/s}$ pendant 3 s (même avec un ouvrier immobile).
11. **Sécurité production absente** : pas d'authentification/RBAC, pas de rate limiting, mot de passe PostgreSQL en dur dans `docker-compose.yml` (`change_this_password`), aucun endpoint `DELETE`.

---

## 7. Benchmarking du projet

### 7.1 Benchmark empirique (données réelles extraites de `construction.db`)

Les 16 analyses présentes dans `construction.db` (5 images + 11 vidéos) ont été exécutées sur **CPU uniquement** (CUDA indisponible, confirmé par l'échec du run `#14` : `Invalid CUDA 'device=0' requested`), avec `frame_skip=2`, `imgsz=640`, `Gemini=disabled` et `Groq=local`.

| Run(s) | Média & Résolution | Durée source | Frames traitées | Modèle YOLO | Temps traitement | Débit effectif (sampled FPS) | Ratio temps réel | Détections | Pistes confirmées (ouvriers) | Classes atypiques COCO observées |
|---|---|---|---|---|---|---|---|---|---|---|
| `#1`–`#5` | Image 1600×914 | — | 1 | `yolo26n.pt` (5,5 Mo) | — | — | — | 8 | 0 | — |
| `#6`, `#8` | Vidéo 1280×720 @ 59,94 fps | 24,29 s | 729 | `yolo26n.pt` (5,5 Mo) | 53,03 – 57,41 s | **12,7 – 13,8 FPS** | 2,18× – 2,36× | 2 651 | 65 (36) | — |
| `#9`, `#11`, `#12` | Vidéo 1280×720 @ 59,94 fps | 24,29 s | 729 | `yolo26m.pt` (44,3 Mo) | 34,45 – 58,72 s | **12,4 – 21,2 FPS** | 1,42× – 2,42× | **5 272** (+99 %) | 118 (98) | — |
| `#13` *(v2 TrackManager)* | Vidéo 1280×720 @ 59,94 fps | 24,29 s | 729 | `yolo26m.pt` (44,3 Mo) | **32,09 s** | **22,7 FPS** | **1,32×** | 5 272 | **86** (-27 %) / **75** (-23 %) | `boat` (68), `umbrella` (12), `airplane` (8), `potted plant` (1) |
| `#15` | Vidéo 3840×2160 (4K) @ 30 fps | 53,00 s | 796 | `yolo26m.pt` (44,3 Mo) | 145,45 s | **5,47 FPS** | 2,74× | 4 396 | 58 (35) | `motorcycle` (801), `suitcase` (40), `cup` (4), `bowl` (2) |
| `#16` | Vidéo 3840×2160 (4K) @ 30 fps | 12,53 s | 189 | `yolo26m.pt` (44,3 Mo) | 31,70 s | **5,96 FPS** | 2,53× | 638 | 10 (8) | `fire hydrant` (5), `cow` (2) |
| `#7`, `#10`, `#14` | Vidéo | — | — | — | — | — | — | — | — | `#7/#10` bloqués `PROCESSING`, `#14` `FAILED` (CUDA absent) |

#### Enseignements clés du benchmark interne
- **Sensibilité `yolo26n` vs `yolo26m` :** sur la même séquence 720p, `yolo26m.pt` détecte **+98,9 % d'objets** (`5 272` vs `2 651`) pour un temps CPU équivalent voire inférieur selon la charge système.
- **Gain du `TrackManager` (`#13` vs `#9/#11/#12`) :** la confirmation glissante réduit les pistes bruitées de **118 → 86 (-27,1 %)** et les pistes ouvriers de **98 → 75 (-23,5 %)**, tout en abaissant le temps de traitement à **32,09 s** grâce au batching DB et au rate-limiting des observations.
- **Goulot d'étranglement 4K UHD :** entre 720p et 4K (9× plus de pixels), le débit chute d'un facteur **~3,8×** (`22,7 FPS` → `5,5–6,0 FPS`) alors que l'inférence YOLO reste en `640×640`. Le coût dominant provient du **décodage, dessin et ré-encodage OpenCV (`mp4v`) sur CPU**.
- **Preuve empirique du décalage domaine COCO :** les détections de `cow`, `boat`, `airplane`, `suitcase`, `fire hydrant` et `umbrella` sur des vidéos de chantier démontrent concrètement que le fine-tuning sur un dataset BTP est indispensable avant toute mise en service.
- **Fiabilité d'exécution vidéo :** **8/11 vidéos terminées (72,7 %)** — les 3 échecs/blocages relèvent uniquement de l'infrastructure (redémarrage Uvicorn interrompant `BackgroundTasks` et absence de GPU CUDA).

### 7.2 Benchmark comparatif (Positionnement vs solutions du marché)

| Critère | **Ce projet (Socle FastAPI CV/AI)** | **Stack Open-Source Industrielle** *(DeepStream / Frigate + Celery + RTSP)* | **Plateformes SaaS BTP** *(OpenSpace, Buildots, Evercam, Intenseye)* |
|---|---|---|---|
| **Ingestion** | Upload HTTP batch (images/vidéos) | Flux temps réel RTSP / ONVIF / caméras IP | Caméras 4K/360°, drones, flux continus 24/7 |
| **Modèles BTP** | Poids COCO génériques par défaut (+ scripts fine-tuning) | Modèles BTP fine-tunés + TensorRT / ONNX / OpenVINO | Modèles propriétaires BTP (engins, EPI, suivi BIM) |
| **Tracking & Activité** | ByteTrack + `TrackManager` EMA + hystérésis 3 états (px/s) | ByteTrack / BoT-SORT + homographie (m/s réels) | Suivi multi-caméras, zones 3D/BIM, KPI productivité |
| **IA Générative (VLM/LLM)** | **Native et frugale** (Gemini 1 crop/zone + Groq + fallback local) | À intégrer manuellement | Copilotes IA intégrés, alertes sécurité temps réel |
| **Scalabilité** | Mono-processus (`BackgroundTasks` + `Lock`) | Distribuée (Celery/Redis/Kafka + pool GPU) | Cloud multi-tenant haute disponibilité |
| **Interface utilisateur** | Swagger / ReDoc (API-first) | Web UI / Grafana / dashboards | Apps Web & Mobile, éditeur visuel de ROI, alertes |
| **Coût & Souveraineté** | **Très faible** (100 % local possible) | Moyen (serveurs GPU + DevOps) | Élevé (licence SaaS par chantier/caméra) |
| **Maturité Production** | **MVP / PoC solide (~50 %)** | **Production (80–90 %)** | **Clé en main (95 %+)** |

### 7.3 Matrice de maturité du projet (Notation /10)

| Dimension | Note | Synthèse |
|---|---|---|
| **Architecture & Qualité du code** | **8,0 / 10** | Modulaire, typé, lisible, 18 tests rapides et fiables, gestion des erreurs propre. |
| **Pipeline CV & Tracking** | **7,5 / 10** | Bonne ingénierie (confirmation glissante, EMA, hystérésis, événements), freinée par les poids COCO et la vitesse en px/s non calibrée. |
| **Intégration IA (VLM + LLM)** | **7,5 / 10** | Approche frugale (1 crop/zone), sorties JSON structurées Pydantic, fallback local honnête. |
| **Performance & Scalabilité** | **4,5 / 10** | Exécution mono-processus CPU, `BackgroundTasks` non persistant, ré-encodage 4K lent, pas de pagination API. |
| **Sécurité & Production-readiness** | **3,5 / 10** | Pas d'auth/RBAC, CORS incomplet (`PUT`) et ouvert (`*`), secrets Compose par défaut, pas de détection d'obstruction caméra. |
| **Score global** | **6,2 / 10** | **Très bon socle R&D / MVP**, prêt à être industrialisé via une file durable, un GPU et un modèle fine-tuné BTP. |

---

## 8. Feuille de route prioritaire recommandée

1. **Quick wins (Court terme) :**
   - Ajouter `"PUT"` dans `CORSMiddleware` (`app/main.py`), supprimer `app/services/pipeline_backup.py`, aligner `YOLO_MODEL` entre `config.py` et `.env.example`, vérifier l'ID `GEMINI_MODEL` et mettre à jour `docs/activity-classification.md`.
   - Ajouter `limit`/`offset` sur `/detections` et `/tracks`, filtrer `Zone` par `site_id` dans `reports.py` et supprimer la boucle N+1 dans `activity.py`.
2. **Performance & Fiabilité (Moyen terme) :**
   - Migrer `BackgroundTasks` + `_analysis_lock` vers **Celery/RQ + Redis** avec reprise automatique des jobs interrompus (`PROCESSING` orphelins).
   - Activer l'inférence **GPU (CUDA / ONNX / TensorRT)** et redimensionner la vidéo annotée (max 1080p) pour lever le goulot 4K (**gain attendu : 3× à 10×**).
   - Fine-tuner YOLO sur un dataset chantier annoté (engins BTP + EPI) via `scripts/train_yolo.py` et éliminer les faux positifs COCO.
3. **Industrialisation (Long terme) :**
   - Ajouter authentification (JWT/OAuth2 + RBAC), endpoints `DELETE`, ingestion **RTSP** temps réel, détection d'obstruction caméra et calibration homographique (conversion px/s → m/s réels).
