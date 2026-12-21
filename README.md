# Construction Site Monitoring – Computer Vision & AI

Projet Python simple et modulaire pour surveiller des zones de chantier à partir d'images et de vidéos.

Fonctions incluses :

- API REST FastAPI.
- Création de chantiers et de zones polygonales (ROI).
- Upload et validation d'images et de vidéos.
- Prétraitement et extraction des ROI avec OpenCV.
- Détection réelle avec Ultralytics YOLO.
- Tracking vidéo avec ByteTrack.
- Calcul du mouvement des objets suivis.
- Classification de zone `ACTIVE`, `INACTIVE` ou `UNKNOWN`.
- Analyse visuelle Gemini facultative.
- Génération de rapports Groq facultative, avec rapport local de secours.
- Persistance SQLAlchemy dans SQLite en local ou PostgreSQL avec Docker.
- Enregistrement des crops, vidéos annotées et rapports JSON.
- Tests unitaires et scripts de fine-tuning/évaluation YOLO.

> Important : le projet est un socle fonctionnel à valider sur des vidéos réelles. Il ne contient pas de dataset chantier ni de poids entraînés pour les excavatrices, bulldozers, grues ou équipements de protection. Le modèle généraliste par défaut ne reconnaît que ses classes apprises.

---

## 1. Arborescence

```text
construction-site-monitoring/
├── app/
│   ├── __init__.py
│   ├── main.py
│   ├── config.py
│   ├── database.py
│   ├── models.py
│   ├── schemas.py
│   ├── routers/
│   │   ├── __init__.py
│   │   ├── sites.py
│   │   ├── zones.py
│   │   ├── media.py
│   │   ├── analysis.py
│   │   ├── activity.py
│   │   └── reports.py
│   └── services/
│       ├── __init__.py
│       ├── activity.py
│       ├── detector.py
│       ├── files.py
│       ├── geometry.py
│       ├── pipeline.py
│       ├── reporting.py
│       └── vlm.py
├── alembic/
│   ├── env.py
│   ├── script.py.mako
│   └── versions/0001_initial_initial_schema.py
├── docs/
│   ├── architecture.md
│   ├── activity-classification.md
│   ├── models.md
│   ├── limitations.md
│   └── troubleshooting.md
├── models/README.md
├── scripts/
│   ├── train_yolo.py
│   └── evaluate_yolo.py
├── storage/
│   ├── uploads/.gitkeep
│   ├── processed/.gitkeep
│   ├── crops/.gitkeep
│   └── reports/.gitkeep
├── tests/
│   ├── test_activity.py
│   ├── test_geometry.py
│   ├── test_schemas.py
│   ├── test_pipeline_image.py
│   └── test_pipeline_video.py
├── .dockerignore
├── .env.example
├── .gitignore
├── alembic.ini
├── Dockerfile
├── docker-compose.yml
├── pytest.ini
└── requirements.txt
```

---

## 2. Prérequis

- Python 3.11.
- Git (facultatif).
- Pour l'inférence CPU : suffisamment de RAM et un processeur compatible.
- Pour l'inférence accélérée : PyTorch et les pilotes GPU/CUDA compatibles avec ton matériel.
- Une connexion Internet au premier lancement de YOLO si le checkpoint par défaut doit être téléchargé.
- Clé Gemini et/ou Groq uniquement si tu souhaites activer ces services.

Le premier chargement de YOLO peut être plus long car les poids sont téléchargés automatiquement.

---

## 3. Installation locale sous Windows (PowerShell)

Ouvre PowerShell dans le dossier du projet.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
Copy-Item .env.example .env
```

Si PowerShell bloque l'activation de l'environnement :

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

Sous Linux/macOS :

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
cp .env.example .env
```

### Initialiser la base de données

```bash
alembic upgrade head
```

La base SQLite `construction.db` sera créée dans le dossier du projet.

### Lancer l'API

```bash
uvicorn app.main:app --reload
```

Ouvre ensuite :

- Swagger UI : http://127.0.0.1:8000/docs
- ReDoc : http://127.0.0.1:8000/redoc
- Health : http://127.0.0.1:8000/health

---

## 4. Premier scénario de test avec l'API

### Étape 1 — Créer un chantier

`POST /api/v1/sites`

```json
{
  "name": "Construction Site Tunis",
  "address": "Tunis, Tunisia",
  "description": "Monitoring test site"
}
```

Conserve l'`id` retourné. Les exemples suivants supposent `site_id = 1`.

### Étape 2 — Créer une zone de surveillance

`POST /api/v1/sites/1/zones`

Les coordonnées sont normalisées entre `0` et `1` : `[x, y]`. `0,0` correspond au coin supérieur gauche et `1,1` au coin inférieur droit.

```json
{
  "name": "Area A",
  "polygon": [
    [0.449, 0.260],
    [0.258, 0.798],
    [0.826, 0.916],
    [0.771, 0.370]
  ]
}
```

Exemple de conversion de ton premier polygone original, défini sur une image redimensionnée en 1020 × 500 :

```python
area = [
    (458, 130),
    (263, 399),
    (843, 458),
    (786, 185),
]
```

La deuxième zone peut être créée avec :

```json
{
  "name": "Area B",
  "polygon": [
    [0.045, 0.202],
    [0.004, 0.432],
    [0.232, 0.450],
    [0.226, 0.230]
  ]
}
```

Ces exemples reproduisent approximativement les coordonnées de tes deux ROI sur le ratio de référence. Vérifie toujours leur position sur les images réelles.

### Étape 3 — Envoyer une image ou vidéo

`POST /api/v1/media/upload?site_id=1`

Dans Swagger, sélectionne `file` et téléverse un fichier `.jpg`, `.png`, `.webp`, `.mp4`, `.mov`, `.avi` ou `.mkv`.

L'API retourne l'identifiant du média.

### Étape 4 — Lancer une analyse d'image

`POST /api/v1/analysis/image/{media_id}`

Ou pour une vidéo :

`POST /api/v1/analysis/video/{media_id}`

La réponse est HTTP 202 avec un identifiant d'analyse. Le traitement s'exécute en tâche de fond dans le processus FastAPI.

### Étape 5 — Consulter le statut

`GET /api/v1/analysis/{analysis_id}`

Attends le statut `COMPLETED` ou `FAILED`. Le champ `progress` indique l'avancement connu du pipeline.

### Étape 6 — Télécharger le média annoté

`GET /api/v1/analysis/{analysis_id}/annotated`

L'image ou la vidéo annotée contient les polygones des zones, les bounding boxes, les classes, les scores et les IDs de tracking disponibles.

### Étape 7 — Lire le monitoring et le rapport

- `GET /api/v1/zones/{zone_id}/activity`
- `GET /api/v1/sites/{site_id}/monitoring`
- `GET /api/v1/reports?analysis_id={analysis_id}`
- `GET /api/v1/reports/{report_id}`

Pour regénérer un rapport : `POST /api/v1/reports/generate` avec :

```json
{
  "analysis_id": 1
}
```

---

## 5. Activer Gemini et Groq

Ouvre `.env`.

```env
GEMINI_API_KEY=ta_cle_gemini
GEMINI_MODEL=gemini-3.8-flash

GROQ_API_KEY=ta_cle_groq
GROQ_MODEL=openai/gpt-oss-20b
```

Redémarre l'API après toute modification du `.env`.

- Sans clé Gemini : le résultat VLM est enregistré avec le statut `disabled`.
- Avec Gemini : une seule image représentative par zone est envoyée au VLM, pas chaque frame de la vidéo.
- Sans clé Groq : le projet génère un rapport local fondé sur les résultats connus.
- Avec Groq : Groq reformule les observations en rapport ; le rapport reste contraint aux données reçues.

Ne partage jamais le fichier `.env` et ne commite jamais les clés API.

---

## 6. Configurer YOLO

Valeurs principales dans `.env` :

```env
YOLO_ENABLED=true
YOLO_MODEL=yolo26n.pt
YOLO_CONFIDENCE=0.25
YOLO_IMAGE_SIZE=640
YOLO_DEVICE=
TRACKER_NAME=bytetrack.yaml
FRAME_SKIP=2
OBSERVATION_INTERVAL_SECONDS=0.3
TRACK_MIN_HITS=3
TRACK_STABILITY_WINDOW=10
TRACK_MIN_STABILITY=0.5
BBOX_SMOOTHING_ALPHA=0.35
TRACK_LOST_TIMEOUT_SECONDS=1.5
```

`YOLO_DEVICE` peut rester vide pour laisser Ultralytics choisir. Pour forcer le CPU, définis `YOLO_DEVICE=cpu`. Sur une machine GPU, utilise par exemple `YOLO_DEVICE=0` si PyTorch/CUDA est correctement installé.

ByteTrack reçoit chaque frame échantillonnée selon `FRAME_SKIP`. Les boxes brutes restent stockées dans `Detection`; les boxes annotées et snapshots de piste confirmés sont lissés. `TrackObservation` est enregistré au plus une fois par intervalle configuré, sans réduire la fréquence d'inférence.

### Utiliser un modèle entraîné pour le chantier

1. Prépare un dataset annoté au format YOLO.
2. Crée un fichier dataset YAML avec les chemins vers `train`, `val` et les classes.
3. Lance le script d'entraînement :

```bash
python scripts/train_yolo.py --data data/construction.yaml --base-model yolo26n.pt --epochs 60 --imgsz 640 --batch 8
```

4. Évalue le modèle sur un dataset de validation/test indépendant :

```bash
python scripts/evaluate_yolo.py --weights runs/construction/yolo_finetune/weights/best.pt --data data/construction.yaml
```

5. Copie les poids dans `models/` et configure :

```env
YOLO_MODEL=models/construction_best.pt
```

Redémarre l'API. La liste des classes sera automatiquement lue depuis le fichier de poids.

---

## 7. Configuration de l'activité

```env
MIN_MOVEMENT_PX_PER_SECOND=8.0
ACTIVITY_INACTIVE_THRESHOLD=4.0
ACTIVITY_ACTIVE_DURATION_SECONDS=1.0
ACTIVITY_INACTIVE_DURATION_SECONDS=3.0
MIN_VIDEO_OBSERVATIONS=5
MIN_VIDEO_DURATION_SECONDS=5.0
```

Règles actuelles :

- Image seule → `UNKNOWN`.
- Vidéo trop courte ou trop peu échantillonnée → `UNKNOWN`.
- Les transitions vers `ACTIVE` ou `INACTIVE` exigent un mouvement au-dessus ou au-dessous du seuil correspondant, maintenu pendant la durée configurée.
- La zone conserve son état dans l'intervalle d'hystérésis; les changements sont ajoutés au résumé comme événements.

La vitesse est calculée en pixels/seconde à partir des pistes confirmées. Elle doit être calibrée sur les caméras réelles. Une valeur seuil ne peut pas être considérée comme universelle; les comptes restent des estimations dépendantes du détecteur et du suivi.

---

## 8. Lancer avec Docker (PostgreSQL)

Copie `.env.example` en `.env`, puis démarre :

```bash
docker compose up --build
```

L'API est disponible à http://localhost:8000/docs. Le conteneur exécute les migrations Alembic avant de lancer Uvicorn.

Pour arrêter :

```bash
docker compose down
```

Pour arrêter et supprimer aussi les données PostgreSQL persistées (attention, suppression définitive) :

```bash
docker compose down -v
```

Pour une vraie production, change immédiatement le mot de passe PostgreSQL du fichier Compose, ajoute une authentification API et limite CORS.

---

## 9. Tests

Les tests unitaires ne téléchargent pas YOLO et n'appellent aucune API externe.

```bash
pytest -q
```

Ils vérifient les polygones ROI, le cropping, l'association point/polygone et les règles de classification.

Pour vérifier une vraie détection YOLO, lance une analyse via l'API avec une image ou une vidéo de test et vérifie le résultat annoté. La première inférence peut télécharger les poids.

---

## 10. Arborescence des résultats

```text
storage/
├── uploads/      # Images et vidéos d'origine
├── processed/    # Images/vidéos annotées
├── crops/        # Une image représentative par zone et par analyse
└── reports/      # Rapports JSON
```

Les crops de zone et les crops des objets détectés (première observation de chaque piste vidéo) sont enregistrés dans `storage/crops/`. Les métadonnées et résultats sont également enregistrés dans la base de données.

---

## 11. Endpoints principaux

| Méthode | Endpoint | Description |
|---|---|---|
| GET | `/health` | Vérifier l'API et la base |
| POST | `/api/v1/sites` | Créer un chantier |
| GET | `/api/v1/sites` | Lister les chantiers |
| GET | `/api/v1/sites/{id}` | Détails chantier |
| POST | `/api/v1/sites/{id}/zones` | Créer une ROI |
| GET | `/api/v1/sites/{id}/zones` | Lister les ROI |
| POST | `/api/v1/media/upload?site_id={id}` | Upload média |
| GET | `/api/v1/media` | Lister les médias |
| POST | `/api/v1/analysis/image/{media_id}` | Analyser image |
| POST | `/api/v1/analysis/video/{media_id}` | Analyser vidéo |
| GET | `/api/v1/analysis/{id}` | Statut/résumé analyse |
| GET | `/api/v1/analysis/{id}/annotated` | Télécharger sortie annotée |
| GET | `/api/v1/analysis/{id}/detections` | Détail des détections |
| GET | `/api/v1/analysis/{id}/tracks` | Détail des pistes suivies |
| GET | `/api/v1/zones/{id}/activity` | Historique activité zone |
| GET | `/api/v1/sites/{id}/monitoring` | Monitoring du chantier |
| POST | `/api/v1/reports/generate` | Générer un rapport |
| GET | `/api/v1/reports` | Lister les rapports |
| GET | `/api/v1/reports/{id}` | Détail d'un rapport |

---

## 12. Limites connues avant production

1. `BackgroundTasks` est volontairement utilisé pour garder le projet simple. Pour des vidéos longues, beaucoup d'utilisateurs ou plusieurs serveurs, remplacer par un worker durable (Celery/RQ) et une file Redis.
2. Il n'y a pas encore de système d'authentification ni de rôles utilisateurs.
3. Une détection est affectée à une zone par le centre de sa bounding box. Les objets chevauchant plusieurs zones peuvent nécessiter une logique plus élaborée.
4. Le VLM voit une seule image représentative par zone ; il ne valide pas les mouvements.
5. Le statut `INACTIVE` dépend de l'absence de détections des classes prises en charge. Un chantier masqué par un obstacle peut donc être mal interprété. Ajouter une détection de caméra obstruée avant toute utilisation critique.
6. Les résultats des modèles dépendent du dataset, de la lumière, des angles caméra, de la résolution et des occultations.
7. Vérifie les conditions de licence Ultralytics et des datasets avant toute exploitation commerciale.

Voir `docs/` pour les détails d'architecture, de classification et les limites.
