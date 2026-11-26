# Plant Disease Classification — ML Pipeline

An image-classification MLOps project for recognizing plant crops and leaf diseases. It combines an offline training/evaluation notebook, a saved TensorFlow/Keras model, a FastAPI prediction and retraining API, a browser UI, Docker Compose deployment, and Locust load testing.

## Submission links

- **GitHub repository:** https://github.com/M-arnold-tech/crop_disease_mlops
- **Demo video (YouTube):** _Add the recording link here. Demonstrate prediction and upload/retraining._
- **Deployed application:** _Not deployed yet. Add the public cloud URL after deployment._
- **API documentation:** `<application-url>/docs` (locally: [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs))

## Project overview

The project classifies a single uploaded leaf image into one of the model's crop/disease classes. The 38 labels use `Crop___Condition` names, such as `Tomato___Late_blight`. The web UI provides:

- Image prediction, crop, disease/healthy status, confidence and alternative classes.
- A **Most recent prediction** panel, which changes after each image is analyzed.
- Dataset-wide crop, condition, and healthy/diseased charts. These summarize saved labeled dataset images and intentionally do **not** change when a different image is predicted.
- Upload and manual retraining controls, plus model and retraining status.

The main implementation is in `src/`. The inference model is `models/plant_disease_model.keras`; the matching class ordering is in `models/class_names.json`.

## Repository layout

```text
.
├── dockerfile
├── docker-compose.yml
├── locustfile.py
├── nginx.conf
├── notebook/
│   └── plant_disease_classification.ipynb
├── src/
│   ├── data_cleaning.py
│   ├── main.py                 # FastAPI app and API endpoints
│   ├── model.py                # model construction, persistence, metrics
│   ├── prediction.py           # single/batch prediction helpers
│   ├── preprocessing.py        # dataset and image preprocessing
│   ├── retrain.py              # upload cleaning, fine-tuning, triggers
│   └── static/                 # HTML, CSS and JavaScript dashboard
├── data/
│   ├── test/                   # supplied flat sample images
│   ├── train/                  # optional class-folder training data
│   ├── uploads/                # new labeled images awaiting retraining
│   └── retrain_archive/        # labeled data saved after retraining
└── models/
    ├── plant_disease_model.keras
    ├── class_names.json
    ├── experiment_results.csv
    └── retrain_state.json
```

## Run locally on Windows

Use Python 3.11. If Python is not installed, install it with:

```powershell
winget install --id Python.Python.3.11 -e
```

Close and reopen PowerShell after installation. From the repository root, create a virtual environment if it does not already exist. These commands do not require activating PowerShell scripts:

```powershell
if (-not (Test-Path ".venv\Scripts\python.exe")) {
    $python = "$env:LocalAppData\Programs\Python\Python311\python.exe"
    if (-not (Test-Path $python)) { $python = "$env:ProgramFiles\Python311\python.exe" }
    if (-not (Test-Path $python)) { throw "Python 3.11 was not found. Install Python and enable Add Python to PATH." }
    & $python -m venv .venv
}
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m uvicorn src.main:app --reload
```

Open [http://127.0.0.1:8000](http://127.0.0.1:8000) for the UI or [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs) for Swagger UI. To stop the server, press **Ctrl+C** in the terminal.

### Make a prediction

In the UI, select a JPG, JPEG, PNG or BMP leaf image and click **Analyze image**. The result appears next to the upload control and in **Most recent prediction** in the Data Explorer. The API accepts images up to 12 MB.

PowerShell API example:

```powershell
curl.exe -F "file=@data/test/CornCommonRust1.JPG" http://127.0.0.1:8000/api/predict
```

### Get the full dataset for notebook training

The repository includes 33 flat sample images for prediction and 75 archived tomato retraining images; it does not include the full original training dataset. The notebook downloads the public New Plant Diseases Dataset (Augmented) using `kagglehub`, locates its `train/` and `valid/` class-folder directories, and reports their image counts. Kaggle may require account/API authorization depending on your environment.

For the dashboard to show the full training-set class distribution, put images in:

```text
data/train/<exact-model-class-name>/<image-file>
```

For example: `data/train/Tomato___Early_blight/leaf.jpg`. Without `data/train`, the Data Explorer uses labeled batches in `data/retrain_archive/` if available. The visible source label tells you which data the charts summarize. It does not infer a dataset label from the image most recently predicted.

## Notebook: preprocessing, training and evaluation

Run `notebook/plant_disease_classification.ipynb` in Jupyter. From an activated project environment, start Jupyter with:

```powershell
.\.venv\Scripts\python.exe -m jupyter notebook notebook/plant_disease_classification.ipynb
```

The notebook documents and runs the end-to-end workflow:

1. Downloads and discovers the Kaggle train/validation directories and their 38 class names.
2. Audits images for corrupt files, duplicate images, conflicting labels, and train/validation leakage. Problem files are quarantined instead of deleted, with a cleaning report.
3. Explores class balance, crop and health-status composition, image color properties, dimensions, and visual samples.
4. Resizes images to 128 × 128 RGB, creates TensorFlow image datasets, and splits the supplied validation directory into separate validation and held-out test sets.
5. Compares a baseline CNN with MobileNetV2 transfer-learning and fine-tuning experiments. Training uses augmentation, dropout/L2 regularization, Adam, early stopping, and learning-rate reduction.
6. Reports test accuracy, log loss, macro precision, macro recall, macro F1, top-3 accuracy, a classification report and confusion-matrix analysis.
7. Saves the trained model and class labels, demonstrates prediction, and documents data-upload/retraining triggers.

### Recorded held-out test results

The committed `models/experiment_results.csv` records the following experiment comparison. These are notebook experiment results, not live production metrics.

| Experiment | Test accuracy | Test loss | Macro precision | Macro recall | Macro F1 | Top-3 accuracy |
|---|---:|---:|---:|---:|---:|---:|
| Baseline CNN | 95.34% | 0.1452 | 95.53% | 95.36% | 95.33% | 99.64% |
| MobileNetV2 frozen | 91.00% | 0.2668 | 91.40% | 90.95% | 90.90% | 98.67% |
| Fine-tune top 40 | 95.96% | 0.1134 | 96.14% | 95.91% | 95.95% | 99.73% |
| Fine-tune top 80 (saved model) | **97.18%** | **0.0828** | **97.23%** | **97.15%** | **97.15%** | **99.85%** |

The separately recorded retraining run used 75 new tomato images and a small 15-image validation subset. Its validation F1 fell from 1.00 before fine-tuning to 0.867 after; this small result should not be presented as evidence that every retraining run improves the model.

## Prediction and retraining API

| Method | Endpoint | Purpose |
|---|---|---|
| `GET` | `/api/health` | Loads/checks the saved model and reports readiness |
| `GET` | `/api/insights` | Dataset label counts and recorded experiment metrics |
| `GET` | `/api/retraining` | Pending images, retraining status and history |
| `POST` | `/api/predict` | Multipart form field `file`; returns crop, condition, confidence and top-three classes |
| `POST` | `/api/uploads` | Repeated multipart `files` and corresponding `labels`; validates and saves labeled images |
| `POST` | `/api/retrain?epochs=3` | Starts a background fine-tuning run |

Swagger UI at `/docs` can be used to explore and call all endpoints.

### Retraining workflow

1. Select a directory of labeled class folders in the UI. Folder names must exactly match a label in `models/class_names.json`.
2. The API validates the image type and contents, then stores accepted images in `data/uploads/<class-name>/`. Limits are 200 images, 100 MB total and 12 MB per image.
3. Press **Start retraining**. The pipeline cleans corrupt/duplicate uploads, preprocesses them, fine-tunes the existing custom model, evaluates when enough data is available, saves the new model and backs up the old model under `models/archive/`.
4. Consumed images are copied into `data/retrain_archive/`; retraining history and metrics are recorded in `models/retrain_state.json`.

The UI button is a manual trigger. `src/retrain.py` also provides `should_retrain()` checks: a volume trigger at 50 pending images by default, or an accuracy-drift trigger when monitored accuracy is below 85% and there are pending images. The drift check is a callable trigger, not an always-running production monitor.

## Docker deployment

Docker Desktop with Docker Compose is required. From the repository root:

```powershell
docker compose up --build -d
docker compose ps
```

The browser UI and API are available at [http://127.0.0.1:8000](http://127.0.0.1:8000); Swagger UI is at `/docs`. Nginx forwards traffic to the FastAPI container. Model/data bind mounts preserve model updates, uploaded examples and retraining history. Stop the stack with:

```powershell
docker compose down
```

### Cloud deployment status

No public cloud deployment URL or cloud load-test results are included yet. To complete this submission requirement, deploy the Dockerized service to a cloud VM/container service, make port 8000 reachable over HTTPS (use the platform's TLS ingress or a reverse proxy), configure persistent storage for `/app/models` and `/app/data`, smoke-test `/api/health` and `/api/predict`, then add the public application URL at the top of this README. Do not claim a public deployment until that URL is live.

## Flood/load test with Locust

`locustfile.py` targets the real `/api/health` and `/api/predict` endpoints and uses JPG/PNG/BMP examples under `data/test/`. The API is warmed on health checks before measuring predictions. Start the Docker Compose deployment first.

### Interactive run

In a second PowerShell window:

```powershell
.\.venv\Scripts\locust.exe -f locustfile.py --host http://127.0.0.1:8000
```

Open [http://127.0.0.1:8089](http://127.0.0.1:8089), set the number of users and spawn rate, start the run, and record total requests, failure rate, requests/second, average latency, median and 95th-percentile latency from Locust's statistics.

### Compare container counts

Create a results directory once:

```powershell
New-Item -ItemType Directory -Force results | Out-Null
```

Run the same load profile for each replica count, saving separate CSV reports:

```powershell
docker compose up --build -d --scale api=1
.\.venv\Scripts\locust.exe -f locustfile.py --host http://127.0.0.1:8000 --headless -u 20 -r 2 -t 2m --csv results\locust-1-container --csv-full-history

docker compose up -d --scale api=2
.\.venv\Scripts\locust.exe -f locustfile.py --host http://127.0.0.1:8000 --headless -u 20 -r 2 -t 2m --csv results\locust-2-containers --csv-full-history

docker compose up -d --scale api=4
.\.venv\Scripts\locust.exe -f locustfile.py --host http://127.0.0.1:8000 --headless -u 20 -r 2 -t 2m --csv results\locust-4-containers --csv-full-history
```

Record measured results here after running Locust. No flood-test measurements are currently checked into the repository.

| API containers | Users | Duration | Requests | Failures | Requests/sec | Median latency (ms) | 95th percentile (ms) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 20 | 2 min | _Run Locust_ | _Run Locust_ | _Run Locust_ | _Run Locust_ | _Run Locust_ |
| 2 | 20 | 2 min | _Run Locust_ | _Run Locust_ | _Run Locust_ | _Run Locust_ | _Run Locust_ |
| 4 | 20 | 2 min | _Run Locust_ | _Run Locust_ | _Run Locust_ | _Run Locust_ | _Run Locust_ |

Compare runs on the same machine with the same user count, ramp-up, duration and sample images. Results from a single local computer are a scaling demonstration, not a cloud benchmark.

## Results still needed for final submission

- Record and link the on-camera video demo showing a prediction and a labeled-data upload followed by retraining.
- Add the deployed cloud application URL.
- Run Locust against 1, 2 and 4 API containers and replace the result-table placeholders with actual observations; retain the generated `results/locust-*.csv` files if your submission process allows.
- If demonstrating data-dependent visualizations, include the full labeled dataset in the expected class-folder layout; the repository only has the sample test images and archived retraining examples.
