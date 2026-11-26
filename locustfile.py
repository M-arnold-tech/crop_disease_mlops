import mimetypes
import random
from pathlib import Path

from locust import HttpUser, between, task

DATA_DIR = Path(__file__).resolve().parent / "data" / "test"
SAMPLE_IMAGES = [
    path for path in DATA_DIR.iterdir()
    if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}
] if DATA_DIR.is_dir() else []


class PlantDiseaseUser(HttpUser):
    wait_time = between(0.2, 1.0)

    def on_start(self):
        if not SAMPLE_IMAGES:
            raise RuntimeError(f"No sample images found in {DATA_DIR}")

    @task(1)
    def check_health(self):
        self.client.get("/api/health")

    @task(4)
    def predict_leaf(self):
        image_path = random.choice(SAMPLE_IMAGES)
        content_type = mimetypes.guess_type(image_path.name)[0] or "application/octet-stream"
        with image_path.open("rb") as image_file:
            self.client.post(
                "/api/predict",
                files={"file": (image_path.name, image_file, content_type)},
            )
