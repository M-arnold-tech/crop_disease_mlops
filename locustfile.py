import glob
from locust import HttpUser, between, task

SAMPLE_IMAGES = glob.glob("data/test/*/*.jpg")[:20]


class PlantDiseaseUser(HttpUser):
    wait_time = between(0.2, 1.0)

    @task(1)
    def check_health(self):
        self.client.get("/health")

    @task(4)
    def predict_leaf(self):
        if not SAMPLE_IMAGES:
            return
        img_path = SAMPLE_IMAGES[hash(self) % len(SAMPLE_IMAGES)]
        with open(img_path, "rb") as f:
            self.client.post("/predict", files={"file": ("test.jpg", f, "image/jpeg")})
