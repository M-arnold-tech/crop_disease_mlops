const byId = (id) => document.getElementById(id);
const IMAGE_TYPES = new Set([".jpg", ".jpeg", ".png", ".bmp"]);
let selectedTrainingFiles = [];
let uploadedCount = 0;

function message(element, text, isError = false) {
  element.textContent = text;
  element.classList.toggle("error", isError);
}

function formatNumber(value) {
  return new Intl.NumberFormat().format(value || 0);
}

function readableLabel(raw) {
  return raw.split("___").map((part) => part.replaceAll("_", " ").trim()).join(" · ");
}

function readableCrop(raw) {
  const crop = raw.split("___")[0];
  return crop.replaceAll("_", " ").replaceAll(",", "").trim();
}

function readableCategory(raw) {
  return raw.replaceAll("_", " ").replaceAll(",", "").replace(/\s+/g, " ").trim();
}

async function fetchJson(url, options) {
  const response = await fetch(url, options);
  const body = await response.json();
  if (!response.ok) throw new Error(body.detail || `Request failed (${response.status})`);
  return body;
}

function setHealth(ok, label) {
  byId("health-dot").className = `status-dot ${ok ? "online" : "offline"}`;
  byId("health-label").textContent = label;
  byId("summary-status").textContent = ok ? "Operational" : "Unavailable";
}

async function loadHealth() {
  try {
    const health = await fetchJson("/api/health");
    setHealth(health.model_loaded, health.model_loaded ? "Model online" : "Model unavailable");
  } catch {
    setHealth(false, "API unavailable");
  }
}

function renderBars(target, items, labelKey, limit = 8) {
  const root = byId(target);
  root.replaceChildren();
  if (!items.length || items.every((item) => item.count === 0)) {
    root.innerHTML = '<div class="empty-chart">No labeled images were found in the training or retraining folders.</div>';
    return;
  }
  const shown = items.slice(0, limit);
  const max = Math.max(...shown.map((item) => item.count), 1);
  for (const item of shown) {
    const row = document.createElement("div");
    row.className = "bar-row";
    const label = document.createElement("span");
    label.className = "bar-label";
    label.textContent = readableCategory(item[labelKey]);
    label.title = item[labelKey];
    const track = document.createElement("span");
    track.className = "bar-track";
    const fill = document.createElement("span");
    fill.className = "bar-fill";
    fill.style.width = `${Math.max((item.count / max) * 100, item.count ? 2 : 0)}%`;
    track.append(fill);
    const value = document.createElement("span");
    value.className = "bar-value";
    value.textContent = formatNumber(item.count);
    row.append(label, track, value);
    root.append(row);
  }
  if (items.length > limit) {
    const more = document.createElement("div");
    more.className = "small-note";
    more.textContent = `Showing ${limit} of ${items.length} categories`;
    root.append(more);
  }
}

function renderExperiments(experiments) {
  const root = byId("experiment-chart");
  root.replaceChildren();
  if (!experiments.length) {
    root.innerHTML = '<div class="empty-chart">No recorded experiments found.</div>';
    return;
  }
  for (const experiment of experiments) {
    const card = document.createElement("article");
    card.className = "experiment-item";
    const name = document.createElement("div");
    name.className = "experiment-name";
    name.textContent = experiment.name;
    const accuracy = document.createElement("div");
    accuracy.className = "experiment-score";
    accuracy.textContent = experiment.test_accuracy == null ? "—" : `${(experiment.test_accuracy * 100).toFixed(1)}%`;
    const f1 = document.createElement("div");
    f1.className = "experiment-meta";
    f1.textContent = `Macro F1 ${experiment.test_f1_macro == null ? "—" : `${(experiment.test_f1_macro * 100).toFixed(1)}%`}`;
    card.append(name, accuracy, f1);
    root.append(card);
  }
}

function updateLatestPrediction(result, state = "complete") {
  const crop = byId("latest-crop");
  const condition = byId("latest-condition");
  const health = byId("latest-health");
  const confidence = byId("latest-confidence");
  const timestamp = byId("latest-prediction-time");
  const note = byId("latest-prediction-note");
  health.className = "";

  if (state === "loading") {
    crop.textContent = "Analyzing…";
    condition.textContent = "Analyzing…";
    health.textContent = "Prediction in progress";
    confidence.textContent = "—";
    timestamp.textContent = "Please wait";
    note.textContent = "The dataset charts below remain unchanged because they summarize saved labeled data.";
    return;
  }

  if (state === "error" || !result) {
    crop.textContent = "—";
    condition.textContent = "—";
    health.textContent = "Prediction unavailable";
    confidence.textContent = "—";
    timestamp.textContent = "Last attempt failed";
    note.textContent = "The image could not be analyzed. Check the error beside the upload button and try again.";
    return;
  }

  crop.textContent = result.crop;
  condition.textContent = result.condition || "Unknown";
  health.textContent = result.is_healthy ? "Likely healthy" : "Likely infected";
  health.className = result.is_healthy ? "latest-health healthy" : "latest-health diseased";
  confidence.textContent = `${(result.confidence * 100).toFixed(1)}%`;
  timestamp.textContent = `Updated ${new Date().toLocaleTimeString()}`;
  note.textContent = "This is the latest model prediction for one image; it does not change the dataset-wide charts below.";
}

async function loadInsights() {
  try {
    const data = await fetchJson("/api/insights");
    byId("class-total").textContent = formatNumber(data.supported_classes);
    byId("image-total").textContent = formatNumber(data.total_images);
    byId("insights-source").textContent = `Showing ${formatNumber(data.total_images)} labeled image(s) from ${data.data_source}.`;
    renderBars("crop-chart", data.crop_counts, "name");
    renderBars("condition-chart", data.condition_counts, "name");
    renderBars("health-chart", data.health_counts, "name");
    renderExperiments(data.experiments);
    const crops = data.crop_counts.filter((item) => item.count > 0);
    byId("crop-story").textContent = crops.length
      ? `${crops.length} crop categories are represented. ${crops[0].name} has the largest labeled sample (${formatNumber(crops[0].count)} images).`
      : "No crop counts are available until labeled image folders are added.";
    const conditions = data.condition_counts.filter((item) => item.count > 0);
    byId("condition-story").textContent = conditions.length
      ? `${conditions[0].name.replaceAll("_", " ")} is the most represented condition (${formatNumber(conditions[0].count)} images). Sparse labels may be harder to learn.`
      : "No condition counts are available until labeled image folders are added.";
    const healthy = data.health_counts.find((item) => item.name === "Healthy")?.count || 0;
    const diseased = data.health_counts.find((item) => item.name === "Diseased")?.count || 0;
    const total = healthy + diseased;
    byId("health-story").textContent = total
      ? `${(healthy / total * 100).toFixed(1)}% of labeled images are healthy (${formatNumber(healthy)}); compare this baseline with ${formatNumber(diseased)} diseased examples.`
      : "No health-status counts are available until labeled image folders are added.";
  } catch (error) {
    byId("crop-chart").textContent = error.message;
    byId("condition-chart").textContent = error.message;
    byId("health-chart").textContent = error.message;
    byId("insights-source").textContent = `Could not load dataset insights: ${error.message}`;
    byId("class-total").textContent = "—";
    byId("image-total").textContent = "—";
  }
}

async function refreshRetraining() {
  try {
    const status = await fetchJson("/api/retraining");
    byId("pending-total").textContent = formatNumber(status.pending_images);
    const running = status.state === "running";
    byId("retrain-dot").className = `status-dot ${running ? "" : status.state === "failed" ? "offline" : "online"}`;
    let text = running ? "Fine-tuning is running" : status.state === "completed" ? "Last run completed" : status.state === "failed" ? `Last run failed: ${status.error}` : "Ready for new examples";
    if (status.last_retrain && !running) text += ` · last run ${new Date(status.last_retrain).toLocaleString()}`;
    byId("retrain-status-text").textContent = text;
    byId("upload-button").disabled = running || selectedTrainingFiles.length === 0;
    byId("retrain-button").disabled = running || status.pending_images === 0;
    byId("training-files").disabled = running;
    byId("epochs").disabled = running;
    if (running) message(byId("retrain-message"), "Retraining is in progress. This page will refresh its status automatically.");
    else if (status.state === "failed") message(byId("retrain-message"), status.error || "Retraining failed.", true);
    else if (status.state === "completed" && status.pending_images === 0 && uploadedCount > 0) {
      uploadedCount = 0;
      selectedTrainingFiles = [];
      byId("training-files").value = "";
      byId("training-preview").textContent = "No training images selected";
      message(byId("retrain-message"), "Retraining completed and the new model is active.");
      byId("retrain-button").disabled = true;
      loadHealth();
    }
  } catch {
    byId("retrain-status-text").textContent = "Could not read retraining status";
  }
}

byId("prediction-file").addEventListener("change", (event) => {
  const file = event.target.files[0];
  byId("prediction-filename").textContent = file ? file.name : "No image selected";
  byId("predict-button").disabled = !file;
  message(byId("prediction-message"), "");
});

byId("predict-button").addEventListener("click", async () => {
  const file = byId("prediction-file").files[0];
  if (!file) return;
  const button = byId("predict-button");
  button.disabled = true;
  button.textContent = "Analyzing image…";
  message(byId("prediction-message"), "");
  updateLatestPrediction(null, "loading");
  const form = new FormData();
  form.append("file", file);
  try {
    const result = await fetchJson("/api/predict", { method: "POST", body: form });
    const container = byId("prediction-result");
    container.replaceChildren();
    const content = document.createElement("div");
    content.className = "prediction-content";
    const image = document.createElement("img");
    image.src = URL.createObjectURL(file);
    image.alt = "Uploaded plant leaf";
    const details = document.createElement("div");
    const pct = `${(result.confidence * 100).toFixed(1)}%`;
    const crop = document.createElement("p");
    crop.className = "result-crop";
    crop.textContent = `Predicted crop: ${result.crop}`;
    const status = document.createElement("div");
    status.className = `diagnosis-status ${result.is_healthy ? "is-healthy" : "is-diseased"}`;
    status.textContent = result.is_healthy ? "LIKELY HEALTHY" : "LIKELY INFECTED";
    const heading = document.createElement("h3");
    heading.textContent = result.condition || "Unknown condition";
    const scoreLabel = result.confidence < 0.7 ? "Low model score" : result.confidence < 0.9 ? "Moderate model score" : "High model score";
    const score = document.createElement("div");
    score.className = "confidence-row";
    score.innerHTML = `<span>${scoreLabel}</span><strong>${pct}</strong>`;
    const track = document.createElement("div");
    track.className = "confidence-track";
    const fill = document.createElement("div");
    fill.className = "confidence-fill";
    fill.style.width = `${Math.min(result.confidence * 100, 100)}%`;
    track.append(fill);
    const warning = document.createElement("p");
    warning.className = "prediction-warning";
    if (result.confidence < 0.7) {
      warning.textContent = "Low score: treat this as an uncertain suggestion, not a confirmed diagnosis.";
    } else if (result.confidence < 0.9) {
      warning.textContent = "Check the alternative predictions before relying on this result.";
    }

    const differentCrop = result.top_k.find((item) =>
      readableCrop(item.class) !== result.crop && item.confidence >= 0.1
    );
    if (differentCrop) {
      warning.textContent = `Uncertain crop: the model also considered ${readableCrop(differentCrop.class)} (${(differentCrop.confidence * 100).toFixed(1)}%). Verify the crop before relying on the disease label.`;
      warning.classList.add("prediction-warning-strong");
    }

    const resultLabel = document.createElement("p");
    resultLabel.className = "result-label";
    resultLabel.textContent = "MODEL DIAGNOSIS";
    const topK = document.createElement("div");
    topK.className = "top-k";
    const alternativesLabel = document.createElement("p");
    alternativesLabel.className = "alternatives-label";
    alternativesLabel.textContent = "Other possible matches";
    for (const item of result.top_k.filter((candidate) => candidate.class !== result.predicted_class)) {
      const row = document.createElement("div");
      const label = document.createElement("span");
      label.textContent = readableLabel(item.class);
      const confidence = document.createElement("span");
      confidence.textContent = `${(item.confidence * 100).toFixed(1)}%`;
      row.append(label, confidence);
      topK.append(row);
    }
    details.append(status, resultLabel, heading, crop, score, track);
    if (warning.textContent) details.append(warning);
    details.append(alternativesLabel, topK);
    content.append(image, details);
    container.append(content);
    updateLatestPrediction(result);
  } catch (error) {
    message(byId("prediction-message"), error.message, true);
    updateLatestPrediction(null, "error");
  } finally {
    button.disabled = false;
    button.innerHTML = 'Analyze image <span>→</span>';
  }
});

byId("training-files").addEventListener("change", (event) => {
  selectedTrainingFiles = [...event.target.files].filter((file) => IMAGE_TYPES.has(`.${file.name.split(".").pop().toLowerCase()}`));
  uploadedCount = 0;
  const classes = new Set(selectedTrainingFiles.map((file) => file.webkitRelativePath.split("/").slice(-2, -1)[0]).filter(Boolean));
  byId("training-preview").textContent = selectedTrainingFiles.length
    ? `${selectedTrainingFiles.length} image(s) across ${classes.size} class folder(s): ${[...classes].slice(0, 3).join(", ")}${classes.size > 3 ? "…" : ""}`
    : "No supported images found. Select a folder containing labeled class folders.";
  byId("upload-button").disabled = selectedTrainingFiles.length === 0;
  byId("retrain-button").disabled = true;
  message(
    byId("retrain-message"),
    selectedTrainingFiles.length
      ? "Folder selected. Click “Upload labeled images” first; retraining unlocks after the upload succeeds."
      : "",
  );
});

byId("upload-button").addEventListener("click", async () => {
  const button = byId("upload-button");
  button.disabled = true;
  button.textContent = "Uploading and validating…";
  const form = new FormData();
  for (const file of selectedTrainingFiles) {
    const parts = file.webkitRelativePath.split("/");
    const label = parts.length >= 2 ? parts[parts.length - 2] : "";
    form.append("files", file, file.name);
    form.append("labels", label);
  }
  try {
    const result = await fetchJson("/api/uploads", { method: "POST", body: form });
    uploadedCount = result.uploaded;
    selectedTrainingFiles = [];
    byId("training-files").value = "";
    byId("training-preview").textContent = `${result.uploaded} images saved for retraining.`;
    message(byId("retrain-message"), `${result.uploaded} labeled image(s) validated and saved.`);
    byId("retrain-button").disabled = false;
    await refreshRetraining();
  } catch (error) {
    message(byId("retrain-message"), error.message, true);
  } finally {
    button.textContent = "Upload labeled images";
    button.disabled = false;
  }
});

byId("retrain-button").addEventListener("click", async () => {
  const button = byId("retrain-button");
  button.disabled = true;
  try {
    const epochs = Number(byId("epochs").value);
    await fetchJson(`/api/retrain?epochs=${encodeURIComponent(epochs)}`, { method: "POST" });
    message(byId("retrain-message"), "Retraining started. Keep this page open to follow the run.");
    await refreshRetraining();
  } catch (error) {
    message(byId("retrain-message"), error.message, true);
    button.disabled = false;
  }
});

loadHealth();
loadInsights();
refreshRetraining();
setInterval(refreshRetraining, 5000);
