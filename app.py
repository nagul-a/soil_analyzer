import os, pickle
import numpy as np
import cv2
from flask import Flask, render_template, request, redirect, url_for
from werkzeug.utils import secure_filename

app = Flask(__name__)
app.config["UPLOAD_FOLDER"] = os.path.join("static", "uploads")
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024  # 16 MB
ALLOWED_EXT = {"jpg", "jpeg", "png", "bmp", "webp"}
IMG_SIZE = (224, 224)

# ── Knowledge base ────────────────────────────────────────────────────────────
SOIL_INFO = {
    "Black Soil": {
        "crops":       ["Cotton", "Wheat", "Sorghum", "Sunflower"],
        "fertilizers": ["Urea", "DAP (Di-Ammonium Phosphate)", "Potassium Chloride"],
        "description": "Rich in clay minerals, high moisture retention, ideal for dry-land farming.",
    },
    "Red Soil": {
        "crops":       ["Groundnut", "Millets", "Tobacco", "Pulses"],
        "fertilizers": ["Compost", "Potash", "Lime (to correct acidity)"],
        "description": "Iron-rich, well-drained, slightly acidic — suited for drought-resistant crops.",
    },
    "Sandy Soil": {
        "crops":       ["Watermelon", "Coconut", "Cashew", "Sweet Potato"],
        "fertilizers": ["Organic Manure", "Green Manure", "Slow-release NPK"],
        "description": "Low water retention, fast-draining — best for root crops and drought-tolerant plants.",
    },
    "Clay Soil": {
        "crops":       ["Rice", "Paddy", "Jute", "Sugarcane"],
        "fertilizers": ["Nitrogen Fertilizers", "Phosphorus", "Gypsum (to improve drainage)"],
        "description": "High nutrient content, poor drainage — excellent for water-intensive crops.",
    },
}

CROP_TEMP = {
    "Cotton":      {"range": "21–30°C", "optimal": 25},
    "Wheat":       {"range": "10–25°C", "optimal": 18},
    "Sorghum":     {"range": "25–35°C", "optimal": 30},
    "Sunflower":   {"range": "20–30°C", "optimal": 25},
    "Groundnut":   {"range": "25–35°C", "optimal": 30},
    "Millets":     {"range": "26–35°C", "optimal": 30},
    "Tobacco":     {"range": "20–30°C", "optimal": 25},
    "Pulses":      {"range": "20–30°C", "optimal": 25},
    "Watermelon":  {"range": "22–35°C", "optimal": 28},
    "Coconut":     {"range": "27–35°C", "optimal": 30},
    "Cashew":      {"range": "24–35°C", "optimal": 28},
    "Sweet Potato":{"range": "20–30°C", "optimal": 25},
    "Rice":        {"range": "20–27°C", "optimal": 24},
    "Paddy":       {"range": "20–27°C", "optimal": 24},
    "Jute":        {"range": "24–37°C", "optimal": 30},
    "Sugarcane":   {"range": "20–35°C", "optimal": 28},
}

# ── Load models ───────────────────────────────────────────────────────────────
def load_models():
    soil_data  = pickle.load(open("model_soil.pkl",  "rb"))
    yield_data = pickle.load(open("model_yield.pkl", "rb"))
    return (soil_data["model"],  soil_data["label_encoder"],
            yield_data["model"], yield_data["label_encoder"])

try:
    soil_model, soil_le, yield_model, yield_le = load_models()
    print("Models loaded successfully.")
except FileNotFoundError:
    print("[ERROR] Model files not found. Run: python train_model.py")
    soil_model = soil_le = yield_model = yield_le = None

# ── Helpers ───────────────────────────────────────────────────────────────────
def allowed_file(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXT

def extract_features(img_path):
    img = cv2.imread(img_path)
    if img is None:
        return None
    img = cv2.resize(img, IMG_SIZE)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    features = []
    for ch in cv2.split(hsv):
        features += [ch.mean(), ch.std(), float(np.percentile(ch, 50))]
    return np.array(features, dtype=np.float32).reshape(1, -1)

def predict_yield(soil_name, temperature, rainfall):
    enc = int(yield_le.transform([str(soil_name)])[0])
    val = yield_model.predict([[enc, temperature, rainfall]])[0]
    return round(max(0.5, val), 2)

# ── Routes ────────────────────────────────────────────────────────────────────
@app.route("/", methods=["GET"])
def index():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    if soil_model is None:
        return "Models not loaded. Run <code>python train_model.py</code> first.", 500

    file = request.files.get("soil_image")
    if not file or file.filename == "":
        return redirect(url_for("index"))
    if not allowed_file(file.filename):
        return "Invalid file type. Please upload JPG/PNG.", 400

    filename  = secure_filename(file.filename)
    save_path = os.path.join(app.config["UPLOAD_FOLDER"], filename)
    file.save(save_path)

    features = extract_features(save_path)
    if features is None:
        return "Could not process image.", 400

    # Soil prediction
    soil_enc   = soil_model.predict(features)[0]
    soil_proba = soil_model.predict_proba(features)[0]
    soil_name  = str(soil_le.inverse_transform([soil_enc])[0])
    confidence = round(float(soil_proba.max()) * 100, 1)

    # User inputs
    temperature = float(request.form.get("temperature", 25))
    rainfall    = float(request.form.get("rainfall",    800))

    # Yield prediction
    est_yield = predict_yield(soil_name, temperature, rainfall)

    # Build crop temperature info
    info  = SOIL_INFO[soil_name]
    crops = info["crops"]
    crop_temps = {c: CROP_TEMP.get(c, {"range": "N/A", "optimal": 25}) for c in crops}

    return render_template(
        "result.html",
        image_path  = save_path.replace("\\", "/"),
        soil_name   = soil_name,
        confidence  = confidence,
        description = info["description"],
        crops       = crops,
        fertilizers = info["fertilizers"],
        crop_temps  = crop_temps,
        temperature = temperature,
        rainfall    = rainfall,
        est_yield   = est_yield,
    )

if __name__ == "__main__":
    os.makedirs(app.config["UPLOAD_FOLDER"], exist_ok=True)
    app.run(debug=True, port=5000)
