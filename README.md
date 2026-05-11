# Soil Analyzer

A web app that classifies soil from an image and recommends crops, fertilizers, and estimated yield.

## Setup

```bash
pip install -r requirements.txt
python train_model.py
python app.py
```

Open `http://127.0.0.1:5000`

## Usage

1. Upload a soil image
2. Enter temperature and rainfall
3. Get crop and fertilizer recommendations

## Soil Types Supported

- Black Soil
- Red Soil
- Sandy Soil
- Clay Soil

## Stack

- Python, Flask, OpenCV, scikit-learn
