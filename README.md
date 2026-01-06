# STUDENTS-SURNAME_MAT.NO_EMOTION_DETECTION_WEB_APP

This project is an emotion detection web app (image upload or live webcam capture).

## Dataset
- Use FER2013: Download `fer2013.csv` from [Kaggle](https://www.kaggle.com/datasets/msambare/fer2013) and place in project root.
- Emotions: angry, disgust, fear, happy, sad, surprise, neutral.

## Training
Run `python train_model.py` after placing the dataset.

Quick start (PowerShell):

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python init_db.py
python train_model.py  # Optional, for real model
$env:FLASK_APP="app.py"; flask run
```

- `app.py` — Flask backend
- `model.py` — model builder (MobileNetV2 transfer learning)
- `templates/` — HTML files
- `static/` — CSS + uploads
- `models/` — place your trained `model.h5` here
- `database.db` — SQLite DB (created by `init_db.py`)

Init DB:

```powershell
python init_db.py
```

Training notes:
- Use FER2013 or another emotion dataset.
- Preprocess faces (crop) and train with `model.py` helper.

Deployment:
- Recommended: Render, Railway, or Hugging Face Spaces (if using Gradio)

