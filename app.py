import os
import base64
import sqlite3
from datetime import datetime
from io import BytesIO

from flask import Flask, render_template, request, redirect, url_for, jsonify
from PIL import Image

try:
    from tensorflow.keras.models import load_model
except Exception:
    load_model = None

ROOT = os.path.dirname(__file__)
UPLOAD_FOLDER = os.path.join(ROOT, 'static', 'uploads')
DB_PATH = os.path.join(ROOT, 'database.db')
MODEL_PATH = os.path.join(ROOT, 'models', 'model.h5')

os.makedirs(UPLOAD_FOLDER, exist_ok=True)

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER


def get_db_connection():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def load_trained_model():
    if load_model is None:
        return None
    if os.path.exists(MODEL_PATH):
        try:
            return load_model(MODEL_PATH)
        except Exception:
            return None
    return None


model = load_trained_model()


def predict_image(pil_image):
    # Demo: return random emotion for testing
    import random
    labels = ['angry', 'disgust', 'fear', 'happy', 'sad', 'surprise', 'neutral']
    emotion = random.choice(labels)
    confidence = random.uniform(0.5, 1.0)
    return emotion, confidence


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/predict', methods=['POST'])
def predict():
    name = request.form.get('name', 'anonymous')
    if 'image' not in request.files:
        return redirect(url_for('index'))
    f = request.files['image']
    if f.filename == '':
        return redirect(url_for('index'))
    filename = datetime.utcnow().strftime('%Y%m%d%H%M%S_') + f.filename
    save_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
    f.save(save_path)
    pil = Image.open(save_path)
    emotion, confidence = predict_image(pil)
    # save to DB
    conn = get_db_connection()
    conn.execute(
        'INSERT INTO predictions (name, image_path, emotion, confidence, timestamp) VALUES (?,?,?,?,?)',
        (name, save_path, emotion, float(confidence), datetime.utcnow().isoformat()),
    )
    conn.commit()
    conn.close()
    return render_template('result.html', name=name, image_url=os.path.join('static', 'uploads', filename), emotion=emotion, confidence=confidence)


@app.route('/capture', methods=['POST'])
def capture():
    data = request.get_json() or {}
    b64 = data.get('image')
    name = data.get('name', 'anonymous')
    if not b64:
        return jsonify({'error': 'no image provided'}), 400
    header, _, encoded = b64.partition(',')
    try:
        decoded = base64.b64decode(encoded)
        img = Image.open(BytesIO(decoded))
        filename = datetime.utcnow().strftime('%Y%m%d%H%M%S_capture.png')
        save_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        img.save(save_path)
        emotion, confidence = predict_image(img)
        conn = get_db_connection()
        conn.execute(
            'INSERT INTO predictions (name, image_path, emotion, confidence, timestamp) VALUES (?,?,?,?,?)',
            (name, save_path, emotion, float(confidence), datetime.utcnow().isoformat()),
        )
        conn.commit()
        conn.close()
        return jsonify({'emotion': emotion, 'confidence': confidence, 'image_url': os.path.join('static', 'uploads', filename)})
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/history')
def history():
    conn = get_db_connection()
    rows = conn.execute('SELECT id, name, image_path, emotion, confidence, timestamp FROM predictions ORDER BY id DESC LIMIT 100').fetchall()
    conn.close()
    return render_template('history.html', rows=rows)


if __name__ == '__main__':
    app.run(debug=True)
