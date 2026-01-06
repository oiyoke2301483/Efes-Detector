import os
import pandas as pd
import numpy as np
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.model_selection import train_test_split
from model import build_model

# Download FER2013 dataset (assuming it's available; in practice, download from Kaggle or source)
# For demo, assume fer2013.csv is in the project root (you need to download it manually)

def load_fer2013(csv_path='fer2013.csv'):
    if not os.path.exists(csv_path):
        print(f"Download FER2013 dataset to {csv_path}. From https://www.kaggle.com/datasets/msambare/fer2013")
        return None, None
    df = pd.read_csv(csv_path)
    df['pixels'] = df['pixels'].apply(lambda x: np.array(x.split(), dtype='float32').reshape(48, 48, 1))
    return df, df['emotion'].unique()

def preprocess_data(df):
    X = np.stack(df['pixels'].values)
    X = np.repeat(X, 3, axis=-1)  # Convert to 3 channels
    X = X / 255.0
    y = pd.get_dummies(df['emotion']).values
    return X, y

if __name__ == '__main__':
    df, emotions = load_fer2013()
    if df is None:
        print("Dataset not found. Skipping training.")
        exit()
    X, y = preprocess_data(df)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    datagen = ImageDataGenerator(rotation_range=10, width_shift_range=0.1, height_shift_range=0.1, horizontal_flip=True)
    datagen.fit(X_train)

    model = build_model(num_classes=len(emotions))
    model.fit(datagen.flow(X_train, y_train, batch_size=32), epochs=5, validation_data=(X_test, y_test))
    model.save(os.path.join('models', 'model.h5'))
    print("Model trained and saved.")