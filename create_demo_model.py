import os
from model import build_model

# Build and save a demo model (random weights, not trained)
model = build_model(num_classes=7, input_shape=(224, 224, 3))
model.save(os.path.join(os.path.dirname(__file__), 'models', 'model.h5'))
print('Demo model saved to models/model.h5')