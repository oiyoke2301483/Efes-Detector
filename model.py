import os
from tensorflow.keras import layers, models
from tensorflow.keras.applications import MobileNetV2


def build_model(num_classes=7, input_shape=(224, 224, 3)):
    base = MobileNetV2(include_top=False, input_shape=input_shape, weights=None)  # No pretrained weights for demo
    base.trainable = False
    x = base.output
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.3)(x)
    x = layers.Dense(128, activation='relu')(x)
    x = layers.Dropout(0.2)(x)
    outputs = layers.Dense(num_classes, activation='softmax')(x)
    model = models.Model(inputs=base.input, outputs=outputs)
    model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
    return model


if __name__ == '__main__':
    print('This file contains helper functions to build and train the model.')
    print('Use this module from a separate training script or notebook.')
