import tensorflow as tf
from tensorflow.keras import layers, models

def build_model(input_shape=(32, 32, 3), num_classes=10):
    model = models.Sequential([
        layers.Input(shape=input_shape),
        
        # Block 1: 2 Convs -> Pool
        layers.Conv2D(32, (3, 3), activation='relu', padding='same'),
        layers.Conv2D(32, (3, 3), activation='relu', padding='same'),
        layers.SpatialDropout2D(0.2),
        layers.MaxPooling2D((2, 2)),
        
        # Block 2: 2 Convs -> Pool
        layers.Conv2D(64, (3, 3), activation='relu', padding='same'),
        layers.Conv2D(64, (3, 3), activation='relu', padding='same'),
        layers.SpatialDropout2D(0.3),
        layers.MaxPooling2D((2, 2)),
        
        # Fully Connected Head
        layers.Flatten(),
        layers.Dense(128, activation='relu'),
        layers.Dropout(0.4),
        layers.Dense(num_classes, activation='softmax')
    ])
    return model

if __name__ == '__main__':
    model = build_model()
    model.summary()