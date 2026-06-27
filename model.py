import tensorflow as tf
from tensorflow.keras import layers, models

def build_model():
    inputs = layers.Input(shape=(500, 1))

    # --- Feature Extraction (CNN) ---
    x = layers.Conv1D(64, 5, activation='relu', padding='same')(inputs)
    x = layers.MaxPooling1D(2)(x)
    
    x = layers.Conv1D(128, 3, activation='relu', padding='same')(x)
    x = layers.MaxPooling1D(2)(x)

    # --- The "Attention" Mechanism (Research Novelty) ---
    # This simulates the "A" in FAC-CNN
    attention = layers.MultiHeadAttention(num_heads=4, key_dim=4)(x, x)
    x = layers.Add()([x, attention]) # Residual Connection
    x = layers.LayerNormalization()(x)

    # --- Capsule Simulation & Classification ---
    x = layers.GlobalAveragePooling1D()(x)
    x = layers.Dense(128, activation='relu')(x)
    x = layers.Dropout(0.3)(x)
    
    outputs = layers.Dense(5, activation='softmax')(x)

    model = models.Model(inputs, outputs)
    model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
    
    return model