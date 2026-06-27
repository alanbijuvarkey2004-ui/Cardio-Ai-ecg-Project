import numpy as np
from scipy.signal import resample

# Normalize ECG
def normalize(signal):
    signal = (signal - np.mean(signal)) / (np.std(signal) + 1e-8)
    return signal

# Resample ECG to fixed length
def resample_signal(signal, target_length=500):
    return resample(signal, target_length)

# Convert labels (simplified)
def encode_label(label):
    if isinstance(label, str):
        if "MI" in label:
            return 1
        elif "ST" in label:
            return 2
        elif "HYP" in label:
            return 3
        else:
            return 0
    return label

# Full preprocessing
def preprocess_data(X, y):
    X_processed = []
    y_processed = []

    for signal, label in zip(X, y):
        signal = resample_signal(signal, 500)
        signal = normalize(signal)

        X_processed.append(signal)
        y_processed.append(encode_label(str(label)))

    X_processed = np.array(X_processed)
    y_processed = np.array(y_processed)

    # reshape for CNN
    X_processed = X_processed.reshape(-1, 500, 1)

    return X_processed, y_processed