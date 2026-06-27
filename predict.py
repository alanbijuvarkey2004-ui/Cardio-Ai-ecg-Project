import numpy as np
from tensorflow.keras.models import load_model

model = load_model("model.h5")

labels = {
    0: "Normal",
    1: "Myocardial Infarction",
    2: "ST Abnormality",
    3: "Hypertrophy",
    4: "Arrhythmia"
}

def predict_ecg(signal):
    signal = signal.reshape(1, 500, 1)
    pred = model.predict(signal)
    return labels[np.argmax(pred)]