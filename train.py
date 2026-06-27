from load_data import load_ptbxl, load_mitbih
from preprocess import preprocess_data
from model import build_model
import numpy as np
import matplotlib.pyplot as plt

print(" Loading PTB-XL...")
X_ptb, y_ptb = load_ptbxl(2000)

print(" Loading MIT-BIH...")
X_mit, y_mit = load_mitbih(1000)

# Combine datasets
print(" Combining datasets...")
X = X_ptb + X_mit
y = y_ptb + y_mit

print(" Preprocessing data...")
X, y = preprocess_data(X, y)

print(" Building model...")
model = build_model()

print(" Training model...")

history = model.fit(
    X, y,
    epochs=10,
    batch_size=32,
    validation_split=0.2
)

# Save model
model.save("model.h5")

# Print final accuracy
train_acc = history.history['accuracy'][-1]
val_acc = history.history['val_accuracy'][-1]

print("\n Final Training Accuracy:", train_acc)
print(" Final Validation Accuracy:", val_acc)

#  Plot accuracy graph (ONLY ONCE)
plt.figure()
plt.plot(history.history['accuracy'], label='Train Accuracy')
plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
plt.xlabel("Epochs")
plt.ylabel("Accuracy")
plt.title("Model Accuracy")
plt.legend()
plt.show()

print("\n Training complete! Model saved as model.h5")