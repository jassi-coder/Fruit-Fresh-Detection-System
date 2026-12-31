
import tensorflow as tf
import numpy as np
import json
import os

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)

import matplotlib.pyplot as plt

# ==========================================
# PATHS
# ==========================================

MODEL_PATH = "model/fruit_detector_v2.keras"
CLASS_NAMES_PATH = "model/class_names.json"
TEST_DIR = "fruit_data/test"

IMAGE_SIZE = (160, 160)
BATCH_SIZE = 32

# ==========================================
# LOAD MODEL
# ==========================================

print("\nLoading Trained Model...")

model = tf.keras.models.load_model(
    MODEL_PATH
)

print("Model Loaded Successfully!")

# ==========================================
# LOAD CLASS NAMES
# ==========================================

with open(CLASS_NAMES_PATH, "r") as f:
    class_names = json.load(f)

print("\nModel Classes:")

for i, name in enumerate(class_names):
    print(i, ":", name)

# ==========================================
# LOAD TEST DATASET
# ==========================================

print("\nLoading Test Dataset...")

test_dataset = tf.keras.utils.image_dataset_from_directory(
    TEST_DIR,
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    shuffle=False
)

dataset_class_names = test_dataset.class_names

print("\nDataset Classes:")
print(dataset_class_names)

# Verify class mapping

if dataset_class_names != class_names:
    raise ValueError(
        "ERROR: Dataset class order and model class order do not match!\n"
        f"Dataset: {dataset_class_names}\n"
        f"Model:   {class_names}"
    )

# ==========================================
# PREDICTIONS
# ==========================================

print("\nPredicting Test Images...")

y_true = []
y_pred = []

for images, labels in test_dataset:

    predictions = model.predict(
        images,
        verbose=0
    )

    predicted_indices = np.argmax(
        predictions,
        axis=1
    )

    y_true.extend(
        labels.numpy()
    )

    y_pred.extend(
        predicted_indices
    )

y_true = np.array(y_true)
y_pred = np.array(y_pred)

# ==========================================
# ACCURACY
# ==========================================

accuracy = accuracy_score(
    y_true,
    y_pred
)

print("\n========== MODEL ACCURACY ==========")

print(
    f"Accuracy: {accuracy * 100:.2f}%"
)

print(
    f"Correct Predictions: {np.sum(y_true == y_pred)}"
)

print(
    f"Incorrect Predictions: {np.sum(y_true != y_pred)}"
)

print(
    f"Total Test Images: {len(y_true)}"
)

# ==========================================
# PRECISION / RECALL / F1 SCORE
# ==========================================

print("\n========== CLASSIFICATION REPORT ==========")

report = classification_report(
    y_true,
    y_pred,
    labels=list(range(len(class_names))),
    target_names=class_names,
    digits=4,
    zero_division=0
)

print(report)

# ==========================================
# CONFUSION MATRIX
# ==========================================

print("\n========== CONFUSION MATRIX ==========")

cm = confusion_matrix(
    y_true,
    y_pred,
    labels=list(range(len(class_names)))
)

print(cm)

# ==========================================
# DISPLAY CONFUSION MATRIX
# ==========================================

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=class_names
)

disp.plot(
    cmap="Greens",
    xticks_rotation=45
)

plt.title("Fruit Type Classification - Confusion Matrix")

plt.tight_layout()

plt.savefig(
    "confusion_matrix.png",
    dpi=300
)

plt.show()

# ==========================================
# SAVE REPORT
# ==========================================

with open("evaluation_report.txt", "w") as f:

    f.write("Fruit Type Classification Model Evaluation\n\n")

    f.write(
        f"Accuracy: {accuracy * 100:.2f}%\n\n"
    )

    f.write(
        f"Correct Predictions: {np.sum(y_true == y_pred)}\n"
    )

    f.write(
        f"Incorrect Predictions: {np.sum(y_true != y_pred)}\n"
    )

    f.write(
        f"Total Images: {len(y_true)}\n\n"
    )

    f.write("Classification Report:\n\n")

    f.write(report)

    f.write("\nConfusion Matrix:\n\n")

    f.write(str(cm))

print("\nEvaluation Completed!")

print("Report Saved: evaluation_report.txt")

print("Confusion Matrix Saved: confusion_matrix.png")
