
import os
import tensorflow as tf
import matplotlib.pyplot as plt
import numpy as np

from tensorflow.keras import layers, models
from tensorflow.keras.callbacks import EarlyStopping

# =====================================
# 1. Configuration
# =====================================

TRAIN_DIR = "fruit_data/train"
TEST_DIR = "fruit_data/test"

IMG_SIZE = (128, 128)
BATCH_SIZE = 16
EPOCHS = 20

SEED = 42

# =====================================
# 2. Load Dataset
# =====================================

train_ds = tf.keras.utils.image_dataset_from_directory(
    TRAIN_DIR,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    seed=SEED
)

test_ds = tf.keras.utils.image_dataset_from_directory(
    TEST_DIR,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    shuffle=False
)

class_names = train_ds.class_names

print("\nClasses:", class_names)

# =====================================
# 3. Normalize Images
# =====================================

normalization = layers.Rescaling(1.0 / 255)

train_ds = train_ds.map(
    lambda x, y: (normalization(x), y)
)

test_ds = test_ds.map(
    lambda x, y: (normalization(x), y)
)

# =====================================
# 4. Data Augmentation
# =====================================

augmentation = models.Sequential([
    layers.RandomFlip("horizontal"),
    layers.RandomRotation(0.08),
    layers.RandomZoom(0.10)
])

# =====================================
# 5. CNN Model
# =====================================

model = models.Sequential([

    layers.Input(shape=(128, 128, 3)),

    augmentation,

    # CNN Block 1
    layers.Conv2D(
        32, (3, 3),
        activation="relu",
        padding="same"
    ),
    layers.MaxPooling2D((2, 2)),

    # CNN Block 2
    layers.Conv2D(
        64, (3, 3),
        activation="relu",
        padding="same"
    ),
    layers.MaxPooling2D((2, 2)),

    # CNN Block 3
    layers.Conv2D(
        128, (3, 3),
        activation="relu",
        padding="same"
    ),
    layers.MaxPooling2D((2, 2)),

    # Feature Extraction
    layers.Flatten(),

    layers.Dense(128, activation="relu"),

    layers.Dropout(0.4),

    # Output Layer
    layers.Dense(
        len(class_names),
        activation="softmax"
    )
])

# =====================================
# 6. Compile Model
# =====================================

model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()

# =====================================
# 7. Training
# =====================================

early_stop = EarlyStopping(
    monitor="val_loss",
    patience=4,
    restore_best_weights=True
)

history = model.fit(
    train_ds,
    epochs=EPOCHS,
    validation_data=test_ds,
    callbacks=[early_stop]
)

# =====================================
# 8. Save Model
# =====================================

os.makedirs("model", exist_ok=True)

model.save("model/fruit_detector.keras")

print("\nModel saved successfully!")

# =====================================
# 9. Accuracy Graph
# =====================================

plt.figure(figsize=(10, 5))

plt.plot(
    history.history["accuracy"],
    label="Training Accuracy"
)

plt.plot(
    history.history["val_accuracy"],
    label="Validation Accuracy"
)

plt.title("CNN Model Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")

plt.legend()
plt.savefig("model/accuracy.png")
plt.show()

# =====================================
# 10. Loss Graph
# =====================================

plt.figure(figsize=(10, 5))

plt.plot(
    history.history["loss"],
    label="Training Loss"
)

plt.plot(
    history.history["val_loss"],
    label="Validation Loss"
)

plt.title("CNN Model Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")

plt.legend()
plt.savefig("model/loss.png")
plt.show()

print("\nTraining completed!")
