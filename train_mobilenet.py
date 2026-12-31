
import os
import json
import tensorflow as tf
import matplotlib.pyplot as plt

from tensorflow.keras import layers, models
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from tensorflow.keras.callbacks import EarlyStopping

# =====================================
# 1. Configuration
# =====================================

TRAIN_DIR = "fruit_data/train"
TEST_DIR = "fruit_data/test"

IMG_SIZE = (160, 160)
BATCH_SIZE = 16
EPOCHS = 15
SEED = 42

# =====================================
# 2. Load Training Dataset
# =====================================

train_ds = tf.keras.utils.image_dataset_from_directory(
    TRAIN_DIR,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    validation_split=0.20,
    subset="training",
    seed=SEED
)

val_ds = tf.keras.utils.image_dataset_from_directory(
    TRAIN_DIR,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    validation_split=0.20,
    subset="validation",
    seed=SEED
)

class_names = train_ds.class_names
num_classes = len(class_names)

print("Classes:", class_names)

# =====================================
# 3. Load Test Dataset
# =====================================

test_ds = tf.keras.utils.image_dataset_from_directory(
    TEST_DIR,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    shuffle=False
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
# 5. MobileNetV2 Base Model
# =====================================

base_model = MobileNetV2(
    weights="imagenet",
    include_top=False,
    input_shape=(160, 160, 3)
)

# Freeze pretrained layers
base_model.trainable = False

# =====================================
# 6. Build Transfer Learning Model
# =====================================

inputs = layers.Input(shape=(160, 160, 3))

x = augmentation(inputs)

x = preprocess_input(x)

x = base_model(x, training=False)

x = layers.GlobalAveragePooling2D()(x)

x = layers.Dense(
    128,
    activation="relu"
)(x)

x = layers.Dropout(0.35)(x)

outputs = layers.Dense(
    num_classes,
    activation="softmax"
)(x)

model = models.Model(
    inputs,
    outputs
)

# =====================================
# 7. Compile
# =====================================

model.compile(
    optimizer=tf.keras.optimizers.Adam(0.001),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()

# =====================================
# 8. Training
# =====================================

early_stop = EarlyStopping(
    monitor="val_loss",
    patience=4,
    restore_best_weights=True
)

history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS,
    callbacks=[early_stop]
)

# =====================================
# 9. Save Model
# =====================================

os.makedirs("model", exist_ok=True)

model.save("model/fruit_detector_v2.keras")

with open("model/class_names.json", "w") as f:
    json.dump(class_names, f)

print("\nModel V2 Saved Successfully!")

# =====================================
# 10. Training Graph
# =====================================

plt.figure(figsize=(10, 5))

plt.plot(
    history.history["accuracy"],
    label="Train Accuracy"
)

plt.plot(
    history.history["val_accuracy"],
    label="Validation Accuracy"
)

plt.title("MobileNetV2 Accuracy")

plt.xlabel("Epoch")
plt.ylabel("Accuracy")

plt.legend()
plt.savefig("model/v2_accuracy.png")
plt.show()

# =====================================
# 11. Test Evaluation
# =====================================

test_ds = test_ds.map(
    lambda x, y: (preprocess_input(x), y)
)

loss, accuracy = model.evaluate(test_ds)

print("\n========== V2 TEST RESULT ==========")

print(f"Test Loss: {loss:.4f}")
print(f"Test Accuracy: {accuracy * 100:.2f}%")

print("===================================")
