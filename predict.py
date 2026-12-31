
import tensorflow as tf
import numpy as np
from PIL import Image

# Load trained model
model = tf.keras.models.load_model(
    "model/fruit_detector.keras"
)

# Classes in training order
class_names = [
    "fresh_apple",
    "fresh_banana",
    "fresh_orange",
    "rotten_apple",
    "rotten_banana",
    "rotten_orange"
]

# Take image path from user
image_path = input("Enter fruit image path: ")

# Load and preprocess image
img = Image.open(image_path).convert("RGB")
img = img.resize((128, 128))

img_array = np.array(img) / 255.0

img_array = np.expand_dims(img_array, axis=0)

# Predict
prediction = model.predict(img_array)

predicted_index = np.argmax(prediction[0])

predicted_class = class_names[predicted_index]

confidence = prediction[0][predicted_index] * 100

# Display result
print("\n========== RESULT ==========")

print("Fruit Condition:", predicted_class)

print(f"Confidence: {confidence:.2f}%")

print("===========================")
