import tensorflow as tf
import numpy as np
import os
from tensorflow.keras.preprocessing import image

# Path to saved model
MODEL_PATH = "model/crop_disease_model.h5"

# Path to dataset (same as training)
DATASET_PATH = "dataset/plantvillage dataset/color"

# Image settings
IMG_HEIGHT = 224
IMG_WIDTH = 224

# Load trained model
model = tf.keras.models.load_model(MODEL_PATH)

# Load class names from dataset folders
class_names = sorted(os.listdir(DATASET_PATH))

# Load test image
img = image.load_img("test_leaf.jpg", target_size=(IMG_HEIGHT, IMG_WIDTH))
img_array = image.img_to_array(img)
img_array = img_array / 255.0
img_array = np.expand_dims(img_array, axis=0)

# Predict
predictions = model.predict(img_array)
predicted_index = np.argmax(predictions)
predicted_disease = class_names[predicted_index]

# Output
print("Predicted disease:", predicted_disease)

