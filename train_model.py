import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout
from tensorflow.keras.models import Model
import os
import json

DATASET_PATH = "dataset/plantvillage dataset/color"

IMG_HEIGHT = 224
IMG_WIDTH = 224
BATCH_SIZE = 32

# ✅ TRAIN DATA (WITH AUGMENTATION)
train_datagen = ImageDataGenerator(
    rescale=1./255,
    validation_split=0.2,
    rotation_range=25,
    zoom_range=0.25,
    shear_range=0.2,
    horizontal_flip=True,
    brightness_range=[0.7,1.3],
    fill_mode="nearest"
)

# ✅ VALIDATION DATA (NO AUGMENTATION)
val_datagen = ImageDataGenerator(
    rescale=1./255,
    validation_split=0.2
)

train_data = train_datagen.flow_from_directory(
    DATASET_PATH,
    target_size=(IMG_HEIGHT, IMG_WIDTH),
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    subset='training'
)

val_data = val_datagen.flow_from_directory(
    DATASET_PATH,
    target_size=(IMG_HEIGHT, IMG_WIDTH),
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    subset='validation'
)

# ✅ LOAD MOBILE NET
base_model = MobileNetV2(
    input_shape=(IMG_HEIGHT, IMG_WIDTH, 3),
    include_top=False,
    weights='imagenet'
)

# Freeze base layers
for layer in base_model.layers:
    layer.trainable = False

# Add custom layers
x = base_model.output
x = GlobalAveragePooling2D()(x)
x = Dense(256, activation='relu')(x)
x = Dropout(0.5)(x)
predictions = Dense(train_data.num_classes, activation='softmax')(x)

model = Model(inputs=base_model.input, outputs=predictions)

model.compile(
    optimizer='adam',
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

# ✅ TRAIN
history = model.fit(
    train_data,
    validation_data=val_data,
    epochs=5
)

# ✅ CREATE MODEL FOLDER
if not os.path.exists("model"):
    os.makedirs("model")

# ✅ SAVE MODEL
model.save("model/crop_disease_model.h5")
print("Model saved successfully!")

# ✅ SAVE CLASS INDEX
with open("model/class_indices.json", "w") as f:
    json.dump(train_data.class_indices, f)

print("Class indices saved successfully!")
