import tensorflow as tf
import numpy as np
import cv2
from tensorflow.keras.preprocessing.image import ImageDataGenerator

# ---------------- CONFIG ----------------
MODEL_PATH = "models/dr_binary_model.h5"
DATA_DIR = "data/binary"
IMG_SIZE = 224
BATCH_SIZE = 16

# ---------------- LOAD MODEL ----------------
model = tf.keras.models.load_model(MODEL_PATH)

# ---------------- PREPROCESS ----------------
def preprocess_retina(img):
    img = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    clahe = cv2.createCLAHE(2.0, (8, 8))
    img = clahe.apply(img)
    img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    return img

# ---------------- DATA GENERATOR ----------------
datagen = ImageDataGenerator(rescale=1.0 / 255)

test_gen = datagen.flow_from_directory(
    DATA_DIR,
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode="binary",
    shuffle=False
)

def wrapped_generator(generator):
    while True:
        x, y = next(generator)
        x = np.array([
            preprocess_retina((img * 255).astype("uint8")) for img in x
        ])
        x = x / 255.0
        yield x, y

# ---------------- EVALUATE ----------------
loss, accuracy = model.evaluate(
    wrapped_generator(test_gen),
    steps=len(test_gen)
)

print("✅ Test Accuracy:", accuracy)
