import os
import json
import numpy as np
import tensorflow as tf

from tensorflow.keras.applications import VGG16
from tensorflow.keras.applications.vgg16 import preprocess_input
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Input, Flatten, Dense, Dropout
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.utils import (
    image_dataset_from_directory,
    load_img,
    img_to_array
)

from sklearn.metrics import classification_report, confusion_matrix


# ==============================
# DATASET PATH
# ==============================

TRAIN_DIR = r"D:\FDS CA2\Dataset\Training"
TEST_DIR = r"D:\FDS CA2\Dataset\Testing"


# ==============================
# SETTINGS
# ==============================

IMAGE_SIZE = 128
BATCH_SIZE = 20
EPOCHS = 10
SEED = 42


# Fixed class order
CLASS_NAMES = [
    "notumor",
    "glioma",
    "meningioma",
    "pituitary"
]


# ==============================
# CHECK DATASET
# ==============================

if not os.path.exists(TRAIN_DIR):
    print("Training folder not found:")
    print(TRAIN_DIR)
    exit()

if not os.path.exists(TEST_DIR):
    print("Testing folder not found:")
    print(TEST_DIR)
    exit()


print("Training folder found")
print("Testing folder found")

print("\nClass Mapping:")

for index, name in enumerate(CLASS_NAMES):
    print(index, "=", name)


# ==============================
# LOAD TRAINING DATA
# ==============================

train_ds = image_dataset_from_directory(
    TRAIN_DIR,
    labels="inferred",
    label_mode="int",
    class_names=CLASS_NAMES,
    validation_split=0.20,
    subset="training",
    seed=SEED,
    image_size=(IMAGE_SIZE, IMAGE_SIZE),
    batch_size=BATCH_SIZE,
    shuffle=True
)


# ==============================
# LOAD VALIDATION DATA
# ==============================

val_ds = image_dataset_from_directory(
    TRAIN_DIR,
    labels="inferred",
    label_mode="int",
    class_names=CLASS_NAMES,
    validation_split=0.20,
    subset="validation",
    seed=SEED,
    image_size=(IMAGE_SIZE, IMAGE_SIZE),
    batch_size=BATCH_SIZE,
    shuffle=False
)


# ==============================
# LOAD TESTING DATA
# ==============================

test_ds = image_dataset_from_directory(
    TEST_DIR,
    labels="inferred",
    label_mode="int",
    class_names=CLASS_NAMES,
    image_size=(IMAGE_SIZE, IMAGE_SIZE),
    batch_size=BATCH_SIZE,
    shuffle=False
)


# ==============================
# DATA AUGMENTATION
# ==============================

augmentation = Sequential([
    tf.keras.layers.RandomFlip("horizontal"),
    tf.keras.layers.RandomRotation(0.05),
    tf.keras.layers.RandomZoom(0.05),
    tf.keras.layers.RandomContrast(0.10)
])


# ==============================
# PREPROCESSING
# ==============================

def prepare_train(images, labels):

    images = tf.cast(images, tf.float32)

    images = augmentation(
        images,
        training=True
    )

    images = preprocess_input(images)

    return images, labels


def prepare_test(images, labels):

    images = tf.cast(images, tf.float32)

    images = preprocess_input(images)

    return images, labels


AUTOTUNE = tf.data.AUTOTUNE


train_ds = train_ds.map(
    prepare_train,
    num_parallel_calls=AUTOTUNE
)

val_ds = val_ds.map(
    prepare_test,
    num_parallel_calls=AUTOTUNE
)

test_ds = test_ds.map(
    prepare_test,
    num_parallel_calls=AUTOTUNE
)


train_ds = train_ds.prefetch(AUTOTUNE)
val_ds = val_ds.prefetch(AUTOTUNE)
test_ds = test_ds.prefetch(AUTOTUNE)


# ==============================
# VGG16 MODEL
# ==============================

print("\nLoading VGG16...")


base_model = VGG16(
    weights="imagenet",
    include_top=False,
    input_shape=(
        IMAGE_SIZE,
        IMAGE_SIZE,
        3
    )
)


# Freeze VGG16 first
for layer in base_model.layers:
    layer.trainable = False


# Train last 4 layers
for layer in base_model.layers[-4:]:
    layer.trainable = True


model = Sequential([
    Input(
        shape=(
            IMAGE_SIZE,
            IMAGE_SIZE,
            3
        )
    ),

    base_model,

    Flatten(),

    Dropout(0.3),

    Dense(
        128,
        activation="relu"
    ),

    Dropout(0.2),

    Dense(
        4,
        activation="softmax"
    )
])


# ==============================
# COMPILE MODEL
# ==============================

model.compile(
    optimizer=Adam(
        learning_rate=0.0001
    ),

    loss="sparse_categorical_crossentropy",

    metrics=["accuracy"]
)


model.summary()


# ==============================
# EARLY STOPPING
# ==============================

early_stop = EarlyStopping(
    monitor="val_loss",
    patience=3,
    restore_best_weights=True
)


# ==============================
# TRAIN MODEL
# ==============================

print("\nTraining started...\n")


history = model.fit(
    train_ds,

    validation_data=val_ds,

    epochs=EPOCHS,

    callbacks=[
        early_stop
    ]
)


# ==============================
# TEST MODEL
# ==============================

print("\nTesting model...\n")


test_loss, test_accuracy = model.evaluate(
    test_ds
)


print("\nTest Loss:")
print(test_loss)

print("\nTest Accuracy:")
print(f"{test_accuracy * 100:.2f}%")


# ==============================
# PREDICTIONS FOR TEST DATA
# ==============================

predictions = model.predict(
    test_ds
)


predicted_labels = np.argmax(
    predictions,
    axis=1
)


true_labels = np.concatenate(
    [
        labels.numpy()
        for images, labels in test_ds
    ]
)


# ==============================
# CLASSIFICATION REPORT
# ==============================

print("\nClassification Report:\n")


print(
    classification_report(
        true_labels,
        predicted_labels,
        target_names=CLASS_NAMES
    )
)


# ==============================
# CONFUSION MATRIX
# ==============================

print("\nConfusion Matrix:\n")


print(
    confusion_matrix(
        true_labels,
        predicted_labels
    )
)


# ==============================
# CREATE MODEL FOLDER
# ==============================

os.makedirs(
    "models",
    exist_ok=True
)


# ==============================
# SAVE MODEL
# ==============================

MODEL_PATH = os.path.join(
    "models",
    "brain_tumor_model.keras"
)


model.save(
    MODEL_PATH
)


print("\nModel saved successfully:")
print(MODEL_PATH)


# ==============================
# SAVE CLASS NAMES
# ==============================

CLASS_FILE = os.path.join(
    "models",
    "class_names.json"
)


with open(
    CLASS_FILE,
    "w"
) as file:

    json.dump(
        CLASS_NAMES,
        file
    )


print("\nClass names saved:")
print(CLASS_FILE)


# ==============================
# SINGLE IMAGE PREDICTION
# ==============================

def predict_image(image_path):

    img = load_img(
        image_path,
        target_size=(
            IMAGE_SIZE,
            IMAGE_SIZE
        ),
        color_mode="rgb"
    )


    img_array = img_to_array(
        img
    )


    img_array = np.expand_dims(
        img_array,
        axis=0
    )


    img_array = preprocess_input(
        img_array
    )


    prediction = model.predict(
        img_array,
        verbose=0
    )[0]


    print("\nPrediction probabilities:\n")


    for class_name, probability in zip(
        CLASS_NAMES,
        prediction
    ):

        print(
            class_name,
            "=",
            f"{probability * 100:.2f}%"
        )


    predicted_index = np.argmax(
        prediction
    )


    predicted_class = CLASS_NAMES[
        predicted_index
    ]


    confidence = prediction[
        predicted_index
    ]


    print("\nFinal Prediction:")

    print(
        predicted_class
    )


    print(
        "Confidence:",
        f"{confidence * 100:.2f}%"
    )


    return (
        predicted_class,
        confidence
    )


print("\nTraining completed successfully.")