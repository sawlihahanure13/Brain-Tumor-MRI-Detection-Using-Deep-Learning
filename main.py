import base64
import json
import os

import numpy as np

from flask import Flask, render_template, request

from tensorflow.keras.models import load_model
from tensorflow.keras.utils import load_img, img_to_array
from tensorflow.keras.applications.vgg16 import preprocess_input


app = Flask(__name__)


# --------------------------------
# Paths
# --------------------------------

BASE_DIR = os.path.dirname(
    os.path.abspath(__file__)
)

MODEL_PATH = os.path.join(
    BASE_DIR,
    "models",
    "brain_tumor_model.keras"
)

CLASS_PATH = os.path.join(
    BASE_DIR,
    "models",
    "class_names.json"
)


# --------------------------------
# Load trained model
# --------------------------------

model = load_model(
    MODEL_PATH,
    compile=False
)

print("Model loaded successfully")


# --------------------------------
# Load class names
# --------------------------------

with open(
    CLASS_PATH,
    "r",
    encoding="utf-8"
) as file:

    class_labels = json.load(file)


print("Class labels:", class_labels)


# --------------------------------
# Image settings
# --------------------------------

IMAGE_SIZE = 128


# --------------------------------
# Upload folder
# --------------------------------

UPLOAD_FOLDER = os.path.join(
    BASE_DIR,
    "uploads"
)

if not os.path.exists(
    UPLOAD_FOLDER
):
    os.makedirs(
        UPLOAD_FOLDER
    )

app.config[
    "UPLOAD_FOLDER"
] = UPLOAD_FOLDER


# --------------------------------
# Prediction function
# --------------------------------

def predict_tumor(image_path):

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
    ).astype(
        np.float32
    )


    img_array = np.expand_dims(
        img_array,
        axis=0
    )


    # Same preprocessing used during training
    img_array = preprocess_input(
        img_array
    )


    predictions = model.predict(
        img_array,
        verbose=0
    )[0]


    print("\nPrediction probabilities:")


    for class_name, probability in zip(
        class_labels,
        predictions
    ):

        print(
            class_name,
            ":",
            f"{probability * 100:.2f}%"
        )


    predicted_class_index = int(
        np.argmax(
            predictions
        )
    )


    confidence_score = float(
        predictions[
            predicted_class_index
        ]
    )


    detected_class = class_labels[
        predicted_class_index
    ]


    print(
        "Predicted index:",
        predicted_class_index
    )

    print(
        "Predicted class:",
        detected_class
    )

    print(
        "Confidence:",
        f"{confidence_score * 100:.2f}%"
    )


    if detected_class == "notumor":

        result = "No Tumor Detected"

    else:

        result = (
            f"Tumor Detected "
            f"({detected_class.capitalize()})"
        )


    return (
        result,
        confidence_score
    )


# --------------------------------
# Main route
# --------------------------------

@app.route(
    "/",
    methods=[
        "GET",
        "POST"
    ]
)

def index():

    if request.method == "POST":

        file = request.files.get(
            "file"
        )


        if file and file.filename:

            file_location = os.path.join(
                app.config[
                    "UPLOAD_FOLDER"
                ],
                file.filename
            )


            file.save(
                file_location
            )


            result, confidence = predict_tumor(
                file_location
            )


            with open(
                file_location,
                "rb"
            ) as image_file:

                encoded_string = base64.b64encode(
                    image_file.read()
                ).decode(
                    "utf-8"
                )


            try:

                os.remove(
                    file_location
                )

            except Exception:

                pass


            return render_template(
                "index.html",
                result=result,
                confidence=f"{confidence * 100:.2f}",
                file_path=encoded_string
            )


    return render_template(
        "index.html",
        result=None
    )


# --------------------------------
# Run Flask
# --------------------------------

if __name__ == "__main__":

    app.run(
        debug=True,
        host="127.0.0.1",
        port=5000,
        use_reloader=False
    )