"""
This script queries a served handwriting recognition model using MLflow's REST API.
It preprocesses an input image, sends it to the model, and decodes the prediction.
"""

import requests
import json
import numpy as np
import tensorflow as tf
import os
import mlflow
from keras.layers import StringLookup
import tempfile

from handwriting_recognition import (
    preprocess_image,
    decode_batch_predictions,
    image_width,
    image_height,
    base_path
)

from handwriting_recognition import CTCLayer

# Configuration
TEST_IMAGE_PATH = "data/words/a01/a01-000u/a01-000u-00-01.png"
MLFLOW_SERVING_URL = "http://127.0.0.1:5001/invocations"
MODEL_URI_OR_RUN_ID = "runs:/aba64867e35e42b5a9dd67234063a6ef/model"
VOCAB_ARTIFACT_PATH = "vocabulary.json"

def get_num_to_char_for_model(model_uri_or_run_id):
    """
    Loads the vocabulary and max label length for the specified model.

    Args:
        model_uri_or_run_id (str): The URI or Run ID of the model.

    Returns:
        num_to_char (StringLookup): A mapping from integers to characters.
        max_len (int): The maximum label length.
    """
    num_to_char = None
    max_len = 50
    try:
        client = mlflow.tracking.MlflowClient()

        if model_uri_or_run_id.startswith("models:/"):
            model_name, model_version = model_uri_or_run_id.replace("models:/", "").split('/')
            run_id = client.get_model_version(model_name, model_version).run_id
        elif model_uri_or_run_id.startswith("runs:/"):
            run_id = model_uri_or_run_id.replace("runs:/", "").split('/')[0]
        else:
            run_id = model_uri_or_run_id

        print(f"Fetching vocabulary and params for run_id: {run_id}")

        with tempfile.TemporaryDirectory() as tmpdir:
            local_path = client.download_artifacts(run_id, VOCAB_ARTIFACT_PATH, tmpdir)
            with open(local_path, "r") as f:
                vocabulary = json.load(f)

            num_to_char = StringLookup(vocabulary=vocabulary, mask_token=None, invert=True)

        run_data = client.get_run(run_id).data
        max_len = int(run_data.params.get('max_label_length', 50))

        return num_to_char, max_len

    except Exception as e:
        print(f"Error getting num_to_char or max_len: {e}")
        return None, None

if __name__ == "__main__":
    if not os.path.exists(TEST_IMAGE_PATH):
        print(f"Error: Test image not found at {TEST_IMAGE_PATH}")
        exit()

    num_to_char, max_len = get_num_to_char_for_model(MODEL_URI_OR_RUN_ID)
    if num_to_char is None:
        print("Exiting due to vocabulary loading error.")
        exit()

    print(f"Preprocessing image: {TEST_IMAGE_PATH}")
    preprocessed_image = preprocess_image(TEST_IMAGE_PATH, img_size=(image_width, image_height))
    image_batch = tf.expand_dims(preprocessed_image, axis=0)
    image_list = image_batch.numpy().tolist()
    print(f"Image preprocessed, shape: {image_batch.shape}")

    data = json.dumps({"instances": image_list})

    print(f"Sending request to {MLFLOW_SERVING_URL}...")
    headers = {"Content-Type": "application/json"}
    try:
        response = requests.post(MLFLOW_SERVING_URL, data=data, headers=headers)
        response.raise_for_status()
        print("Request successful.")

        response_data = response.json()
        print(f"Raw response JSON: {response_data}")

        prediction_records = response_data.get("predictions", [])

        if prediction_records:
            first_record = prediction_records[0]
            predicted_text = first_record.get("predictions", "Error: 'predictions' key not found in record")
        else:
            predicted_text = "Error: 'predictions' key not found in response"

        print("-" * 30)
        print(f"Image: {os.path.basename(TEST_IMAGE_PATH)}")
        print(f"Predicted Text: {predicted_text}")
        print("-" * 30)

    except requests.exceptions.RequestException as e:
        print(f"Error sending request: {e}")
    except json.JSONDecodeError:
        print("Error decoding JSON response from server.")
        print("Raw response content:", response.text)
    except Exception as e:
        print(f"An error occurred processing the response: {e}")
        if 'response' in locals():
            print("Raw response content:", response.text)
