#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Handwriting Recognition with MLflow
This script implements a CNN-LSTM model for handwriting recognition
and tracks the experiment with MLflow.
"""

import os
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
import mlflow
import mlflow.keras
from mlflow.models import infer_signature
from tensorflow import keras
from tensorflow.keras import layers

# MLflow setup
mlflow.set_experiment("Handwriting Recognition")

# Set random seeds for reproducibility
tf.random.set_seed(42)
np.random.seed(42)

# Constants
batch_size = 16
img_width = 128
img_height = 32
max_length = 21  # Maximum length of any text in the dataset
epochs = 30

# Character set for handwriting recognition
char_to_num = layers.StringLookup(
    vocabulary=list("abcdefghijklmnopqrstuvwxyz0123456789"), mask_token=None
)

# Mapping numbers back to characters
num_to_char = layers.StringLookup(
    vocabulary=char_to_num.get_vocabulary(), mask_token=None, invert=True
)

def download_and_prepare_dataset():
    """Download and prepare the IAM Words dataset."""
    data_url = "https://git.io/JiJDL"
    zip_path = keras.utils.get_file(origin=data_url, fname="IAM_Words.zip", extract=True)
    data_dir = os.path.join(os.path.dirname(zip_path), "IAM_Words")
    
    # Get the list of all image files
    images = []
    labels = []
    with open(os.path.join(data_dir, "words.txt"), "r") as f:
        for line in f:
            if line.startswith("#"):
                continue
            parts = line.strip().split(" ")
            image_name = parts[0]
            # Get the corresponding word
            label = parts[-1]
            # Only use alphanumeric data
            if all(char.isalpha() or char.isdigit() for char in label):
                images.append(os.path.join(data_dir, image_name + ".png"))
                labels.append(label)
    
    # Split data into training and validation sets
    characters = set()
    for label in labels:
        for char in label:
            characters.add(char)
    
    # Only use data where we have all the characters in our vocabulary
    valid_data = [(image, label) for image, label in zip(images, labels) 
                if all(char in char_to_num.get_vocabulary() for char in label)]
    
    np.random.shuffle(valid_data)
    images, labels = zip(*valid_data)
    
    split = int(0.9 * len(images))
    train_images, train_labels = images[:split], labels[:split]
    val_images, val_labels = images[split:], labels[split:]
    
    return (train_images, train_labels), (val_images, val_labels)

def preprocess_image(image_path):
    """Load and preprocess image for the model."""
    image = tf.io.read_file(image_path)
    image = tf.io.decode_png(image, channels=1)
    image = tf.image.convert_image_dtype(image, tf.float32)
    image = tf.image.resize(image, [img_height, img_width])
    image = tf.transpose(image, perm=[1, 0, 2])
    return image

def encode_text(label):
    """Encode text labels."""
    label = char_to_num(tf.strings.unicode_split(label, input_encoding="UTF-8"))
    length = tf.shape(label)[0]
    pad_amount = max_length - length
    label = tf.pad(label, paddings=[[0, pad_amount]], constant_values=-1)
    return label

def create_dataset(images, labels):
    """Create a TensorFlow dataset from images and labels."""
    dataset = tf.data.Dataset.from_tensor_slices((images, labels))
    dataset = dataset.map(
        lambda image, label: (preprocess_image(image), encode_text(label)),
        num_parallel_calls=tf.data.AUTOTUNE
    )
    dataset = dataset.batch(batch_size).cache().prefetch(tf.data.AUTOTUNE)
    return dataset

class CTCLayer(layers.Layer):
    """CTC (Connectionist Temporal Classification) layer for the model."""
    
    def __init__(self, name=None):
        super().__init__(name=name)
        self.loss_fn = keras.backend.ctc_batch_cost
    
    def call(self, y_true, y_pred):
        # Compute the CTC loss
        batch_len = tf.cast(tf.shape(y_true)[0], dtype="int64")
        input_length = tf.cast(tf.shape(y_pred)[1], dtype="int64")
        label_length = tf.cast(tf.shape(y_true)[1], dtype="int64")
        
        input_length = input_length * tf.ones(shape=(batch_len, 1), dtype="int64")
        label_length = label_length * tf.ones(shape=(batch_len, 1), dtype="int64")
        
        loss = self.loss_fn(y_true, y_pred, input_length, label_length)
        self.add_loss(loss)
        
        # Return the decoded sequence for visualization
        return y_pred

def build_model():
    """Build the CNN-LSTM model for handwriting recognition."""
    # Input for the image
    input_img = layers.Input(shape=(img_width, img_height, 1), name="image")
    
    # Labels as inputs
    labels = layers.Input(name="label", shape=(None,), dtype="float32")
    
    # First conv block
    x = layers.Conv2D(32, (3, 3), activation="relu", padding="same", name="conv1")(input_img)
    x = layers.MaxPooling2D((2, 2), name="pool1")(x)
    
    # Second conv block
    x = layers.Conv2D(64, (3, 3), activation="relu", padding="same", name="conv2")(x)
    x = layers.MaxPooling2D((2, 2), name="pool2")(x)
    
    # We need to have time dimension first for the RNN layers
    x = layers.Reshape((-1, x.shape[-1]), name="reshape")(x)
    
    # RNN layers
    x = layers.Bidirectional(layers.LSTM(128, return_sequences=True), name="bidirectional_1")(x)
    x = layers.Bidirectional(layers.LSTM(64, return_sequences=True), name="bidirectional_2")(x)
    
    # Output layer
    x = layers.Dense(len(char_to_num.get_vocabulary()) + 1, activation="softmax", name="dense")(x)
    
    # Add the CTC layer
    output = CTCLayer(name="ctc_loss")(labels, x)
    
    # Define the model
    model = keras.models.Model(inputs=[input_img, labels], outputs=output, name="handwriting_recognition_model")
    
    # Compile the model
    model.compile(optimizer=keras.optimizers.Adam())
    
    return model

def build_prediction_model(model):
    """Build a model that can be used for prediction."""
    # Get the input and output tensors from the training model
    input_img = model.get_layer(name="image").input
    
    # Get the CNN-RNN-Dense part of the model
    prediction_model = keras.models.Model(
        inputs=input_img,
        outputs=model.get_layer(name="dense").output
    )
    
    return prediction_model

def decode_batch_predictions(pred):
    """Decode model predictions."""
    pred = pred[:, :-2]  # Remove the reserved blank and padding tokens
    input_len = np.ones(pred.shape[0]) * pred.shape[1]
    
    # Use greedy search for simplicity
    results = keras.backend.ctc_decode(pred, input_length=input_len, greedy=True)[0][0]
    
    # Convert to text
    output_text = []
    for res in results:
        res = tf.gather(res, tf.where(tf.not_equal(res, -1)))
        res = tf.strings.reduce_join(num_to_char(res)).numpy().decode("utf-8")
        output_text.append(res)
    
    return output_text

def visualize_predictions(images, true_labels, pred_labels, num_examples=4):
    """Visualize model predictions alongside ground truth."""
    plt.figure(figsize=(15, 10))
    
    for i in range(min(num_examples, len(images))):
        image = images[i].transpose(1, 0, 2)
        image = (image * 255).astype(np.uint8)
        true_text = true_labels[i]
        pred_text = pred_labels[i]
        
        plt.subplot(num_examples, 1, i + 1)
        plt.imshow(image[:, :, 0], cmap="gray")
        plt.title(f"True: {true_text}\nPredicted: {pred_text}")
        plt.axis("off")
    
    plt.tight_layout()
    plt.savefig("predictions.png")
    plt.close()

def calculate_character_error_rate(true_texts, pred_texts):
    """Calculate Character Error Rate metric using Levenshtein distance."""
    import Levenshtein
    
    # Number of characters in the ground truth
    total_chars = sum(len(text) for text in true_texts)
    
    if total_chars == 0:
        return 1.0
    
    # Compute Levenshtein distance between each pair of ground truth and prediction
    total_edits = sum(Levenshtein.distance(true, pred) for true, pred in zip(true_texts, pred_texts))
    
    return total_edits / total_chars

def main():
    """Main function to train and evaluate the handwriting recognition model."""
    # Start MLflow run
    with mlflow.start_run(run_name="handwriting_recognition_cnn_lstm"):
        # Log parameters
        mlflow.log_param("batch_size", batch_size)
        mlflow.log_param("img_width", img_width)
        mlflow.log_param("img_height", img_height)
        mlflow.log_param("max_length", max_length)
        mlflow.log_param("epochs", epochs)
        
        print("Downloading and preparing dataset...")
        (train_images, train_labels), (val_images, val_labels) = download_and_prepare_dataset()
        
        print(f"Number of training samples: {len(train_images)}")
        print(f"Number of validation samples: {len(val_images)}")
        
        mlflow.log_param("num_training_samples", len(train_images))
        mlflow.log_param("num_validation_samples", len(val_images))
        
        print("Creating TensorFlow datasets...")
        train_dataset = create_dataset(train_images, train_labels)
        val_dataset = create_dataset(val_images, val_labels)
        
        print("Building and compiling the model...")
        model = build_model()
        model.summary()
        
        # Log the model architecture
        model_summary = []
        model.summary(print_fn=lambda x: model_summary.append(x))
        mlflow.log_text("\n".join(model_summary), "model_summary.txt")
        
        # Create callbacks
        early_stopping = keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=10, restore_best_weights=True
        )
        
        print("Training the model...")
        history = model.fit(
            train_dataset, 
            validation_data=val_dataset,
            epochs=epochs,
            callbacks=[early_stopping]
        )
        
        # Log training metrics
        for i, loss in enumerate(history.history['loss']):
            mlflow.log_metric("train_loss", loss, step=i)
        
        for i, val_loss in enumerate(history.history['val_loss']):
            mlflow.log_metric("val_loss", val_loss, step=i)
        
        # Build prediction model
        prediction_model = build_prediction_model(model)
        
        # Select a few examples for evaluation
        num_to_display = 10
        test_images = [preprocess_image(img).numpy() for img in val_images[:num_to_display]]
        test_labels = val_labels[:num_to_display]
        test_images_array = np.array(test_images)
        
        # Make predictions
        preds = prediction_model.predict(test_images_array)
        pred_texts = decode_batch_predictions(preds)
        
        # Calculate Character Error Rate
        character_error_rate = calculate_character_error_rate(test_labels, pred_texts)
        mlflow.log_metric("character_error_rate", character_error_rate)
        
        print(f"Character Error Rate: {character_error_rate:.4f}")
        
        # Visualize predictions
        visualize_predictions(test_images, test_labels, pred_texts)
        mlflow.log_artifact("predictions.png")
        
        # Log the loss curves
        plt.figure(figsize=(10, 6))
        plt.plot(history.history['loss'], label='Training Loss')
        plt.plot(history.history['val_loss'], label='Validation Loss')
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.title('Training and Validation Loss')
        plt.legend()
        plt.savefig("loss_curves.png")
        plt.close()
        
        mlflow.log_artifact("loss_curves.png")
        
        # Log the model
        signature = infer_signature(test_images_array, preds)
        mlflow.keras.log_model(
            prediction_model, 
            "handwriting_recognition_model",
            signature=signature
        )
        
        print("Training completed and model saved with MLflow.")

if __name__ == "__main__":
    main()