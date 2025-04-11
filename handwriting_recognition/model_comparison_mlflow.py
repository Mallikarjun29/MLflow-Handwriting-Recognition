#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Handwriting Recognition Model Comparison with MLflow
This script compares different model architectures for handwriting recognition
and tracks the experiments with MLflow.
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
mlflow.set_experiment("Handwriting Recognition Model Comparison")

# Set random seeds for reproducibility
tf.random.set_seed(42)
np.random.seed(42)

# Constants
batch_size = 16
img_width = 128
img_height = 32
max_length = 21  # Maximum length of any text in the dataset
downsample_factor = 4  # Reduction factor in the time dimension of the CTC layer

# Character set for handwriting recognition
char_to_num = layers.StringLookup(
    vocabulary=list("abcdefghijklmnopqrstuvwxyz0123456789"), mask_token=None
)

# Mapping numbers back to characters
num_to_char = layers.StringLookup(
    vocabulary=char_to_num.get_vocabulary(), mask_token=None, invert=True
)

def download_and_prepare_dataset():
    """Download and prepare the IAM Lines dataset."""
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

# Model Architectures

def build_baseline_model():
    """Build the baseline CNN-LSTM model."""
    input_img = layers.Input(shape=(img_width, img_height, 1), name="image")
    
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
    
    # Model
    model = keras.Model(input_img, x, name="baseline_model")
    return model

def build_deeper_cnn_model():
    """Build a deeper CNN model with more convolutional layers."""
    input_img = layers.Input(shape=(img_width, img_height, 1), name="image")
    
    # First conv block
    x = layers.Conv2D(32, (3, 3), activation="relu", padding="same", name="conv1")(input_img)
    x = layers.Conv2D(32, (3, 3), activation="relu", padding="same", name="conv2")(x)
    x = layers.MaxPooling2D((2, 2), name="pool1")(x)
    
    # Second conv block
    x = layers.Conv2D(64, (3, 3), activation="relu", padding="same", name="conv3")(x)
    x = layers.Conv2D(64, (3, 3), activation="relu", padding="same", name="conv4")(x)
    x = layers.MaxPooling2D((2, 2), name="pool2")(x)
    
    # Third conv block
    x = layers.Conv2D(128, (3, 3), activation="relu", padding="same", name="conv5")(x)
    x = layers.MaxPooling2D((1, 2), name="pool3")(x)
    
    # We need to have time dimension first for the RNN layers
    x = layers.Reshape((-1, x.shape[-1]), name="reshape")(x)
    
    # RNN layers
    x = layers.Bidirectional(layers.LSTM(128, return_sequences=True), name="bidirectional_1")(x)
    x = layers.Bidirectional(layers.LSTM(64, return_sequences=True), name="bidirectional_2")(x)
    
    # Output layer
    x = layers.Dense(len(char_to_num.get_vocabulary()) + 1, activation="softmax", name="dense")(x)
    
    # Model
    model = keras.Model(input_img, x, name="deeper_cnn_model")
    return model

def build_gru_model():
    """Build a model using GRU instead of LSTM layers."""
    input_img = layers.Input(shape=(img_width, img_height, 1), name="image")
    
    # First conv block
    x = layers.Conv2D(32, (3, 3), activation="relu", padding="same", name="conv1")(input_img)
    x = layers.MaxPooling2D((2, 2), name="pool1")(x)
    
    # Second conv block
    x = layers.Conv2D(64, (3, 3), activation="relu", padding="same", name="conv2")(x)
    x = layers.MaxPooling2D((2, 2), name="pool2")(x)
    
    # We need to have time dimension first for the RNN layers
    x = layers.Reshape((-1, x.shape[-1]), name="reshape")(x)
    
    # GRU layers instead of LSTM
    x = layers.Bidirectional(layers.GRU(128, return_sequences=True), name="bidirectional_1")(x)
    x = layers.Bidirectional(layers.GRU(64, return_sequences=True), name="bidirectional_2")(x)
    
    # Output layer
    x = layers.Dense(len(char_to_num.get_vocabulary()) + 1, activation="softmax", name="dense")(x)
    
    # Model
    model = keras.Model(input_img, x, name="gru_model")
    return model

def prepare_model(base_model_fn, model_name):
    """Prepare the CTC model using the provided base model function."""
    # Input for the image
    input_img = layers.Input(shape=(img_width, img_height, 1), name="image")
    
    # Labels as inputs
    labels = layers.Input(name="label", shape=(None,), dtype="float32")
    
    # Get the base model
    base_model = base_model_fn()
    
    # Get the predictions from the base model
    predictions = base_model(input_img)
    
    # Add the CTC layer
    output = CTCLayer(name="ctc_loss")(labels, predictions)
    
    # Create the training model
    model = keras.models.Model(
        inputs=[input_img, labels], outputs=output, name=model_name
    )
    
    # Compile the model
    model.compile(optimizer=keras.optimizers.Adam())
    
    return model, base_model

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

def evaluate_model(model, base_model, val_images, val_labels, max_samples=10):
    """Evaluate the model and calculate metrics."""
    # Prepare validation images for prediction
    validation_images = [preprocess_image(img).numpy() for img in val_images[:max_samples]]
    validation_images = np.array(validation_images)
    
    # Get predictions
    preds = base_model.predict(validation_images)
    pred_texts = decode_batch_predictions(preds)
    
    # Calculate character error rate
    original_texts = val_labels[:max_samples]
    total_chars = sum(len(text) for text in original_texts)
    total_errors = sum(abs(len(orig) - len(pred)) for orig, pred in zip(original_texts, pred_texts))
    
    for i, (orig, pred) in enumerate(zip(original_texts, pred_texts)):
        for o, p in zip(orig, pred):
            if o != p:
                total_errors += 1
    
    character_error_rate = total_errors / total_chars
    return character_error_rate, preds, pred_texts, original_texts, validation_images

def train_and_evaluate_model(model_fn, model_name, train_dataset, val_dataset, val_images, val_labels, epochs=30):
    """Train and evaluate a model architecture with MLflow tracking."""
    with mlflow.start_run(run_name=model_name):
        # Log parameters
        mlflow.log_param("model_name", model_name)
        mlflow.log_param("batch_size", batch_size)
        mlflow.log_param("img_width", img_width)
        mlflow.log_param("img_height", img_height)
        mlflow.log_param("max_length", max_length)
        mlflow.log_param("epochs", epochs)
        
        print(f"\nTraining {model_name}...")
        model, base_model = prepare_model(model_fn, model_name)
        
        # Create callbacks
        early_stopping = keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=10, restore_best_weights=True
        )
        
        # Train the model
        history = model.fit(
            train_dataset,
            validation_data=val_dataset,
            epochs=epochs,
            callbacks=[early_stopping]
        )
        
        # Log metrics
        for i, loss in enumerate(history.history['loss']):
            mlflow.log_metric("train_loss", loss, step=i)
        
        for i, val_loss in enumerate(history.history['val_loss']):
            mlflow.log_metric("val_loss", val_loss, step=i)
        
        # Evaluate model
        character_error_rate, preds, pred_texts, original_texts, validation_images = evaluate_model(
            model, base_model, val_images, val_labels
        )
        
        mlflow.log_metric("character_error_rate", character_error_rate)
        
        # Log model
        signature = infer_signature(validation_images, preds)
        mlflow.keras.log_model(
            base_model, 
            f"{model_name}",
            signature=signature
        )
        
        # Create and save a visualization of predictions
        plt.figure(figsize=(15, 10))
        for i in range(min(5, len(validation_images))):
            img = validation_images[i].transpose(1, 0, 2)
            img = (img * 255).astype(np.uint8)
            pred_text = pred_texts[i]
            original_text = original_texts[i]
            
            plt.subplot(5, 2, 2 * i + 1)
            plt.imshow(img[:, :, 0], cmap="gray")
            plt.title(f"Original: {original_text}")
            plt.axis("off")
            
            plt.subplot(5, 2, 2 * i + 2)
            plt.imshow(img[:, :, 0], cmap="gray")
            plt.title(f"Predicted: {pred_text}")
            plt.axis("off")
        
        plt.tight_layout()
        plt.savefig(f"{model_name}_predictions.png")
        
        # Log the figure as an artifact
        mlflow.log_artifact(f"{model_name}_predictions.png")
        
        print(f"{model_name} - Character Error Rate: {character_error_rate:.4f}")
        
        return character_error_rate, history

def create_comparison_visualizations(results):
    """Create detailed comparison visualizations between different models."""
    import pandas as pd
    from matplotlib.ticker import FormatStrFormatter
    
    # Create a dataframe for easier plotting
    df = pd.DataFrame({
        'Model': list(results.keys()),
        'Error Rate': [metrics['error_rate'] for metrics in results.values()],
        'Training Epochs': [metrics['epochs_trained'] for metrics in results.values()],
        'Training Time': [metrics.get('training_time', 0) for metrics in results.values()]
    })
    
    # Set up the figure with multiple subplots
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    fig.suptitle('Model Architecture Comparison', fontsize=16)
    
    # Error Rate Plot (Top Left)
    axes[0, 0].bar(df['Model'], df['Error Rate'], color='steelblue')
    axes[0, 0].set_title('Character Error Rate (Lower is Better)')
    axes[0, 0].set_ylabel('Error Rate')
    axes[0, 0].yaxis.set_major_formatter(FormatStrFormatter('%.3f'))
    axes[0, 0].grid(axis='y', linestyle='--', alpha=0.7)
    
    # Training Epochs Plot (Top Right)
    axes[0, 1].bar(df['Model'], df['Training Epochs'], color='darkorange')
    axes[0, 1].set_title('Training Epochs Until Convergence')
    axes[0, 1].set_ylabel('Epochs')
    axes[0, 1].grid(axis='y', linestyle='--', alpha=0.7)
    
    # Training Time Plot (Bottom Left)
    if any(df['Training Time']):
        axes[1, 0].bar(df['Model'], df['Training Time'], color='green')
        axes[1, 0].set_title('Training Time (seconds)')
        axes[1, 0].set_ylabel('Time (s)')
        axes[1, 0].grid(axis='y', linestyle='--', alpha=0.7)
    else:
        axes[1, 0].text(0.5, 0.5, 'Training time data not available', 
                       ha='center', va='center', transform=axes[1, 0].transAxes)
        axes[1, 0].set_title('Training Time')
    
    # Comparison Table (Bottom Right)
    axes[1, 1].axis('off')
    table_data = [[model, f"{metrics['error_rate']:.4f}", f"{metrics['epochs_trained']}"] 
                 for model, metrics in results.items()]
    table_data.insert(0, ['Model', 'Error Rate', 'Epochs'])
    
    table = axes[1, 1].table(
        cellText=table_data,
        cellLoc='center',
        loc='center',
        colWidths=[0.4, 0.3, 0.3]
    )
    table.auto_set_font_size(False)
    table.set_fontsize(12)
    table.scale(1.2, 1.5)
    
    # Add a title to the table
    axes[1, 1].set_title('Performance Summary')
    
    for ax in axes.flat:
        ax.tick_params(axis='x', rotation=45)
    
    plt.tight_layout()
    plt.subplots_adjust(top=0.92)
    plt.savefig("model_comparison_detailed.png")
    plt.close()
    
    # Create a radar chart for multi-metric comparison
    try:
        # We'll need additional metrics for a meaningful radar chart
        if all(metrics.get('inference_time') for metrics in results.values()):
            # Normalize metrics for radar chart
            metrics_to_plot = {
                'Error Rate': [metrics['error_rate'] for metrics in results.values()],
                'Training Epochs': [metrics['epochs_trained']/max(m['epochs_trained'] for m in results.values()) 
                                   for metrics in results.values()],
                'Model Size': [metrics.get('model_size', 0)/max(m.get('model_size', 1) for m in results.values()) 
                              for metrics in results.values()],
                'Inference Time': [metrics.get('inference_time', 0)/max(m.get('inference_time', 1) for m in results.values()) 
                                  for metrics in results.values()]
            }
            
            # Create radar chart
            fig = plt.figure(figsize=(10, 8))
            ax = fig.add_subplot(111, polar=True)
            
            # Number of metrics
            N = len(metrics_to_plot)
            angles = [n / float(N) * 2 * np.pi for n in range(N)]
            angles += angles[:1]  # Close the loop
            
            # Plot each model
            for i, model_name in enumerate(results.keys()):
                values = [metrics_to_plot[metric][i] for metric in metrics_to_plot]
                values += values[:1]  # Close the loop
                
                ax.plot(angles, values, linewidth=2, label=model_name)
                ax.fill(angles, values, alpha=0.1)
            
            # Set labels and title
            ax.set_xticks(angles[:-1])
            ax.set_xticklabels(list(metrics_to_plot.keys()))
            plt.title('Multi-Metric Model Comparison (Normalized)')
            plt.legend(loc='upper right', bbox_to_anchor=(0.1, 0.1))
            
            plt.savefig("model_radar_comparison.png")
            plt.close()
            
            return ["model_comparison_detailed.png", "model_radar_comparison.png"]
    except Exception as e:
        print(f"Couldn't create radar chart: {e}")
    
    return ["model_comparison_detailed.png"]

def main():
    """Main function to compare different model architectures for handwriting recognition."""
    print("Downloading and preparing dataset...")
    (train_images, train_labels), (val_images, val_labels) = download_and_prepare_dataset()
    
    print("Creating TensorFlow datasets...")
    train_dataset = create_dataset(train_images, train_labels)
    val_dataset = create_dataset(val_images, val_labels)
    
    # Define model architectures to compare
    model_architectures = [
        (build_baseline_model, "baseline_cnn_lstm"),
        (build_deeper_cnn_model, "deeper_cnn_lstm"),
        (build_gru_model, "cnn_gru")
    ]
    
    # Train and evaluate each model
    results = {}
    for model_fn, model_name in model_architectures:
        error_rate, history = train_and_evaluate_model(
            model_fn, model_name, train_dataset, val_dataset, val_images, val_labels
        )
        results[model_name] = {
            "error_rate": error_rate,
            "epochs_trained": len(history.history['loss'])
        }
    
    # Print comparison summary
    print("\n" + "="*50)
    print("MODEL COMPARISON SUMMARY")
    print("="*50)
    print(f"{'Model Name':<20} {'Character Error Rate':<25} {'Epochs Trained':<15}")
    print("-"*60)
    
    for model_name, metrics in results.items():
        print(f"{model_name:<20} {metrics['error_rate']:<25.4f} {metrics['epochs_trained']:<15}")
    
    # Create comparison plot
    plt.figure(figsize=(12, 8))
    
    # Bar chart for error rates
    plt.subplot(1, 2, 1)
    model_names = list(results.keys())
    error_rates = [metrics['error_rate'] for metrics in results.values()]
    
    plt.bar(model_names, error_rates)
    plt.title("Character Error Rate Comparison")
    plt.ylabel("Error Rate")
    plt.xticks(rotation=45)
    
    # Bar chart for training duration
    plt.subplot(1, 2, 2)
    epochs_trained = [metrics['epochs_trained'] for metrics in results.values()]
    
    plt.bar(model_names, epochs_trained)
    plt.title("Training Duration Comparison")
    plt.ylabel("Epochs until Early Stopping")
    plt.xticks(rotation=45)
    
    plt.tight_layout()
    plt.savefig("model_comparison.png")
    
    # Log the comparison plot as an artifact in a final MLflow run
    with mlflow.start_run(run_name="model_comparison_summary"):
        for model_name, metrics in results.items():
            mlflow.log_param(f"{model_name}_error_rate", metrics['error_rate'])
            mlflow.log_param(f"{model_name}_epochs", metrics['epochs_trained'])
        
        mlflow.log_artifact("model_comparison.png")
        
        # Determine the best model
        best_model = min(results.items(), key=lambda x: x[1]['error_rate'])
        mlflow.log_param("best_model", best_model[0])
        mlflow.log_param("best_model_error_rate", best_model[1]['error_rate'])
        
        print(f"\nBest performing model: {best_model[0]} with error rate {best_model[1]['error_rate']:.4f}")
        
        # Create and log detailed comparison visualizations
        comparison_plots = create_comparison_visualizations(results)
        for plot in comparison_plots:
            mlflow.log_artifact(plot)

if __name__ == "__main__":
    main()