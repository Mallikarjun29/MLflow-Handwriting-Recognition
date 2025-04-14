import mlflow
import mlflow.keras
import logging
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import os
import tensorflow as tf
from keras.layers import StringLookup
import keras # Import keras directly
import json # <-- Add json import
import shutil # Make sure shutil is imported
from keras_pyfunc_wrapper import KerasWrapper 

# Import necessary functions and classes from handwriting_recognition.py
from handwriting_recognition import (
    prepare_dataset,
    build_model,
    calculate_edit_distance,
    get_image_paths_and_labels, # Function to get paths/labels
    clean_labels,             # Function to clean labels
    base_path,                # Base path for data
    batch_size,
    image_width,
    image_height,
    # Removed imports of variables that are generated during runtime:
    # words_list, train_img_paths, train_labels_cleaned, etc.
    # validation_images, validation_labels
)

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def load_initial_data(data_path):
    """Loads the initial list of word samples."""
    words_file_path = os.path.join(data_path, "words.txt")
    if not os.path.exists(words_file_path):
        logger.error(f"Words list file not found at: {words_file_path}")
        # Add instructions on how to get the data if needed
        logger.error("Please ensure the IAM dataset is downloaded and extracted correctly.")
        raise FileNotFoundError(f"Words list file not found: {words_file_path}")

    words_list_local = []
    with open(words_file_path, "r") as f:
        for line in f:
            if line.startswith("#"):
                continue
            line_split = line.split(" ")
            if len(line_split) > 1 and line_split[1] != "err":  # Check for valid lines
                words_list_local.append(line.strip())
    logger.info(f"Loaded {len(words_list_local)} samples from {words_file_path}")
    return words_list_local


def setup_mlflow_experiment():
    """Configure MLflow experiment"""
    try:
        experiment_name = "Handwriting_Recognition_Comparison"
        mlflow.set_experiment(experiment_name)
        # Using specific logging instead of autolog for more control
        # mlflow.tensorflow.autolog(log_models=True)
        logger.info(f"MLflow experiment '{experiment_name}' configured successfully")
    except Exception as e:
        logger.error(f"Failed to setup MLflow experiment: {str(e)}")
        raise

def create_train_val_test_split(words_list_local, seed):
    """Create new dataset splits using different random seeds"""
    try:
        np.random.seed(seed)
        words_shuffled = words_list_local.copy()
        np.random.shuffle(words_shuffled)

        split_idx = int(0.9 * len(words_shuffled))
        train_samples = words_shuffled[:split_idx]
        test_val_samples = words_shuffled[split_idx:] # Combined test/validation

        val_split_idx = int(0.5 * len(test_val_samples))
        validation_samples = test_val_samples[:val_split_idx]
        test_samples = test_val_samples[val_split_idx:]

        logger.info(f"Data split with seed {seed}: Train={len(train_samples)}, Val={len(validation_samples)}, Test={len(test_samples)}")
        return train_samples, validation_samples, test_samples
    except Exception as e:
        logger.error(f"Failed to create data splits: {str(e)}")
        raise

def plot_run_metrics(history, run_id):
    """Generate and save training metrics plots"""
    try:
        fig, axes = plt.subplots(1, 2, figsize=(15, 5)) # Use axes for clarity

        # Plot 1: Training & Validation Loss
        if 'loss' in history.history and 'val_loss' in history.history:
            axes[0].plot(history.history['loss'], label='Training Loss')
            axes[0].plot(history.history['val_loss'], label='Validation Loss')
            axes[0].set_title('Model Loss')
            axes[0].set_xlabel('Epoch')
            axes[0].set_ylabel('Loss')
            axes[0].legend()
        else:
            logger.warning("Loss history not found for plotting.")


        # Plot 2: Edit Distance (if available)
        if 'edit_distance' in history.history:
             axes[1].plot(history.history['edit_distance'], label='Avg Edit Distance (Validation)')
             axes[1].set_title('Average Edit Distance')
             axes[1].set_xlabel('Epoch')
             axes[1].set_ylabel('Edit Distance')
             axes[1].legend()
        else:
             logger.warning("Edit distance history not found for plotting.")
             # Optionally hide the second subplot if no edit distance data
             axes[1].set_visible(False)


        plot_path = f"training_metrics_{run_id}.png"
        plt.tight_layout()
        plt.savefig(plot_path)
        mlflow.log_artifact(plot_path)
        plt.close(fig) # Close the specific figure
        logger.info(f"Saved training metrics plot to {plot_path} and logged to MLflow")

    except Exception as e:
        logger.error(f"Failed to generate metric plots: {str(e)}")
        # Don't raise here, allow the rest of the process to continue if possible
        # raise


def train_model_configuration(config, run_name, words_list_local):
    """Train model with specific configuration and MLflow tracking"""
    try:
        with mlflow.start_run(run_name=run_name) as run:
            run_id = run.info.run_id
            logger.info(f"Starting MLflow run: {run_name} ({run_id})")

            # 1. Create new data splits for this run
            train_samples, val_samples, test_samples = create_train_val_test_split(
                words_list_local, config['split_seed']
            )

            # 2. Get image paths and raw labels for each split
            train_img_paths, train_labels = get_image_paths_and_labels(train_samples)
            val_img_paths, val_labels = get_image_paths_and_labels(val_samples)
            test_img_paths, test_labels = get_image_paths_and_labels(test_samples)

            # 3. Clean labels
            train_labels_cleaned = clean_labels(train_labels)
            val_labels_cleaned = clean_labels(val_labels)
            test_labels_cleaned = clean_labels(test_labels)

            # 4. Determine vocabulary and max_len from *this run's* training data
            characters = set()
            max_len = 0
            for label in train_labels_cleaned:
                for char in label:
                    characters.add(char)
                max_len = max(max_len, len(label))
            characters = sorted(list(characters))
            logger.info(f"Run {run_id}: Max label length: {max_len}, Vocab size: {len(characters)}")

            # 5. Create lookup layers for this run
            char_to_num = StringLookup(vocabulary=list(characters), mask_token=None)
            num_to_char = StringLookup(
                vocabulary=char_to_num.get_vocabulary(), mask_token=None, invert=True
            )

            # --- Log Vocabulary ---
            vocabulary_list = char_to_num.get_vocabulary()
            vocab_filename = "vocabulary.json"
            try:
                with open(vocab_filename, "w") as f:
                    json.dump(vocabulary_list, f)
                mlflow.log_artifact(vocab_filename)
                logger.info(f"Logged vocabulary artifact: {vocab_filename}")
            except Exception as e:
                logger.error(f"Failed to save or log vocabulary artifact: {e}")
            finally:
                # Clean up the temporary file
                if os.path.exists(vocab_filename):
                    os.remove(vocab_filename)
            # --- End Log Vocabulary ---


            # 6. Prepare tf.data.Dataset objects
            train_ds = prepare_dataset(train_img_paths, train_labels_cleaned, char_to_num, max_len)
            val_ds = prepare_dataset(val_img_paths, val_labels_cleaned, char_to_num, max_len)
            test_ds = prepare_dataset(test_img_paths, test_labels_cleaned, char_to_num, max_len)

            # 7. Prepare validation data for the callback (extract batches)
            validation_images_batches = []
            validation_labels_batches = []
            for batch in val_ds:
                validation_images_batches.append(batch["image"])
                validation_labels_batches.append(batch["label"])
            logger.info(f"Prepared {len(validation_images_batches)} validation batches for callback.")


            # Log parameters
            mlflow.log_params({
                "split_seed": config['split_seed'],
                "learning_rate": config['learning_rate'], # Note: Adam default LR is used unless optimizer is customized
                "epochs": config['epochs'],
                "batch_size": batch_size,
                "image_dimensions": f"{image_width}x{image_height}",
                "max_label_length": max_len,
                "vocabulary_size": len(characters)
            })

            # 8. Build and compile model (passing char_to_num)
            # Note: build_model currently uses default Adam. If LR needs changing, modify build_model or compile here.
            model = build_model(char_to_num)
            # If you need to set the learning rate:
            # opt = keras.optimizers.Adam(learning_rate=config['learning_rate'])
            # model.compile(optimizer=opt) # Re-compile with specific optimizer

            # 9. Create prediction model (needed for callback)
            # Ensure the layer names match those in build_model
            try:
                 prediction_model = keras.models.Model(
                     model.get_layer(name="image").output, model.get_layer(name="dense2").output
                 )
            except ValueError as e:
                 logger.error(f"Error creating prediction model: {e}. Check layer names ('image', 'dense2').")
                 model.summary() # Print summary to help debug layer names
                 raise


            # 10. Custom callback for edit distance tracking
            class MetricsCallback(keras.callbacks.Callback):
                def __init__(self, pred_model, val_images, val_labels, max_len_local):
                    super().__init__()
                    self.pred_model = pred_model
                    self.val_images = val_images # List of batches
                    self.val_labels = val_labels # List of batches
                    self.max_len_local = max_len_local

                def on_epoch_end(self, epoch, logs=None):
                    logs = logs or {}
                    edit_distances = []
                    # Iterate through validation batches
                    for i in range(len(self.val_images)):
                        labels_batch = self.val_labels[i]
                        # Need to predict on each batch
                        predictions_batch = self.pred_model.predict(self.val_images[i], verbose=0)
                        # Calculate edit distance for the batch
                        batch_edit_distance = calculate_edit_distance(
                            labels_batch, predictions_batch, self.max_len_local # Pass max_len
                        ).numpy()
                        edit_distances.append(batch_edit_distance)

                    # Average edit distance across all validation batches
                    mean_edit_distance = np.mean(edit_distances)
                    mlflow.log_metric("edit_distance", mean_edit_distance, step=epoch)
                    logs['edit_distance'] = mean_edit_distance # Add to logs for history
                    logger.info(f"Epoch {epoch+1}: Validation Edit Distance = {mean_edit_distance:.4f}")


            # 11. Train model
            logger.info(f"Starting model training for run {run_id}...")
            history = model.fit(
                train_ds,
                validation_data=val_ds,
                epochs=config['epochs'],
                callbacks=[
                    MetricsCallback(prediction_model, validation_images_batches, validation_labels_batches, max_len),
                    keras.callbacks.EarlyStopping(
                        monitor='val_loss',
                        patience=5, # Adjust patience as needed
                        restore_best_weights=True,
                        verbose=1
                    )
                ],
                verbose=1 # Set verbosity for training progress
            )
            logger.info(f"Model training completed for run {run_id}.")

            # Generate and log plots
            plot_run_metrics(history, run_id)

            # Evaluate on test set
            logger.info(f"Evaluating model on test set for run {run_id}...")
            test_loss = model.evaluate(test_ds, verbose=0)
            mlflow.log_metric("final_test_loss", test_loss)
            logger.info(f"Run {run_id}: Final Test Loss = {test_loss:.4f}")

            # Log and register model version
            try:
                # 1. Save the trained Keras model to a temporary path using H5 format
                keras_model_filename = f"keras_model_{run_id}.h5" # Use .h5 extension
                model.save(keras_model_filename) # Save in HDF5 format
                logger.info(f"Temporarily saved Keras model to {keras_model_filename}")

                # 2. Define the artifacts dictionary for the Pyfunc
                artifacts = {
                    "keras_model": keras_model_filename, # Path to the .h5 file
                    # Ensure vocabulary path is correct based on how you logged it
                    "vocabulary": mlflow.get_artifact_uri("vocabulary.json")
                    # Or "vocabulary_artifact/vocabulary.json" if in subdir
                }

                # 3. Define code paths to include necessary scripts
                code_paths_list = [
                    "handwriting_recognition.py",
                    "keras_pyfunc_wrapper.py" # Include the wrapper script itself
                ]
                registered_model_name = "handwriting_recognizer_pyfunc"
                # 4. Log the model using the custom Pyfunc wrapper
                mlflow.pyfunc.log_model(
                    artifact_path="model",
                    python_model=KerasWrapper(),
                    artifacts=artifacts,
                    registered_model_name=registered_model_name,
                    # --- Explicitly add code_paths ---
                    code_paths=code_paths_list
                    # ----------------------------------
                    # pip_requirements=[...] # Keep if you added specific requirements
                )
                logger.info(f"Logged custom Pyfunc wrapper and artifacts for run {run_id}")

                # 5. Clean up the temporary Keras model file
                if os.path.exists(keras_model_filename):
                    os.remove(keras_model_filename)
                    logger.info(f"Removed temporary Keras model file: {keras_model_filename}")

            except Exception as log_reg_e:
                logger.error(f"Error logging/registering custom Pyfunc model: {log_reg_e}")
                # Clean up if saving failed partially
                if 'keras_model_filename' in locals() and os.path.exists(keras_model_filename):
                    os.remove(keras_model_filename)
                raise log_reg_e
            # --- End Modify Model Logging ---

            # Extract final metrics from history, handling potential early stopping
            final_epoch = len(history.history['loss']) -1
            final_metrics = {
                "final_loss": history.history['loss'][final_epoch],
                "final_val_loss": history.history['val_loss'][final_epoch],
                "final_edit_distance": history.history.get('edit_distance', [np.nan])[final_epoch], # Handle missing key
                "test_loss": test_loss,
                "epochs_trained": final_epoch + 1
            }

            return final_metrics, model # Return metrics dict

    except Exception as e:
        logger.error(f"Model training failed for run {run_name}: {str(e)}")
        logger.exception("Exception details:") # Log full traceback
        mlflow.end_run(status='FAILED') # Ensure run is marked as failed
        # Return None or raise to indicate failure
        return None, None
        # raise # Optionally re-raise

def main():
    """Main execution function"""
    try:
        setup_mlflow_experiment()
        words_list_main = load_initial_data(base_path) # Load data once

        if not words_list_main:
             logger.error("Could not load initial word list. Exiting.")
             return


        # Define different model configurations
        configs = [
            {
                "split_seed": 42,
                "learning_rate": 0.001, # Note: LR currently not applied unless build_model/compile is modified
                "epochs": 10 # Reduced for faster testing, increase for real runs
            },
            { 
                "split_seed": 123, # Different seed
                "learning_rate": 0.001,
                "epochs": 10 # Or desired epochs
            },
            { 
                "split_seed": 456, # Different seed
                "learning_rate": 0.001,
                "epochs": 10 # Or desired epochs
            }
        ]

        results = []
        for i, config in enumerate(configs, 1):
            logger.info(f"Starting training run {i} with seed {config['split_seed']}")

            run_name = f"run_{i}_seed_{config['split_seed']}_lr_{config['learning_rate']}"
            # Pass the loaded words_list to the training function
            final_metrics, model = train_model_configuration(config, run_name, words_list_main)

            if final_metrics: # Check if training was successful
                 results.append({
                     "run_index": i,
                     "mlflow_run_name": run_name,
                     "split_seed": config['split_seed'],
                     "learning_rate": config['learning_rate'],
                     "target_epochs": config['epochs'],
                     **final_metrics # Unpack metrics dict
                 })
                 logger.info(f"Completed training run {i}")
            else:
                 logger.warning(f"Training run {i} failed or returned no metrics.")


        # Create and save comparison summary
        if results:
            summary_df = pd.DataFrame(results)
            summary_path = "model_comparison_summary.csv"
            summary_df.to_csv(summary_path, index=False)
            mlflow.log_artifact(summary_path) # Log summary to the *last* successful run or a parent run if used
            logger.info(f"Model comparison summary saved to {summary_path} and logged.")
            print("\n--- Model Comparison Summary ---")
            print(summary_df)
            print("------------------------------\n")
        else:
            logger.warning("No successful runs completed. Summary not generated.")

        logger.info("Model comparison script finished.")

    except FileNotFoundError as e:
         logger.error(f"Data file not found: {e}. Please ensure the dataset is correctly placed.")
    except Exception as e:
        logger.error(f"An error occurred during the main execution: {str(e)}")
        logger.exception("Exception details:") # Log full traceback
        # raise # Optionally re-raise

if __name__ == "__main__":
    main()