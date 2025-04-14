import mlflow
import pandas as pd
import tensorflow as tf
import numpy as np
import json
import os

# --- Crucial Import ---
from handwriting_recognition import CTCLayer, decode_batch_predictions
# --------------------

class KerasWrapper(mlflow.pyfunc.PythonModel):

    def load_context(self, context):
        """
        Load the Keras model and necessary artifacts like vocabulary.
        """
        keras_model_path = context.artifacts["keras_model"] # Path to the .h5 file
        vocab_path = context.artifacts.get("vocabulary", None)

        print(f"Loading Keras model from artifact path: {keras_model_path}")
        try:
            # --- Use standard Keras loading for the .h5 artifact ---
            custom_objects = {"CTCLayer": CTCLayer}
            self.model = tf.keras.models.load_model(
                keras_model_path,
                custom_objects=custom_objects
            )
            # -------------------------------------------------------

            # --- Create the prediction model needed for inference ---
            # (Keep this part as is)
            try:
                self.prediction_model = tf.keras.models.Model(
                    self.model.get_layer(name="image").output,
                    self.model.get_layer(name="dense2").output
                )
                print("Prediction model created successfully.")
            except ValueError as e:
                print(f"ERROR creating prediction model: {e}. Check layer names ('image', 'dense2').")
                self.model.summary()
                raise

            # --- Load Vocabulary for Decoding ---
            # (Keep this part as is)
            self.num_to_char = None
            self.max_len = 50 # Default max_len
            if vocab_path and os.path.exists(vocab_path):
                 print(f"Loading vocabulary from: {vocab_path}")
                 try:
                     with open(vocab_path, 'r') as f:
                         vocabulary = json.load(f)
                     self.num_to_char = tf.keras.layers.StringLookup(
                         vocabulary=vocabulary, mask_token=None, invert=True
                     )
                     print("Vocabulary loaded successfully for decoding.")
                     # You might need to load max_len from params/config here too
                 except Exception as e:
                     print(f"Error loading vocabulary: {e}")
            else:
                 print(f"Vocabulary artifact not found or path invalid: {vocab_path}. Decoding might fail.")
            # ----------------------------------

            print("Keras model and context loaded successfully inside wrapper.")
        except Exception as e:
            print(f"Error loading Keras model/context in load_context: {e}")
            import traceback
            traceback.print_exc()
            raise

    def predict(self, context, model_input):
        print(f"Received input type in predict: {type(model_input)}")

        try:
            # --- Input Handling ---
            if isinstance(model_input, pd.DataFrame):
                # If input is DataFrame, extract data.
                # This assumes the relevant tensor data is in the first column.
                # Adjust if the client sends DataFrame differently.
                print("Processing DataFrame input.")
                try:
                    input_data = model_input.iloc[0, 0]
                    if isinstance(input_data, str): # Handle potential JSON string within cell
                        input_data = json.loads(input_data)
                    processed_input = tf.convert_to_tensor(input_data, dtype=tf.float32)
                except Exception as df_err:
                     print(f"Error processing DataFrame input: {df_err}")
                     raise ValueError("Input DataFrame format not recognized or invalid.")

            # --- Handle NumPy array input (Common case from MLflow server) ---
            elif isinstance(model_input, np.ndarray):
                print("Processing NumPy array input.")
                processed_input = tf.convert_to_tensor(model_input, dtype=tf.float32)
            # ----------------------------------------------------------------

            elif isinstance(model_input, list):
                 print("Processing list input.")
                 # Assuming list can be directly converted
                 processed_input = tf.convert_to_tensor(model_input, dtype=tf.float32)
            else:
                 # Raise error for other unexpected types
                 raise ValueError(f"Unsupported input type: {type(model_input)}")

            # Add batch dimension if necessary (e.g., if single image tensor received)
            # Check shape *after* conversion to tensor
            if len(processed_input.shape) == 3:
                 print("Adding batch dimension to input.")
                 processed_input = tf.expand_dims(processed_input, axis=0)
            elif len(processed_input.shape) != 4:
                 # Ensure it has the expected 4 dimensions (Batch, H, W, C)
                 raise ValueError(f"Unexpected input tensor dimensions: {processed_input.shape}")

            print(f"Input tensor shape for prediction: {processed_input.shape}")

            # --- Prediction ---
            predictions = self.prediction_model.predict(processed_input)
            print(f"Raw prediction output shape: {predictions.shape}")

            # --- Decoding ---
            if self.num_to_char:
                decoded_text = decode_batch_predictions(predictions, self.num_to_char, self.max_len)
                print(f"Decoded predictions: {decoded_text}")
                # Return results in a DataFrame as expected by MLflow Pyfunc standard
                return pd.DataFrame({"predictions": decoded_text})
            else:
                print("Returning raw predictions (no decoding possible).")
                # Convert numpy array output to list for DataFrame compatibility
                return pd.DataFrame({"raw_predictions": [predictions.tolist()]}) # Wrap list in another list if returning single row

        except Exception as e:
            print(f"Error during prediction: {e}")
            import traceback
            traceback.print_exc()
            # Return error in a DataFrame format
            return pd.DataFrame({"error": [str(e)]})

