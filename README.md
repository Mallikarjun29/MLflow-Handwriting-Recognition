# Assignment 08 Da24S009

# MLflow Handwriting Recognition

This repository contains implementations of handwriting recognition models using TensorFlow/Keras with MLflow for experiment tracking. The project focuses on recognizing handwritten text from images using deep learning techniques based on the IAM Words dataset.

The `handwriting_recognition.py` file is adapted from the example provided in the Keras documentation for handwriting recognition.

## Setup and Requirements

1. Make sure you have Python 3.7+ installed.
2. Install the required packages:

```bash
pip install tensorflow matplotlib numpy mlflow pandas
```

3. Ensure the IAM Words dataset is downloaded and extracted correctly. Place the dataset in the following structure:

```
data/
├── words/  # Contains the extracted word images
└── words.txt  # Metadata file with labels and paths
```

4. To run the MLflow UI locally after training:

```bash
mlflow ui
```

Then open your browser at http://127.0.0.1:5000 to view the experiment results.

## Project Structure

```
assignment-08-Mallikarjun29/
├── data/                     # Contains the IAM Words dataset
│   ├── words/                # Extracted word images
│   └── words.txt             # Metadata file with labels and paths
├── handwriting_recognition.py  # Core utilities and model definition
├── keras_pyfunc_wrapper.py     # Custom MLflow Pyfunc wrapper for serving the model
├── model_comparison_mlflow.py  # Script for training and comparing models with MLflow
├── query_model.py              # Script for querying the MLflow server for predictions
├── README.md                   # Project documentation
└── requirements.txt            # Python dependencies (if applicable)
```

## Running the Code

### Training and Comparing Models

The `model_comparison_mlflow.py` script trains and compares multiple handwriting recognition models with different configurations. It tracks metrics, parameters, and artifacts using MLflow.

To run the script:

```bash
python model_comparison_mlflow.py
```

### Configurable Parameters

You can modify the following parameters in the `configs` list inside `model_comparison_mlflow.py`:

- `split_seed`: Random seed for splitting the dataset into train, validation, and test sets.
- `learning_rate`: Learning rate for the optimizer (currently not applied unless explicitly set in the model).
- `epochs`: Number of epochs to train the model.

Example configuration:

```python
configs = [
    {
        "split_seed": 42,
        "learning_rate": 0.001,
        "epochs": 10
    },
    {
        "split_seed": 123,
        "learning_rate": 0.001,
        "epochs": 10
    },
    {
        "split_seed": 456,
        "learning_rate": 0.001,
        "epochs": 10
    }
]
```

### Querying the Model

The `query_model.py` script sends a preprocessed image to the MLflow server for prediction. Ensure the MLflow server is running before executing this script.

To run the script:

```bash
python query_model.py
```

#### Configurable Parameters in `query_model.py`

1. **`TEST_IMAGE_PATH`**:
   - Path to the test image you want to use for prediction.
   - Update this variable in `query_model.py` to point to the desired image.
   - Example:
     ```python
     TEST_IMAGE_PATH = "data/words/a01/a01-000u/a01-000u-00-01.png"
     ```

2. **`MODEL_URI_OR_RUN_ID`**:
   - The URI or Run ID of the model you want to query.
   - Update this variable in `query_model.py` to match the model being served.
   - Example:
     ```python
     MODEL_URI_OR_RUN_ID = "runs:/<RUN_ID>/model"
     ```
     Replace `<RUN_ID>` with the actual Run ID of the model you want to query.

### Example Workflow

1. Train and compare models:

```bash
python model_comparison_mlflow.py
```

2. Start the MLflow server:

```bash
mlflow models serve -m "runs:/<RUN_ID>/model" -p 5001 --no-conda
```

Replace `<RUN_ID>` with the ID of the run you want to serve.

3. Query the model:

```bash
python query_model.py
```

Ensure the `TEST_IMAGE_PATH` in `query_model.py` is correctly set to an image from the dataset, and `MODEL_URI_OR_RUN_ID` matches the model being served.
