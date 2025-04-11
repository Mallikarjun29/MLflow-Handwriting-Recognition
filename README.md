[![Review Assignment Due Date](https://classroom.github.com/assets/deadline-readme-button-22041afd0340ce965d47ae6ef1cefeee28c7c493a6346c4f15d667ab976d596c.svg)](https://classroom.github.com/a/uvdj323_)

# MLflow Handwriting Recognition

This repository contains implementations of handwriting recognition models using TensorFlow/Keras with MLflow for experiment tracking. The project focuses on recognizing handwritten text from images using deep learning techniques based on the IAM Words dataset.

## Project Structure

- `handwriting_recognition/`
  - `handwriting_recognition_mlflow.py` - Implementation of a single handwriting recognition model with MLflow tracking
  - `model_comparison_mlflow.py` - Comparison of multiple model architectures for handwriting recognition

## Setup and Requirements

1. Make sure you have Python 3.7+ installed
2. Install the required packages:

```bash
pip install tensorflow matplotlib numpy mlflow
```

3. To run the MLflow UI locally after training:

```bash
mlflow ui
```

Then open your browser at http://127.0.0.1:5000 to view the experiment results.

## Task 1: Single Model Implementation with MLflow

This task implements a handwriting recognition model using a CNN-LSTM architecture with MLflow tracking. The model uses a Connectionist Temporal Classification (CTC) loss for sequence recognition.

### Features:

- CNN layers for feature extraction from input images
- Bidirectional LSTM layers for sequence modeling
- CTC loss for alignment-free sequence prediction
- MLflow tracking for:
  - Parameters (batch size, image dimensions, etc.)
  - Metrics (training loss, validation loss, character error rate)
  - Model artifacts (saved model, prediction visualizations)

### Running the code:

```bash
cd handwriting_recognition
python handwriting_recognition_mlflow.py
```

## Task 2: Model Comparison with MLflow

This task compares different model architectures for handwriting recognition:

1. **Baseline CNN-LSTM** - Standard CNN with bidirectional LSTM layers
2. **Deeper CNN-LSTM** - More convolutional layers before RNN layers
3. **CNN-GRU** - Using GRU instead of LSTM for the recurrent layers

Each model is tracked separately in MLflow to compare performance and training characteristics.

### Features:

- Individual training runs for each model architecture
- Comparative visualization of prediction results
- MLflow tracking for all models
- Final comparison summary with character error rates and training duration

### Running the code:

```bash
cd handwriting_recognition
python model_comparison_mlflow.py
```

## Viewing Results in MLflow

After training, you can start the MLflow UI server to explore and compare the results:

```bash
mlflow ui
```

In the MLflow interface, you can:

1. Select the "Handwriting Recognition" experiment to view the single model results
2. Select the "Handwriting Recognition Model Comparison" experiment to view the comparison results
3. Compare metrics and parameters across different runs
4. View saved models and visualizations

## Architecture Details

### CNN-LSTM Architecture

The models consist of:

1. **Input Layer**: Processes images of shape (width, height, 1)
2. **CNN Layers**: Extract visual features using convolutional layers and pooling operations
3. **Reshape Layer**: Reshapes features for sequential processing
4. **RNN Layers**: Process the sequence using bidirectional LSTM or GRU layers
5. **Dense Layer**: Maps to character probabilities
6. **CTC Layer**: Handles the alignment between prediction and ground truth

### Data Processing

The data pipeline includes:

- Loading and preprocessing images to a standardized size
- Converting text labels to numerical representations
- Creating batched and prefetched TensorFlow datasets for training

## References

- [MLflow Documentation](https://mlflow.org/docs/latest/)
- [Keras Handwriting Recognition Example](https://keras.io/examples/vision/handwriting_recognition/)
- [TensorFlow Documentation](https://www.tensorflow.org/api_docs)
- [Connectionist Temporal Classification (CTC)](https://distill.pub/2017/ctc/)
