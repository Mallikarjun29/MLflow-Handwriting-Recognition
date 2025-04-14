"""
Title: Handwriting recognition
Authors: [A_K_Nain](https://twitter.com/A_K_Nain), [Sayak Paul](https://twitter.com/RisingSayak)
Date created: 2021/08/16
Last modified: 2024/09/01
Description: Training a handwriting recognition model with variable-length sequences.
Accelerator: GPU
"""

"""
Introduction
-----------
This example demonstrates handwriting recognition using the IAM Dataset, which contains 
variable length ground-truth targets. Each sample is an image of handwritten text with 
its corresponding text string. The IAM Dataset is widely used for OCR benchmarking.
"""

"""
## Data collection
"""

# """shell
# wget -q https://github.com/sayakpaul/Handwriting-Recognizer-in-Keras/releases/download/v1.0.0/IAM_Words.zip
# unzip -qq IAM_Words.zip

# mkdir data
# mkdir data/words
# tar -xf IAM_Words/words.tgz -C data/words
# mv IAM_Words/words.txt data
# """

"""
Preview how the dataset is organized. Lines prepended by "#" are just metadata information.
"""

# """shell
# head -20 data/words.txt
# """

"""
## Imports
"""

import keras
from keras.layers import StringLookup
from keras import ops
# import matplotlib.pyplot as plt # Commented out as plotting is not needed for import
import tensorflow as tf
import numpy as np
import os

# np.random.seed(42) # Commented out: Seed setting might be undesirable when importing
# keras.utils.set_random_seed(42) # Commented out: Seed setting might be undesirable when importing

"""
## Dataset splitting
"""

base_path = "data"
words_list = []

# words = open(f"{base_path}/words.txt", "r").readlines() # Commented out: File reading at import
# for line in words:
#     if line[0] == "#":
#         continue
#     if line.split(" ")[1] != "err":  # We don't need to deal with errored entries.
#         words_list.append(line)

# len(words_list) # Commented out: Execution at import

# np.random.shuffle(words_list) # Commented out: Execution at import

"""
We will split the dataset into three subsets with a 90:5:5 ratio (train:validation:test).
"""

# split_idx = int(0.9 * len(words_list)) # Commented out: Depends on words_list
# train_samples = words_list[:split_idx] # Commented out: Depends on words_list
# test_samples = words_list[split_idx:] # Commented out: Depends on words_list

# val_split_idx = int(0.5 * len(test_samples)) # Commented out: Depends on test_samples
# validation_samples = test_samples[:val_split_idx] # Commented out: Depends on test_samples
# test_samples = test_samples[val_split_idx:] # Commented out: Depends on test_samples

# assert len(words_list) == len(train_samples) + len(validation_samples) + len( # Commented out: Depends on split variables
#     test_samples
# )

# print(f"Total training samples: {len(train_samples)}") # Commented out: Execution at import
# print(f"Total validation samples: {len(validation_samples)}") # Commented out: Execution at import
# print(f"Total test samples: {len(test_samples)}") # Commented out: Execution at import

"""
## Data input pipeline

We start building our data input pipeline by first preparing the image paths.
"""

base_image_path = os.path.join(base_path, "words")


def get_image_paths_and_labels(samples):
    """
    Extract image paths and corresponding labels from samples.
    
    Args:
        samples (list): List of sample entries from the dataset
        
    Returns:
        tuple: (list of image paths, list of corresponding labels)
    """
    paths = []
    corrected_samples = []
    for i, file_line in enumerate(samples):
        line_split = file_line.strip()
        line_split = line_split.split(" ")

        # Each line split will have this format for the corresponding image:
        # part1/part1-part2/part1-part2-part3.png
        image_name = line_split[0]
        partI = image_name.split("-")[0]
        partII = image_name.split("-")[1]
        img_path = os.path.join(
            base_image_path, partI, partI + "-" + partII, image_name + ".png"
        )
        # Check if the file exists and is not empty before adding
        if os.path.exists(img_path) and os.path.getsize(img_path):
            paths.append(img_path)
            corrected_samples.append(file_line.split("\n")[0])
        # else: # Optional: Log missing or empty files
        #     print(f"Warning: Skipping image path {img_path} as it does not exist or is empty.")


    return paths, corrected_samples


# train_img_paths, train_labels = get_image_paths_and_labels(train_samples) # Commented out: Depends on split variables
# validation_img_paths, validation_labels = get_image_paths_and_labels(validation_samples) # Commented out: Depends on split variables
# test_img_paths, test_labels = get_image_paths_and_labels(test_samples) # Commented out: Depends on split variables

"""
Then we prepare the ground-truth labels.
"""

# Find maximum length and the size of the vocabulary in the training data.
# train_labels_cleaned = [] # Commented out: Depends on train_labels
# characters = set() # Commented out: Depends on train_labels
# max_len = 0 # Commented out: Depends on train_labels

# for label in train_labels: # Commented out: Depends on train_labels
#     label = label.split(" ")[-1].strip()
#     for char in label:
#         characters.add(char)

#     max_len = max(max_len, len(label))
#     train_labels_cleaned.append(label)

# characters = sorted(list(characters)) # Commented out: Depends on characters set

# print("Maximum length: ", max_len) # Commented out: Execution at import
# print("Vocab size: ", len(characters)) # Commented out: Execution at import

# Check some label samples.
# train_labels_cleaned[:10] # Commented out: Execution at import

"""
Now we clean the validation and the test labels as well.
"""


def clean_labels(labels):
    """
    Clean raw labels by extracting only the text content.
    
    Args:
        labels (list): List of raw labels from dataset
        
    Returns:
        list: Cleaned labels containing only text content
    """
    cleaned_labels = []
    for label in labels:
        label = label.split(" ")[-1].strip()
        cleaned_labels.append(label)
    return cleaned_labels


# validation_labels_cleaned = clean_labels(validation_labels) # Commented out: Depends on validation_labels
# test_labels_cleaned = clean_labels(test_labels) # Commented out: Depends on test_labels

"""
### Building the character vocabulary

Keras provides different preprocessing layers to deal with different modalities of data.
[This guide](https://keras.io/api/layers/preprocessing_layers/) provides a comprehensive introduction.
Our example involves preprocessing labels at the character
level. This means that if there are two labels, e.g. "cat" and "dog", then our character
vocabulary should be {a, c, d, g, o, t} (without any special tokens). We use the
[`StringLookup`](https://keras.io/api/layers/preprocessing_layers/categorical/string_lookup/)
layer for this purpose.
"""


AUTOTUNE = tf.data.AUTOTUNE

# It's better to define characters and max_len when using the script,
# maybe pass them as arguments or load from a config file.
# For now, defining placeholder values or commenting them out.
# characters = [] # Placeholder, needs actual characters from the dataset
# max_len = 0 # Placeholder, needs actual max_len from the dataset

# Mapping characters to integers.
# char_to_num = StringLookup(vocabulary=list(characters), mask_token=None) # Commented out: Depends on characters

# Mapping integers back to original characters.
# num_to_char = StringLookup( # Commented out: Depends on char_to_num
#     vocabulary=char_to_num.get_vocabulary(), mask_token=None, invert=True
# )

"""
### Resizing images without distortion

Instead of square images, many OCR models work with rectangular images. This will become
clearer in a moment when we will visualize a few samples from the dataset. While
aspect-unaware resizing square images does not introduce a significant amount of
distortion this is not the case for rectangular images. But resizing images to a uniform
size is a requirement for mini-batching. So we need to perform our resizing such that
the following criteria are met:

* Aspect ratio is preserved.
* Content of the images is not affected.
"""


def distortion_free_resize(image, img_size):
    """
    Resize images while preserving aspect ratio and adding padding.
    
    Args:
        image: Input image tensor
        img_size: Tuple of (width, height) for target size
        
    Returns:
        Resized and padded image tensor
    """
    w, h = img_size
    image = tf.image.resize(image, size=(h, w), preserve_aspect_ratio=True)

    # Check tha amount of padding needed to be done.
    pad_height = h - ops.shape(image)[0]
    pad_width = w - ops.shape(image)[1]

    # Only necessary if you want to do same amount of padding on both sides.
    if pad_height % 2 != 0:
        height = pad_height // 2
        pad_height_top = height + 1
        pad_height_bottom = height
    else:
        pad_height_top = pad_height_bottom = pad_height // 2

    if pad_width % 2 != 0:
        width = pad_width // 2
        pad_width_left = width + 1
        pad_width_right = width
    else:
        pad_width_left = pad_width_right = pad_width // 2

    image = tf.pad(
        image,
        paddings=[
            [pad_height_top, pad_height_bottom],
            [pad_width_left, pad_width_right],
            [0, 0],
        ],
    )

    image = ops.transpose(image, (1, 0, 2))
    image = tf.image.flip_left_right(image)
    return image


"""
If we just go with the plain resizing then the images would look like so:

![](https://i.imgur.com/eqq3s4N.png)

Notice how this resizing would have introduced unnecessary stretching.
"""

"""
### Putting the utilities together
"""

batch_size = 64
padding_token = 99
image_width = 128
image_height = 32


def preprocess_image(image_path, img_size=(image_width, image_height)):
    """
    Load and preprocess an image.
    
    Args:
        image_path: Path to image file
        img_size: Target size for resizing
        
    Returns:
        Preprocessed image tensor
    """
    image = tf.io.read_file(image_path)
    image = tf.image.decode_png(image, 1)
    image = distortion_free_resize(image, img_size)
    image = ops.cast(image, tf.float32) / 255.0
    return image


def vectorize_label(label, char_to_num, max_len): # Added char_to_num and max_len as arguments
    """
    Convert text labels to integer vectors.
    
    Args:
        label: Text label
        char_to_num: Character to integer mapping
        max_len: Maximum sequence length
        
    Returns:
        Vectorized label
    """
    label = char_to_num(tf.strings.unicode_split(label, input_encoding="UTF-8"))
    length = ops.shape(label)[0]
    pad_amount = max_len - length
    label = tf.pad(label, paddings=[[0, pad_amount]], constant_values=padding_token)
    return label


def process_images_labels(image_path, label, char_to_num, max_len): # Added char_to_num and max_len as arguments
    """
    Process both image and label for model input.
    
    Args:
        image_path: Path to image file
        label: Text label
        char_to_num: Character to integer mapping
        max_len: Maximum sequence length
        
    Returns:
        dict: Processed image and label pair
    """
    image = preprocess_image(image_path)
    # Pass char_to_num and max_len to vectorize_label
    label = vectorize_label(label, char_to_num, max_len)
    return {"image": image, "label": label}


def prepare_dataset(image_paths, labels, char_to_num, max_len): # Added char_to_num and max_len as arguments
    """
    Create a tf.data.Dataset for model training/evaluation.
    
    Args:
        image_paths: List of image file paths
        labels: List of text labels
        char_to_num: Character to integer mapping
        max_len: Maximum sequence length
        
    Returns:
        tf.data.Dataset: Batched and prefetched dataset
    """
    # Pass char_to_num and max_len to the map function
    dataset = tf.data.Dataset.from_tensor_slices((image_paths, labels)).map(
        lambda img_path, lbl: process_images_labels(img_path, lbl, char_to_num, max_len),
        num_parallel_calls=AUTOTUNE
    )
    return dataset.batch(batch_size).cache().prefetch(AUTOTUNE)


"""
## Prepare `tf.data.Dataset` objects
"""

# train_ds = prepare_dataset(train_img_paths, train_labels_cleaned, char_to_num, max_len) # Commented out: Depends on previous steps
# validation_ds = prepare_dataset(validation_img_paths, validation_labels_cleaned, char_to_num, max_len) # Commented out: Depends on previous steps
# test_ds = prepare_dataset(test_img_paths, test_labels_cleaned, char_to_num, max_len) # Commented out: Depends on previous steps

"""
## Visualize a few samples
"""

# for data in train_ds.take(1): # Commented out: Depends on train_ds and visualization
#     images, labels = data["image"], data["label"]

#     _, ax = plt.subplots(4, 4, figsize=(15, 8))

#     for i in range(16):
#         img = images[i]
#         img = tf.image.flip_left_right(img)
#         img = ops.transpose(img, (1, 0, 2))
#         img = (img * 255.0).numpy().clip(0, 255).astype(np.uint8)
#         img = img[:, :, 0]

#         # Gather indices where label!= padding_token.
#         label = labels[i]
#         indices = tf.gather(label, tf.where(tf.math.not_equal(label, padding_token)))
#         # Convert to string.
#         # Need num_to_char which might not be defined if commented out above
#         # label = tf.strings.reduce_join(num_to_char(indices))
#         # label = label.numpy().decode("utf-8")

#         ax[i // 4, i % 4].imshow(img, cmap="gray")
#         # ax[i // 4, i % 4].set_title(label) # Depends on label processing
#         ax[i // 4, i % 4].axis("off")


# plt.show() # Commented out: Visualization

"""
You will notice that the content of original image is kept as faithful as possible and has
been padded accordingly.
"""

"""
## Model

Our model will use the CTC loss as an endpoint layer. For a detailed understanding of the
CTC loss, refer to [this post](https://distill.pub/2017/ctc/).
"""

@keras.saving.register_keras_serializable()
class CTCLayer(keras.layers.Layer):
    """Custom layer for CTC (Connectionist Temporal Classification) loss calculation."""
    
    def __init__(self, name=None, **kwargs):
        super().__init__(name=name, **kwargs)
        self.loss_fn = tf.keras.backend.ctc_batch_cost

    def call(self, y_true, y_pred):
        batch_len = ops.cast(ops.shape(y_true)[0], dtype="int64")
        input_length = ops.cast(ops.shape(y_pred)[1], dtype="int64")
        label_length = ops.cast(ops.shape(y_true)[1], dtype="int64")

        input_length = input_length * ops.ones(shape=(batch_len, 1), dtype="int64")
        # Calculate actual label length before padding
        # Find the first occurrence of padding_token (assuming padding_token is not a valid character index)
        # This requires padding_token to be accessible here or passed.
        # A simpler approach might be needed if labels are already padded.
        # The original code assumed fixed length based on shape, which might be incorrect if padded.
        # Let's stick to the original logic for now, assuming it works with the intended data pipeline.
        label_length = label_length * ops.ones(shape=(batch_len, 1), dtype="int64") # Revisit this if labels are variably padded
        loss = self.loss_fn(y_true, y_pred, input_length, label_length)
        self.add_loss(loss)

        # At test time, just return the computed predictions.
        return y_pred
    def get_config(self):
        config = super().get_config()
        return config
    @classmethod
    def from_config(cls, config):
        return cls(**config)


def build_model(char_to_num): # Added char_to_num as argument
    """
    Build and compile the handwriting recognition model.
    
    Args:
        char_to_num: Character to integer mapping layer
        
    Returns:
        keras.Model: Compiled model
    """
    # Inputs to the model
    input_img = keras.Input(shape=(image_width, image_height, 1), name="image")
    labels = keras.layers.Input(name="label", shape=(None,))

    # First conv block.
    x = keras.layers.Conv2D(
        32,
        (3, 3),
        activation="relu",
        kernel_initializer="he_normal",
        padding="same",
        name="Conv1",
    )(input_img)
    x = keras.layers.MaxPooling2D((2, 2), name="pool1")(x)

    # Second conv block.
    x = keras.layers.Conv2D(
        64,
        (3, 3),
        activation="relu",
        kernel_initializer="he_normal",
        padding="same",
        name="Conv2",
    )(x)
    x = keras.layers.MaxPooling2D((2, 2), name="pool2")(x)

    # We have used two max pool with pool size and strides 2.
    # Hence, downsampled feature maps are 4x smaller. The number of
    # filters in the last layer is 64. Reshape accordingly before
    # passing the output to the RNN part of the model.
    new_shape = ((image_width // 4), (image_height // 4) * 64)
    x = keras.layers.Reshape(target_shape=new_shape, name="reshape")(x)
    x = keras.layers.Dense(64, activation="relu", name="dense1")(x)
    x = keras.layers.Dropout(0.2)(x)

    # RNNs.
    x = keras.layers.Bidirectional(
        keras.layers.LSTM(128, return_sequences=True, dropout=0.25)
    )(x)
    x = keras.layers.Bidirectional(
        keras.layers.LSTM(64, return_sequences=True, dropout=0.25)
    )(x)

    # +2 is to account for the two special tokens introduced by the CTC loss.
    # The recommendation comes here: https://git.io/J0eXP.
    # Use the passed char_to_num to get vocabulary size
    x = keras.layers.Dense(
        len(char_to_num.get_vocabulary()) + 2, activation="softmax", name="dense2"
    )(x)

    # Add CTC layer for calculating CTC loss at each step.
    output = CTCLayer(name="ctc_loss")(labels, x)

    # Define the model.
    model = keras.models.Model(
        inputs=[input_img, labels], outputs=output, name="handwriting_recognizer"
    )
    # Optimizer.
    opt = keras.optimizers.Adam()
    # Compile the model and return.
    model.compile(optimizer=opt)
    return model


# Get the model.
# model = build_model(char_to_num) # Commented out: Depends on char_to_num and execution at import
# model.summary() # Commented out: Execution at import

"""
## Evaluation metric

[Edit Distance](https://en.wikipedia.org/wiki/Edit_distance)
is the most widely used metric for evaluating OCR models. In this section, we will
implement it and use it as a callback to monitor our model.
"""

"""
We first segregate the validation images and their labels for convenience.
"""
# validation_images = [] # Commented out: Depends on validation_ds
# validation_labels = [] # Commented out: Depends on validation_ds

# for batch in validation_ds: # Commented out: Depends on validation_ds
#     validation_images.append(batch["image"])
#     validation_labels.append(batch["label"])

"""
Now, we create a callback to monitor the edit distances.
"""


def calculate_edit_distance(labels, predictions, max_len): # Added max_len as argument
    """
    Calculate edit distance between predicted and true labels.
    
    Args:
        labels: True labels
        predictions: Model predictions
        max_len: Maximum sequence length
        
    Returns:
        float: Mean edit distance
    """
    # Get a single batch and convert its labels to sparse tensors.
    saprse_labels = ops.cast(tf.sparse.from_dense(labels), dtype=tf.int64)

    # Make predictions and convert them to sparse tensors.
    input_len = np.ones(predictions.shape[0]) * predictions.shape[1]
    # Use the passed max_len
    predictions_decoded = keras.ops.nn.ctc_decode(
        predictions, sequence_lengths=input_len
    )[0][0][:, :max_len]
    sparse_predictions = ops.cast(
        tf.sparse.from_dense(predictions_decoded), dtype=tf.int64
    )

    # Compute individual edit distances and average them out.
    edit_distances = tf.edit_distance(
        sparse_predictions, saprse_labels, normalize=False
    )
    return tf.reduce_mean(edit_distances)


class EditDistanceCallback(keras.callbacks.Callback):
    def __init__(self, pred_model, validation_images, validation_labels, max_len): # Added validation data and max_len
        super().__init__()
        self.prediction_model = pred_model
        self.validation_images = validation_images # Store validation data
        self.validation_labels = validation_labels # Store validation data
        self.max_len = max_len # Store max_len

    def on_epoch_end(self, epoch, logs=None):
        edit_distances = []

        # Use stored validation data
        for i in range(len(self.validation_images)):
            labels = self.validation_labels[i]
            predictions = self.prediction_model.predict(self.validation_images[i])
            # Pass max_len to calculate_edit_distance
            edit_distances.append(calculate_edit_distance(labels, predictions, self.max_len).numpy())

        print(
            f"Mean edit distance for epoch {epoch + 1}: {np.mean(edit_distances):.4f}"
        )


"""
## Training

Now we are ready to kick off model training.
"""

# epochs = 10  # To get good results this should be at least 50. # Commented out: Training parameter

# model = build_model(char_to_num) # Commented out: Depends on char_to_num and execution at import
# prediction_model = keras.models.Model( # Commented out: Depends on model
#     model.get_layer(name="image").output, model.get_layer(name="dense2").output
# )
# # Pass validation data and max_len to the callback constructor
# edit_distance_callback = EditDistanceCallback(prediction_model, validation_images, validation_labels, max_len) # Commented out: Depends on previous steps

# Train the model.
# history = model.fit( # Commented out: Training execution
#     train_ds,
#     validation_data=validation_ds,
#     epochs=epochs,
#     callbacks=[edit_distance_callback],
# )


"""
## Inference
"""


# A utility function to decode the output of the network.
def decode_batch_predictions(pred, num_to_char, max_len): # Added num_to_char and max_len as arguments
    """
    Decode model predictions into text.
    
    Args:
        pred: Model predictions
        num_to_char: Integer to character mapping
        max_len: Maximum sequence length
        
    Returns:
        list: Decoded text predictions
    """
    input_len = np.ones(pred.shape[0]) * pred.shape[1]
    # Use greedy search. For complex tasks, you can use beam search.
    # Use the passed max_len
    results = keras.ops.nn.ctc_decode(pred, sequence_lengths=input_len)[0][0][
        :, :max_len
    ]
    # Iterate over the results and get back the text.
    output_text = []
    for res in results:
        res = tf.gather(res, tf.where(tf.math.not_equal(res, -1)))
        # Use the passed num_to_char
        res = (
            tf.strings.reduce_join(num_to_char(res))
            .numpy()
            .decode("utf-8")
            .replace("[UNK]", "") # Assuming '[UNK]' is the unknown token representation
        )
        output_text.append(res)
    return output_text


#  Let's check results on some test samples.
# for batch in test_ds.take(1): # Commented out: Depends on test_ds and inference execution
#     batch_images = batch["image"]
#     _, ax = plt.subplots(4, 4, figsize=(15, 8))

#     # Need prediction_model, num_to_char, max_len which might not be defined
#     # preds = prediction_model.predict(batch_images)
#     # pred_texts = decode_batch_predictions(preds, num_to_char, max_len)

#     for i in range(16):
#         img = batch_images[i]
#         img = tf.image.flip_left_right(img)
#         img = ops.transpose(img, (1, 0, 2))
#         img = (img * 255.0).numpy().clip(0, 255).astype(np.uint8)
#         img = img[:, :, 0]

#         # title = f"Prediction: {pred_texts[i]}" # Depends on pred_texts
#         ax[i // 4, i % 4].imshow(img, cmap="gray")
#         # ax[i // 4, i % 4].set_title(title) # Depends on title
#         ax[i // 4, i % 4].axis("off")

# plt.show() # Commented out: Visualization

"""
To get better results the model should be trained for at least 50 epochs.
"""

"""
## Final remarks

* The `prediction_model` is fully compatible with TensorFlow Lite. If you are interested,
you can use it inside a mobile application. You may find
[this notebook](https://github.com/tulasiram58827/ocr_tflite/blob/main/colabs/captcha_ocr_tflite.ipynb)
to be useful in this regard.
* Not all the training examples are perfectly aligned as observed in this example. This
can hurt model performance for complex sequences. To this end, we can leverage
Spatial Transformer Networks ([Jaderberg et al.](https://arxiv.org/abs/1506.02025))
that can help the model learn affine transformations that maximize its performance.
"""

# Example of how you might use this file when imported:
# if __name__ == "__main__":
#     # 1. Load and prepare data (This part needs to be adapted based on how data is stored/accessed)
#     # Example: Assume words_list is loaded from a file or generated
#     # words_list = load_words_list(...)
#     # np.random.shuffle(words_list)
#     # split_idx = int(0.9 * len(words_list))
#     # train_samples = words_list[:split_idx]
#     # ... (rest of the splitting logic) ...
#     # train_img_paths, train_labels = get_image_paths_and_labels(train_samples)
#     # ... (get paths/labels for val/test) ...
#     # train_labels_cleaned = clean_labels(train_labels)
#     # ... (clean val/test labels) ...

#     # 2. Determine characters and max_len from training data
#     # characters = set()
#     # max_len = 0
#     # for label in train_labels_cleaned:
#     #     for char in label:
#     #         characters.add(char)
#     #     max_len = max(max_len, len(label))
#     # characters = sorted(list(characters))
#     # print("Maximum length: ", max_len)
#     # print("Vocab size: ", len(characters))

#     # 3. Create lookup layers
#     # char_to_num = StringLookup(vocabulary=list(characters), mask_token=None)
#     # num_to_char = StringLookup(vocabulary=char_to_num.get_vocabulary(), mask_token=None, invert=True)

#     # 4. Prepare datasets
#     # train_ds = prepare_dataset(train_img_paths, train_labels_cleaned, char_to_num, max_len)
#     # validation_ds = prepare_dataset(validation_img_paths, validation_labels_cleaned, char_to_num, max_len)
#     # test_ds = prepare_dataset(test_img_paths, test_labels_cleaned, char_to_num, max_len)

#     # 5. Build model
#     # model = build_model(char_to_num)
#     # model.summary()

#     # 6. Prepare for evaluation callback
#     # validation_images_batches = []
#     # validation_labels_batches = []
#     # for batch in validation_ds:
#     #     validation_images_batches.append(batch["image"])
#     #     validation_labels_batches.append(batch["label"])

#     # 7. Create prediction model and callback
#     # prediction_model = keras.models.Model(
#     #     model.get_layer(name="image").output, model.get_layer(name="dense2").output
#     # )
#     # edit_distance_callback = EditDistanceCallback(prediction_model, validation_images_batches, validation_labels_batches, max_len)

#     # 8. Train the model
#     # epochs = 50 # Set desired epochs
#     # history = model.fit(
#     #     train_ds,
#     #     validation_data=validation_ds,
#     #     epochs=epochs,
#     #     callbacks=[edit_distance_callback],
#     # )

#     # 9. Inference/Evaluation (optional)
#     # ... use prediction_model and decode_batch_predictions ...
#     pass # Placeholder for the main execution block