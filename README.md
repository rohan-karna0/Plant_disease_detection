# Plant Disease Detection (CNN)

A Jupyter notebook project that trains a convolutional neural network in TensorFlow/Keras to classify plant leaf images as healthy or diseased, using data derived from the [PlantVillage](https://github.com/spMohanty/PlantVillage-Dataset) dataset.

The main notebook is `Plant_Disease_detection_using_CNN.ipynb`.

## What it does

- Loads RGB leaf images from class folders (one folder per disease or healthy class).
- Splits data into training, validation, and test sets (80% / 10% / 10% by default).
- Applies resizing, pixel rescaling to \[0, 1\], and data augmentation (random flips and rotation) on the training set.
- Trains a custom CNN with convolutional blocks, max pooling, dropout, and a softmax classifier.
- Plots training history and includes helpers to run inference with a predicted label and confidence score.

## Dataset

The notebook is set up for images organized like the PlantVillage layout: each **class** is a **subfolder** under a single root directory.

The notebook text describes a subset that can include classes such as:

- `Potato___Early_blight`
- `Potato___healthy`
- `Potato___Late_blight`
- `Tomato_Late_blight`
- `Tomato_Leaf_Mold`

The code infers the number of classes from the folders present. If you use a different subset, update `n_classes` in the model definition to match `len(class_names)`.

**Example path in the notebook (Google Colab):** `/content/drive/MyDrive/PlantVillage`  
For local runs, change the path passed to `tf.keras.preprocessing.image_dataset_from_directory` to your dataset root.

## Requirements

- Python 3.x
- TensorFlow (with Keras)
- NumPy
- Matplotlib
- OpenCV (`opencv-python`) — imported in the notebook; install if you use code paths that rely on it

Install example:

```bash
pip install tensorflow numpy matplotlib opencv-python
```

A GPU is optional but speeds up training.

## How to run

1. Place your PlantVillage-style folder (or subset) on disk or upload it (e.g. Google Drive for Colab).
2. Open `Plant_Disease_detection_using_CNN.ipynb` in Jupyter, VS Code, or Google Colab.
3. **Adjust the data path** in the cell that calls `image_dataset_from_directory` so it points to your image root.
4. If you are **not** using Google Colab, remove or skip the cell that mounts Google Drive and keep the TensorFlow / visualization imports you need.
5. Run all cells in order. Training is configured for up to **50 epochs** with batch size **32** and input size **256×256** (see `BATCH_SIZE`, `IMAGE_SIZE`, `EPOCHS` in the notebook).

## Model (summary)

- **Input:** Batches of 256×256 RGB images (after resize/rescale layers).
- **Blocks:** Five `Conv2D` stages with ReLU, `MaxPooling2D`, and **dropout (0.5)** after each pooling layer; then `Flatten`, `Dense(64)`, dropout, and `Dense(n_classes, softmax)`.
- **Training:** Adam optimizer, `SparseCategoricalCrossentropy` (from logits disabled), metric **accuracy**.
- **Parameters:** On the three-class run saved in the notebook, the model summary reports on the order of **~278k** trainable parameters.

Results depend on your exact images, split, and whether training runs to completion. The notebook includes logged metrics per epoch and evaluation on the test partition.

## Project layout

```
Plant_Disease_Detection/
├── README.md
└── Plant_Disease_detection_using_CNN.ipynb
```

Add your dataset separately; it is not included in this repository.

## Disclaimer

This is an educational / research-style classifier. It is **not** a substitute for professional agricultural diagnosis. Always verify critical crop health decisions with experts and appropriate field inspection.
