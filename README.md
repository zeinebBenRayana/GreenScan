# GreenScan 🌿

Plant leaf disease classification using deep learning, transfer learning and explainable AI.

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white) ![TensorFlow](https://img.shields.io/badge/TensorFlow-FF6F00?logo=tensorflow&logoColor=white) ![Keras](https://img.shields.io/badge/Keras-D00000?logo=keras&logoColor=white)

## Overview

GreenScan extends GreenMind, an earlier Samsung Innovation Campus academic prototype, into a more advanced image classification training pipeline. The goal is to support leaf-level disease identification and targeted crop care.

## Original GreenMind prototype

The earlier application demonstrated image upload, disease classification, prediction confidence, care tips and downloadable PDF reports for tomato, potato and pepper leaves. These screenshots and video document that earlier prototype, not a deployed interface for the current model. The original interface source code is unavailable.

![Original interface](docs/greenmind-prototype/interface.png)

![Prediction example](docs/greenmind-prototype/prediction.png)

[Watch the original application demo (MP4)](docs/greenmind-prototype/demo.mp4)

## GreenScan training pipeline

- PlantVillage color dataset: approximately 54,000 images across 38 classes.
- Stratified 75/15/10 train, validation and test split.
- 224 × 224 RGB inputs, augmentation and prefetched TensorFlow datasets.
- ImageNet-pretrained EfficientNetB0, custom classification head and two-phase fine-tuning.
- Adam, early stopping, checkpoints and learning-rate scheduling.
- Test accuracy, classification report, confusion matrix and Grad-CAM visualizations.
- Keras, TensorFlow SavedModel and float16 TFLite export, with a label map.

```mermaid
flowchart TD
 A[PlantVillage images] --> B[Stratified split]
 B --> C[Resize and training augmentation]
 C --> D[EfficientNetB0 backbone]
 D --> E[Global average pooling and batch normalization]
 E --> F[Dense 512 GELU and dropout]
 F --> G[Dense 256 GELU and dropout]
 G --> H[Softmax classification]
 H --> I[Evaluation and Grad-CAM]
 H --> J[Keras / SavedModel / TFLite export]
```

Training uses a frozen backbone for up to 10 epochs at 0.001, followed by partial unfreezing for up to 20 epochs at 0.0001.

## Getting started

Python 3.11 or 3.12 is suggested. A GPU is recommended for training.

```bash
pip install -r requirements.txt
jupyter notebook notebooks/GreenScan.ipynb
```

Download the [PlantVillage dataset](https://www.kaggle.com/datasets/abdallahalidev/plantvillage-dataset). Set `DATA_ROOT` in the notebook to the color directory containing class subfolders, and `OUTPUT_DIR` to your preferred output location. Run the cells in order. Kaggle users can attach the dataset directly and enable a GPU.

After training and export, run from the repository root:

```bash
python src/predict.py leaf.jpg --model outputs/exports/plant_model.keras --labels outputs/exports/label_map.json
```

## Evaluation and limitations

The notebook implements held-out evaluation and explainability. Saved training metrics and trained weights are not included in this release; retraining is required to reproduce results. The inference helper is newly added and has not been tested with trained weights. Prediction confidence is not measured test accuracy. PlantVillage images may differ from real field conditions; this is an educational prototype, not a definitive agricultural diagnosis tool.

## Project history

GreenScan is the evolution of GreenMind, a plant disease detection project I initially developed during the Samsung Innovation Campus program.

- **GreenMind — Samsung Innovation Campus:** As team leader, I developed an end-to-end plant disease detection prototype, from dataset preparation and CNN model comparison to application development, disease prediction, care recommendations and automated PDF report generation.

- **GreenScan — Academic AI Project:** I further developed the original concept by expanding the classification pipeline to 38 classes, implementing EfficientNetB0 transfer learning, fine-tuning, Grad-CAM explainability and TensorFlow Lite optimization.

This project reflects my interest in applied artificial intelligence, computer vision and developing practical solutions to real-world agricultural challenges.
