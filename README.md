# Waste Image Classification (12 classes)

Group project for **DS3122 Data Modeling** at Umm Al-Qura University.
The task is to classify waste images into 12 categories (battery, biological, brown-glass, cardboard, clothes, green-glass, metal, paper, plastic, shoes, trash, white-glass) and compare deep learning with classical machine learning on the same fixed split.

Dataset: [Garbage Classification (12 classes), Kaggle](https://www.kaggle.com/datasets/mostafaabla/garbage-classification). The images are **not** included in this repository.

## Data preparation
- 15,515 images scanned, 0 corrupted files.
- 6 images from 3 duplicate groups with conflicting labels removed, then 16 more duplicate copies removed (MD5 hashes), leaving **15,493** images.
- Stratified split (seed 42): 10,845 train / 2,324 validation / 2,324 test, resized to 128 x 128.
- The classes are imbalanced (8.77x between the largest and smallest class), so macro-F1 is the main metric and class weights are used.

## Models and test results

| Model | Accuracy | Macro-F1 |
|---|---|---|
| MobileNetV2 (fine-tuned, ImageNet weights) | 0.9367 | 0.9113 |
| CNN from scratch (4 conv blocks + dropout 0.5) | 0.7883 | 0.7192 |
| SVM (HOG features, RBF kernel, C = 10) | 0.7048 | 0.5804 |
| Random Forest (HOG features, 400 trees) | 0.5374 | 0.3751 |

HOG settings: 9 orientations, 16 x 16 pixels per cell, 2 x 2 cells per block, L2-Hys (1,764 features per image).

## Limitation
Intermediate CNN variants were also evaluated on the test split during development, so the test set was not completely untouched. The final scores should be read with that in mind.

## How to run
1. Download the dataset from Kaggle and place it in Google Drive under `DS3122_Project/garbage_classification-2`.
2. Open `garbage_classification.ipynb` in Google Colab and run the cells in order. The notebook mounts Google Drive and expects the paths above.

Python libraries: TensorFlow/Keras, scikit-learn, scikit-image, NumPy, pandas, Matplotlib, Pillow, joblib (see `requirements.txt`).
