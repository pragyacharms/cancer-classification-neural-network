# Cancer Classification Using Neural Networks

## Overview
A machine learning and neural network project built with Python, scikit-learn, and TensorFlow/Keras using the Breast Cancer Wisconsin dataset to classify tumors as **Benign** or **Malignant**.

## Dataset
- **Dataset:** Breast Cancer Wisconsin Dataset
- **Features:** Quantitative measurements of cell nuclei characteristics (such as radius, texture, perimeter, area, smoothness, compactness, and symmetry)
- **Classes:** Malignant (`0`) and Benign (`1`)

## Workflow
1. **Data Collection:** Loaded the Breast Cancer Wisconsin dataset and inspected features and target classes.
2. **Data Preprocessing:** Split the data into training and testing sets and standardized features using `StandardScaler`.
3. **Model Development:** Built a feed-forward neural network (`Dense(32, ReLU)` -> `Dense(16, ReLU)` -> `Dense(1, Sigmoid)`) compiled with `Adam` and `binary_crossentropy`.
4. **Model Training & Evaluation:** Trained the model and evaluated performance using test accuracy and a classification report (precision, recall, F1-score).

## Applications
- Medical diagnosis support systems
- Healthcare data analysis and screening workflows
- Clinical decision-support research
