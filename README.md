# OrionML

## Interactive AutoML Pipeline

OrionML is an interactive Python-based Automated Machine Learning pipeline developed for the CYC367 course project.

The system guides users through the complete machine learning workflow, including dataset ingestion, schema discovery, preprocessing, model selection, model training, and performance evaluation.

## Project Overview

The objective of OrionML is to provide a streamlined end-to-end machine learning pipeline inside a unified interface.

Instead of writing separate scripts for loading data, cleaning data, preprocessing features, selecting models, training, and evaluating performance, OrionML allows the user to complete the full workflow through an interactive Streamlit application.

The project supports multiple dataset types and model categories, including classical machine learning models and deep learning models.

## Key Features

### 1. Data Ingestion

OrionML supports multiple input formats depending on the selected pipeline mode.

Supported dataset types include:

- CSV
- JSON
- Parquet
- ZIP image datasets
- CSV text datasets

### 2. Schema Discovery

For tabular datasets, OrionML automatically detects and displays:

- Dataset shape
- Column names
- Numerical columns
- Categorical columns
- Missing values
- Available feature columns
- Target column options

This helps the user understand the dataset before training a model.

### 3. Dynamic Preprocessing

OrionML allows the user to choose preprocessing steps interactively instead of hardcoding them.

#### Missing Value Handling

Supported options:

- Remove rows with missing values
- Fill numerical columns with mean and categorical columns with mode
- Fill numerical columns with median and categorical columns with mode

#### Outlier Handling

Supported options:

- Ignore outliers
- Remove outliers using the IQR method

#### Categorical Encoding

Supported options:

- One-Hot Encoding
- Label Encoding

#### Feature Scaling

Supported options:

- No scaling
- Standardization
- Normalization

### 4. Model Selection

OrionML allows users to select from multiple machine learning and deep learning models.

#### Classical Machine Learning Models

- Naive Bayes
- Decision Tree

#### Deep Learning Models

- Multi-Layer Perceptron
- Convolutional Neural Network
- LSTM

### 5. Model-Specific Preprocessing

Different models require different data preparation steps. OrionML includes model-specific preprocessing logic.

#### CNN Image Preprocessing

For image classification, OrionML applies:

- ZIP dataset extraction
- Class folder detection
- Image resizing
- RGB image formatting
- Pixel normalization from 0-255 to 0-1

#### LSTM Text / Sequence Preprocessing

For text or sequence classification, OrionML applies:

- Text tokenization
- Text-to-sequence conversion
- Sequence padding
- Fixed time-step formatting

### 6. Model Training

After preprocessing, the selected model is trained using the processed dataset.

The system supports:

- Train/test splitting for tabular and text datasets
- Validation splitting for image datasets
- User-selected training options for deep learning models
- Adjustable epochs, batch size, learning rate, and other model settings

### 7. Model Evaluation

After training, OrionML displays a detailed evaluation report.

Evaluation outputs include:

- Accuracy
- Precision
- Recall
- F1-score
- Classification report
- Confusion matrix

For deep learning models, OrionML also displays:

- Accuracy curve
- Loss curve

## Pipeline Modes

OrionML is divided into three main pipeline modes.

### 1. Tabular Classification

This mode supports structured datasets such as CSV, JSON, and Parquet files.

The user can:

- Upload a tabular dataset
- Preview the dataset
- View numerical and categorical columns
- Select the target column
- Select feature columns
- Choose preprocessing options
- Train a model
- Evaluate model performance

Supported models in this mode:

- Naive Bayes
- Decision Tree
- Multi-Layer Perceptron

### 2. Image Classification - CNN

This mode supports image classification using a Convolutional Neural Network.

The uploaded ZIP file should contain folders where each folder represents one class.

Example dataset structure:

```text
dataset/
├── class_1/
│   ├── image1.png
│   ├── image2.png
│
├── class_2/
│   ├── image1.png
│   ├── image2.png