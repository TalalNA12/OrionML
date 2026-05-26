import os
import shutil
import tempfile
import zipfile
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler, MinMaxScaler
from sklearn.utils.class_weight import compute_class_weight
from sklearn.utils import resample
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
)

from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier


# ---------------------------------------------------------
# Streamlit Page Setup
# ---------------------------------------------------------
st.set_page_config(
    page_title="OrionML",
    page_icon="🌌",
    layout="wide",
)


SUPPORTED_IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".gif"}


# ---------------------------------------------------------
# Shared Helper Functions
# ---------------------------------------------------------
def show_header():
    st.title("🌌 OrionML")
    st.subheader("Interactive AutoML Pipeline")
    st.write(
        """
        OrionML is an end-to-end machine learning pipeline that guides users through
        dataset ingestion, schema discovery, preprocessing, model selection,
        training, and evaluation inside one interactive interface.
        """
    )


def plot_confusion_matrix(cm, class_names):
    fig, ax = plt.subplots(figsize=(7, 5))
    image = ax.imshow(cm)

    ax.set_title("Confusion Matrix")
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")

    ax.set_xticks(np.arange(len(class_names)))
    ax.set_yticks(np.arange(len(class_names)))

    ax.set_xticklabels(class_names, rotation=45, ha="right")
    ax.set_yticklabels(class_names)

    for i in range(len(class_names)):
        for j in range(len(class_names)):
            ax.text(j, i, cm[i, j], ha="center", va="center")

    fig.colorbar(image)
    fig.tight_layout()
    st.pyplot(fig)


def plot_training_history(history):
    if history is None:
        return

    st.write("### Training Curves")

    col1, col2 = st.columns(2)

    with col1:
        fig, ax = plt.subplots()
        ax.plot(history.history["accuracy"], label="Training Accuracy")
        ax.plot(history.history["val_accuracy"], label="Validation Accuracy")
        ax.set_title("Accuracy Curve")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Accuracy")
        ax.legend()
        st.pyplot(fig)

    with col2:
        fig, ax = plt.subplots()
        ax.plot(history.history["loss"], label="Training Loss")
        ax.plot(history.history["val_loss"], label="Validation Loss")
        ax.set_title("Loss Curve")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Loss")
        ax.legend()
        st.pyplot(fig)


def show_metrics(y_true, y_pred, class_names):
    labels = np.arange(len(class_names))

    accuracy = accuracy_score(y_true, y_pred)
    precision = precision_score(
        y_true,
        y_pred,
        average="weighted",
        zero_division=0,
        labels=labels,
    )
    recall = recall_score(
        y_true,
        y_pred,
        average="weighted",
        zero_division=0,
        labels=labels,
    )
    f1 = f1_score(
        y_true,
        y_pred,
        average="weighted",
        zero_division=0,
        labels=labels,
    )

    st.write("## Evaluation Metrics")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Accuracy", f"{accuracy:.4f}")
    col2.metric("Precision", f"{precision:.4f}")
    col3.metric("Recall", f"{recall:.4f}")
    col4.metric("F1-Score", f"{f1:.4f}")

    st.write("### Classification Report")
    report = classification_report(
        y_true,
        y_pred,
        labels=labels,
        target_names=[str(name) for name in class_names],
        zero_division=0,
    )
    st.code(report)

    st.write("### Confusion Matrix")
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    plot_confusion_matrix(cm, [str(name) for name in class_names])


# ---------------------------------------------------------
# Data Loading for Tabular Datasets
# ---------------------------------------------------------
def load_tabular_dataset(uploaded_file):
    file_name = uploaded_file.name.lower()

    if file_name.endswith(".csv"):
        try:
            return pd.read_csv(uploaded_file)
        except UnicodeDecodeError:
            uploaded_file.seek(0)
            return pd.read_csv(uploaded_file, encoding="latin-1")

    if file_name.endswith(".json"):
        return pd.read_json(uploaded_file)

    if file_name.endswith(".parquet"):
        return pd.read_parquet(uploaded_file)

    raise ValueError("Unsupported file format.")


def detect_column_types(df):
    numerical_columns = df.select_dtypes(include=["int64", "float64", "int32", "float32"]).columns.tolist()
    categorical_columns = df.select_dtypes(include=["object", "category", "bool"]).columns.tolist()

    return numerical_columns, categorical_columns


def handle_missing_values(df, strategy, target_column):
    df = df.copy()

    if strategy == "Remove rows with missing values":
        df = df.dropna()
        return df

    if strategy == "Fill numerical with mean, categorical with mode":
        for column in df.columns:
            if column == target_column:
                df[column] = df[column].fillna(df[column].mode()[0])
            elif pd.api.types.is_numeric_dtype(df[column]):
                df[column] = df[column].fillna(df[column].mean())
            else:
                df[column] = df[column].fillna(df[column].mode()[0])

    elif strategy == "Fill numerical with median, categorical with mode":
        for column in df.columns:
            if column == target_column:
                df[column] = df[column].fillna(df[column].mode()[0])
            elif pd.api.types.is_numeric_dtype(df[column]):
                df[column] = df[column].fillna(df[column].median())
            else:
                df[column] = df[column].fillna(df[column].mode()[0])

    return df


def remove_outliers_iqr(df, numerical_columns):
    df = df.copy()

    for column in numerical_columns:
        q1 = df[column].quantile(0.25)
        q3 = df[column].quantile(0.75)
        iqr = q3 - q1

        lower_bound = q1 - 1.5 * iqr
        upper_bound = q3 + 1.5 * iqr

        df = df[(df[column] >= lower_bound) & (df[column] <= upper_bound)]

    return df


def preprocess_tabular_data(
    df,
    target_column,
    feature_columns,
    missing_strategy,
    outlier_strategy,
    encoding_strategy,
    scaling_strategy,
):
    df = df.copy()

    selected_columns = feature_columns + [target_column]
    df = df[selected_columns]

    df = handle_missing_values(df, missing_strategy, target_column)

    numerical_columns, categorical_columns = detect_column_types(df)

    if target_column in numerical_columns:
        numerical_columns.remove(target_column)

    if target_column in categorical_columns:
        categorical_columns.remove(target_column)

    if outlier_strategy == "Remove outliers using IQR":
        df = remove_outliers_iqr(df, numerical_columns)

    X = df[feature_columns].copy()
    y = df[target_column].copy()

    if encoding_strategy == "One-Hot Encoding":
        X = pd.get_dummies(X, drop_first=True)

    elif encoding_strategy == "Label Encoding":
        for column in X.columns:
            if X[column].dtype == "object" or str(X[column].dtype) == "category":
                encoder = LabelEncoder()
                X[column] = encoder.fit_transform(X[column].astype(str))

    # After encoding, make sure all feature values are numeric
    for column in X.columns:
        if X[column].dtype == "bool":
            X[column] = X[column].astype(int)

    # Encode target labels
    target_encoder = LabelEncoder()
    y_encoded = target_encoder.fit_transform(y.astype(str))

    if scaling_strategy == "Standardization":
        scaler = StandardScaler()
        X = pd.DataFrame(scaler.fit_transform(X), columns=X.columns)

    elif scaling_strategy == "Normalization":
        scaler = MinMaxScaler()
        X = pd.DataFrame(scaler.fit_transform(X), columns=X.columns)

    return X, y_encoded, target_encoder.classes_


# ---------------------------------------------------------
# Tabular MLP Model
# ---------------------------------------------------------
def build_mlp_model(input_dim, num_classes, hidden_units, learning_rate):
    model = tf.keras.Sequential(
        [
            tf.keras.layers.Input(shape=(input_dim,)),
            tf.keras.layers.Dense(hidden_units, activation="relu"),
            tf.keras.layers.Dropout(0.3),
            tf.keras.layers.Dense(hidden_units // 2, activation="relu"),
            tf.keras.layers.Dense(num_classes, activation="softmax"),
        ]
    )

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    return model


# ---------------------------------------------------------
# Mode 1: Tabular Classification
# ---------------------------------------------------------
def tabular_classification_mode():
    st.header("📊 Tabular Classification")

    st.write(
        """
        This mode supports CSV, JSON, and Parquet datasets. It automatically detects
        numerical and categorical columns, allows preprocessing choices, and trains
        classical or neural network models.
        """
    )

    uploaded_file = st.file_uploader(
        "Upload a tabular dataset",
        type=["csv", "json", "parquet"],
        key="tabular_file",
    )

    if uploaded_file is None:
        st.warning("Upload a CSV, JSON, or Parquet file to begin.")
        return

    try:
        df = load_tabular_dataset(uploaded_file)
    except Exception as error:
        st.error(f"Could not load dataset: {error}")
        return

    st.success("Dataset loaded successfully.")

    st.write("### Dataset Preview")
    st.dataframe(df.head(), use_container_width=True)

    st.write("### Dataset Shape")
    st.write(f"Rows: {df.shape[0]} | Columns: {df.shape[1]}")

    numerical_columns, categorical_columns = detect_column_types(df)

    col1, col2 = st.columns(2)

    with col1:
        st.write("### Numerical Columns")
        st.write(numerical_columns if numerical_columns else "No numerical columns detected.")

    with col2:
        st.write("### Categorical Columns")
        st.write(categorical_columns if categorical_columns else "No categorical columns detected.")

    st.write("### Missing Values")
    st.dataframe(df.isnull().sum().rename("Missing Values"), use_container_width=True)

    target_column = st.selectbox("Select target column", df.columns)

    available_features = [column for column in df.columns if column != target_column]

    feature_columns = st.multiselect(
        "Select feature columns",
        available_features,
        default=available_features,
    )

    if not feature_columns:
        st.error("Please select at least one feature column.")
        return

    st.write("## Preprocessing Options")

    col1, col2 = st.columns(2)

    with col1:
        missing_strategy = st.selectbox(
            "Missing value handling",
            [
                "Remove rows with missing values",
                "Fill numerical with mean, categorical with mode",
                "Fill numerical with median, categorical with mode",
            ],
        )

        encoding_strategy = st.selectbox(
            "Categorical encoding",
            [
                "One-Hot Encoding",
                "Label Encoding",
            ],
        )

    with col2:
        outlier_strategy = st.selectbox(
            "Outlier handling",
            [
                "Ignore outliers",
                "Remove outliers using IQR",
            ],
        )

        scaling_strategy = st.selectbox(
            "Feature scaling",
            [
                "No scaling",
                "Standardization",
                "Normalization",
            ],
        )

    st.write("## Model Selection")

    model_choice = st.selectbox(
        "Choose a model",
        [
            "Naive Bayes",
            "Decision Tree",
            "MLP Neural Network",
        ],
    )

    test_size = st.slider("Test size", min_value=0.1, max_value=0.4, value=0.2)

    if model_choice == "MLP Neural Network":
        st.write("### MLP Settings")

        col1, col2, col3 = st.columns(3)

        with col1:
            epochs = st.slider("Epochs", min_value=5, max_value=100, value=20)

        with col2:
            batch_size = st.selectbox("Batch size", [8, 16, 32, 64], index=2)

        with col3:
            learning_rate = st.selectbox("Learning rate", [0.001, 0.0005, 0.0001], index=0)

        hidden_units = st.selectbox("Hidden layer units", [32, 64, 128, 256], index=1)

    if st.button("Train Selected Model", key="train_tabular"):
        try:
            X, y, class_names = preprocess_tabular_data(
                df=df,
                target_column=target_column,
                feature_columns=feature_columns,
                missing_strategy=missing_strategy,
                outlier_strategy=outlier_strategy,
                encoding_strategy=encoding_strategy,
                scaling_strategy=scaling_strategy,
            )

            if len(np.unique(y)) < 2:
                st.error("The target column must contain at least two classes.")
                return

            class_counts = pd.Series(y).value_counts()

            if class_counts.min() >= 2:
                stratify_value = y
            else:
                stratify_value = None
                st.warning(
                    """
                    Some target classes have fewer than 2 samples, so stratified splitting has been disabled.
                    Make sure you selected a proper classification target column.
                    """
                )

            X_train, X_test, y_train, y_test = train_test_split(
                X,
                y,
                test_size=test_size,
                random_state=42,
                stratify=stratify_value,
            )

            if model_choice == "Naive Bayes":
                model = GaussianNB()
                model.fit(X_train, y_train)
                y_pred = model.predict(X_test)

                st.success("Naive Bayes model trained successfully.")
                show_metrics(y_test, y_pred, class_names)

            elif model_choice == "Decision Tree":
                model = DecisionTreeClassifier(random_state=42)
                model.fit(X_train, y_train)
                y_pred = model.predict(X_test)

                st.success("Decision Tree model trained successfully.")
                show_metrics(y_test, y_pred, class_names)

            elif model_choice == "MLP Neural Network":
                model = build_mlp_model(
                    input_dim=X_train.shape[1],
                    num_classes=len(class_names),
                    hidden_units=hidden_units,
                    learning_rate=learning_rate,
                )

                history = model.fit(
                    X_train,
                    y_train,
                    validation_data=(X_test, y_test),
                    epochs=epochs,
                    batch_size=batch_size,
                    verbose=0,
                )

                probabilities = model.predict(X_test, verbose=0)
                y_pred = np.argmax(probabilities, axis=1)

                st.success("MLP Neural Network trained successfully.")
                show_metrics(y_test, y_pred, class_names)
                plot_training_history(history)

        except Exception as error:
            st.error(f"Training failed: {error}")


# ---------------------------------------------------------
# Image Dataset Helper Functions
# ---------------------------------------------------------
def safe_extract_zip(uploaded_file, extract_dir):
    zip_path = Path(extract_dir) / "uploaded_images.zip"

    with open(zip_path, "wb") as file:
        file.write(uploaded_file.getbuffer())

    with zipfile.ZipFile(zip_path, "r") as zip_ref:
        for member in zip_ref.namelist():
            member_path = Path(extract_dir) / member

            if not str(member_path.resolve()).startswith(str(Path(extract_dir).resolve())):
                raise Exception("Unsafe ZIP file detected.")

        zip_ref.extractall(extract_dir)

    zip_path.unlink(missing_ok=True)


def find_image_dataset_root(base_dir):
    base_dir = Path(base_dir)

    candidates = [base_dir] + [path for path in base_dir.rglob("*") if path.is_dir()]

    best_candidate = base_dir
    best_score = 0

    for candidate in candidates:
        class_dirs = [path for path in candidate.iterdir() if path.is_dir()]
        score = 0

        for class_dir in class_dirs:
            has_images = any(
                image.suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS
                for image in class_dir.rglob("*")
            )

            if has_images:
                score += 1

        if score > best_score:
            best_candidate = candidate
            best_score = score

    return best_candidate


def inspect_image_dataset(dataset_root):
    class_info = {}

    for item in sorted(Path(dataset_root).iterdir()):
        if item.is_dir():
            images = [
                path
                for path in item.rglob("*")
                if path.suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS
            ]

            if images:
                class_info[item.name] = len(images)

    return class_info


def build_cnn_model(image_size, num_classes, learning_rate):
    model = tf.keras.Sequential(
        [
            tf.keras.layers.Input(shape=(image_size, image_size, 3)),
            tf.keras.layers.Conv2D(32, (3, 3), activation="relu"),
            tf.keras.layers.MaxPooling2D((2, 2)),
            tf.keras.layers.Conv2D(64, (3, 3), activation="relu"),
            tf.keras.layers.MaxPooling2D((2, 2)),
            tf.keras.layers.Conv2D(128, (3, 3), activation="relu"),
            tf.keras.layers.MaxPooling2D((2, 2)),
            tf.keras.layers.Flatten(),
            tf.keras.layers.Dense(128, activation="relu"),
            tf.keras.layers.Dropout(0.3),
            tf.keras.layers.Dense(num_classes, activation="softmax"),
        ]
    )

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    return model


# ---------------------------------------------------------
# Mode 2: Image Classification with CNN
# ---------------------------------------------------------
def image_classification_mode():
    st.header("🖼️ Image Classification - CNN")

    st.write(
        """
        This mode supports image classification using a ZIP dataset. The ZIP should
        contain folders where each folder represents one class.
        """
    )

    uploaded_zip = st.file_uploader(
        "Upload image dataset ZIP",
        type=["zip"],
        key="image_zip",
    )

    st.write("### CNN Settings")

    col1, col2, col3 = st.columns(3)

    with col1:
        image_size = st.selectbox("Image size", [64, 96, 128], index=0)

    with col2:
        batch_size = st.selectbox("Batch size", [8, 16, 32], index=1, key="cnn_batch")

    with col3:
        epochs = st.slider("Epochs", min_value=3, max_value=30, value=8, key="cnn_epochs")

    validation_split = st.slider(
        "Validation split",
        min_value=0.1,
        max_value=0.4,
        value=0.2,
        key="cnn_validation",
    )

    learning_rate = st.selectbox(
        "Learning rate",
        [0.001, 0.0005, 0.0001],
        index=0,
        key="cnn_lr",
    )

    if uploaded_zip is None:
        st.warning("Upload a ZIP dataset to begin.")
        return

    with tempfile.TemporaryDirectory() as temp_dir:
        try:
            safe_extract_zip(uploaded_zip, temp_dir)
            dataset_root = find_image_dataset_root(temp_dir)
            class_info = inspect_image_dataset(dataset_root)

            if len(class_info) < 2:
                st.error("Dataset must contain at least two class folders with images.")
                return

            st.success("Image dataset loaded successfully.")

            col1, col2, col3 = st.columns(3)

            col1.metric("Detected Classes", len(class_info))
            col2.metric("Total Images", sum(class_info.values()))
            col3.metric("Dataset Root", Path(dataset_root).name)

            st.write("### Class Distribution")
            st.bar_chart(class_info)

            st.write("### Preprocessing Applied")
            st.info(
                f"""
                Images will be resized to {image_size}x{image_size}, converted to RGB,
                batched, and normalized from pixel range 0-255 to 0-1.
                """
            )

            if st.button("Train CNN Model", key="train_cnn"):
                with st.spinner("Training CNN model..."):
                    train_ds = tf.keras.utils.image_dataset_from_directory(
                        dataset_root,
                        validation_split=validation_split,
                        subset="training",
                        seed=42,
                        image_size=(image_size, image_size),
                        batch_size=batch_size,
                        label_mode="int",
                    )

                    val_ds = tf.keras.utils.image_dataset_from_directory(
                        dataset_root,
                        validation_split=validation_split,
                        subset="validation",
                        seed=42,
                        image_size=(image_size, image_size),
                        batch_size=batch_size,
                        label_mode="int",
                    )

                    class_names = train_ds.class_names

                    normalization_layer = tf.keras.layers.Rescaling(1.0 / 255)

                    train_ds = train_ds.map(lambda x, y: (normalization_layer(x), y))
                    val_ds = val_ds.map(lambda x, y: (normalization_layer(x), y))

                    autotune = tf.data.AUTOTUNE

                    train_ds = train_ds.cache().shuffle(1000).prefetch(buffer_size=autotune)
                    val_ds = val_ds.cache().prefetch(buffer_size=autotune)

                    model = build_cnn_model(
                        image_size=image_size,
                        num_classes=len(class_names),
                        learning_rate=learning_rate,
                    )

                    history = model.fit(
                        train_ds,
                        validation_data=val_ds,
                        epochs=epochs,
                        verbose=0,
                    )

                    y_true = []
                    y_pred = []

                    for images, labels in val_ds:
                        predictions = model.predict(images, verbose=0)
                        y_true.extend(labels.numpy())
                        y_pred.extend(np.argmax(predictions, axis=1))

                    y_true = np.array(y_true)
                    y_pred = np.array(y_pred)

                st.success("CNN model trained successfully.")
                show_metrics(y_true, y_pred, class_names)
                plot_training_history(history)

        except zipfile.BadZipFile:
            st.error("Invalid ZIP file. Please upload a valid ZIP dataset.")
        except Exception as error:
            st.error(f"Image pipeline failed: {error}")


# ---------------------------------------------------------
# Text / LSTM Helper Functions
# ---------------------------------------------------------
def build_lstm_model(vocab_size, max_length, num_classes, learning_rate):
    model = tf.keras.Sequential(
        [
            tf.keras.layers.Input(shape=(max_length,)),
            tf.keras.layers.Embedding(input_dim=vocab_size, output_dim=64),
            tf.keras.layers.LSTM(64),
            tf.keras.layers.Dropout(0.3),
            tf.keras.layers.Dense(64, activation="relu"),
            tf.keras.layers.Dense(num_classes, activation="softmax"),
        ]
    )

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    return model


# ---------------------------------------------------------
# Mode 3: Text / Sequence Classification with LSTM
# ---------------------------------------------------------
def text_sequence_classification_mode():
    st.header("📝 Text / Sequence Classification - LSTM")

    st.write(
        """
        This mode supports text or sequence classification using an LSTM model.
        Upload a CSV file with one text/sequence column and one target label column.
        """
    )

    uploaded_file = st.file_uploader(
        "Upload CSV text dataset",
        type=["csv"],
        key="text_file",
    )

    if uploaded_file is None:
        st.warning("Upload a CSV file to begin.")
        return

    try:
        df = pd.read_csv(uploaded_file)
    except UnicodeDecodeError:
        uploaded_file.seek(0)
        try:
            df = pd.read_csv(uploaded_file, encoding="latin-1")
        except Exception as error:
            st.error(f"Could not load CSV file with latin-1 encoding: {error}")
            return
    except Exception as error:
        st.error(f"Could not load CSV file: {error}")
        return

    st.success("Text dataset loaded successfully.")

    st.write("### Dataset Preview")
    st.dataframe(df.head(), use_container_width=True)

    text_column = st.selectbox("Select text/sequence column", df.columns)

    possible_target_columns = [column for column in df.columns if column != text_column]

    if not possible_target_columns:
        st.error("The dataset must contain at least one target column besides the text column.")
        return

    target_column = st.selectbox(
        "Select target column",
        possible_target_columns,
    )

    st.write("### Target Column Summary")
    target_counts = df[target_column].value_counts()
    st.dataframe(target_counts.rename("Count"), use_container_width=True)

    if target_counts.min() < 2:
        st.warning(
            """
            One or more target classes have fewer than 2 examples.
            The model may not train reliably on this dataset.
            """
        )

    st.write("## LSTM Preprocessing Options")

    col1, col2, col3 = st.columns(3)

    with col1:
        vocab_size = st.selectbox("Vocabulary size", [1000, 3000, 5000, 10000], index=2)

    with col2:
        max_length = st.selectbox("Maximum sequence length", [50, 100, 150, 200], index=1)

    with col3:
        test_size = st.slider(
            "Test size",
            min_value=0.1,
            max_value=0.4,
            value=0.2,
            key="lstm_test",
        )

    imbalance_strategy = st.selectbox(
    "Class imbalance handling",
        [
            "None",
            "Balanced class weights",
            "Oversample minority class",
        ],
    )

    st.write("## LSTM Training Options")

    col1, col2, col3 = st.columns(3)

    with col1:
        epochs = st.slider("Epochs", min_value=3, max_value=50, value=10, key="lstm_epochs")

    with col2:
        batch_size = st.selectbox("Batch size", [4, 8, 16, 32], index=1, key="lstm_batch")

    with col3:
        learning_rate = st.selectbox(
            "Learning rate",
            [0.001, 0.0005, 0.0001],
            index=0,
            key="lstm_lr",
        )

    st.info(
        """
        Text preprocessing applied:
        - Convert text into tokens
        - Convert text into fixed-length integer sequences
        - Apply sequence padding / truncation for LSTM input
        """
    )

    if st.button("Train LSTM Model", key="train_lstm"):
        try:
            working_df = df[[text_column, target_column]].copy()
            working_df[text_column] = working_df[text_column].fillna("").astype(str)
            working_df[target_column] = working_df[target_column].fillna(
                working_df[target_column].mode()[0]
            ).astype(str)

            text_data = working_df[text_column].to_numpy(dtype=str)
            labels = working_df[target_column].to_numpy(dtype=str)

            label_encoder = LabelEncoder()
            y = label_encoder.fit_transform(labels).astype(np.int32)
            class_names = [str(label) for label in label_encoder.classes_]

            if len(class_names) < 2:
                st.error("The target column must contain at least two classes.")
                return

            class_counts = pd.Series(y).value_counts()

            if class_counts.min() >= 2:
                stratify_value = y
            else:
                stratify_value = None
                st.warning(
                    """
                    Some target classes have fewer than 2 samples, so stratified splitting has been disabled.
                    Results may be less reliable.
                    """
                )

            X_train_text, X_test_text, y_train, y_test = train_test_split(
                text_data,
                y,
                test_size=test_size,
                random_state=42,
                stratify=stratify_value,
            )

            X_train_text = np.asarray(X_train_text).astype(str)
            X_test_text = np.asarray(X_test_text).astype(str)
            y_train = np.asarray(y_train).astype(np.int32)
            y_test = np.asarray(y_test).astype(np.int32)

            class_weights = None

            # ---------------------------------------------------------
            # Handle class imbalance before text vectorization
            # ---------------------------------------------------------
            if imbalance_strategy == "Balanced class weights":
                class_weights_array = compute_class_weight(
                    class_weight="balanced",
                    classes=np.unique(y_train),
                    y=y_train,
                )

                class_weights = {
                    int(class_label): float(weight)
                    for class_label, weight in zip(np.unique(y_train), class_weights_array)
                }

            elif imbalance_strategy == "Oversample minority class":
                training_data = pd.DataFrame(
                    {
                        "text": X_train_text,
                        "label": y_train,
                    }
                )

                class_counts = training_data["label"].value_counts()

                majority_class = class_counts.idxmax()
                minority_class = class_counts.idxmin()

                majority_data = training_data[training_data["label"] == majority_class]
                minority_data = training_data[training_data["label"] == minority_class]

                minority_oversampled = resample(
                    minority_data,
                    replace=True,
                    n_samples=len(majority_data),
                    random_state=42,
                )

                balanced_training_data = pd.concat(
                    [majority_data, minority_oversampled],
                    axis=0,
                )

                balanced_training_data = balanced_training_data.sample(
                    frac=1,
                    random_state=42,
                ).reset_index(drop=True)

                X_train_text = balanced_training_data["text"].to_numpy(dtype=str)
                y_train = balanced_training_data["label"].to_numpy(dtype=np.int32)

            # ---------------------------------------------------------
            # Text vectorization must happen AFTER oversampling
            # ---------------------------------------------------------
            vectorizer = tf.keras.layers.TextVectorization(
                max_tokens=vocab_size,
                output_mode="int",
                output_sequence_length=max_length,
            )

            vectorizer.adapt(X_train_text)

            X_train = vectorizer(X_train_text).numpy().astype(np.int32)
            X_test = vectorizer(X_test_text).numpy().astype(np.int32)

            # ---------------------------------------------------------
            # Build LSTM model
            # ---------------------------------------------------------
            model = build_lstm_model(
                vocab_size=vocab_size,
                max_length=max_length,
                num_classes=len(class_names),
                learning_rate=learning_rate,
            )

            with st.spinner("Training LSTM model..."):
                history = model.fit(
                    X_train,
                    y_train,
                    validation_data=(X_test, y_test),
                    epochs=epochs,
                    batch_size=batch_size,
                    class_weight=class_weights,
                    verbose=0,
                )

            probabilities = model.predict(X_test, verbose=0)
            y_pred = np.argmax(probabilities, axis=1).astype(np.int32)

            st.success("LSTM model trained successfully.")
            show_metrics(y_test, y_pred, class_names)
            plot_training_history(history)

        except Exception as error:
            st.error(f"LSTM training failed: {error}")


# ---------------------------------------------------------
# Main Application
# ---------------------------------------------------------
def main():
    show_header()

    st.sidebar.title("OrionML Navigation")

    pipeline_mode = st.sidebar.radio(
        "Select Pipeline Mode",
        [
            "Tabular Classification",
            "Image Classification - CNN",
            "Text / Sequence Classification - LSTM",
        ],
    )

    st.sidebar.markdown("---")

    st.sidebar.write("### Project Coverage")
    st.sidebar.write("✅ CSV / JSON / Parquet ingestion")
    st.sidebar.write("✅ Schema discovery")
    st.sidebar.write("✅ Missing value handling")
    st.sidebar.write("✅ Outlier handling")
    st.sidebar.write("✅ Encoding and scaling")
    st.sidebar.write("✅ Naive Bayes")
    st.sidebar.write("✅ Decision Tree")
    st.sidebar.write("✅ MLP")
    st.sidebar.write("✅ CNN")
    st.sidebar.write("✅ RNN/LSTM")
    st.sidebar.write("✅ Evaluation metrics")
    st.sidebar.write("✅ Confusion matrix")
    st.sidebar.write("✅ Deep learning curves")

    if pipeline_mode == "Tabular Classification":
        tabular_classification_mode()

    elif pipeline_mode == "Image Classification - CNN":
        image_classification_mode()

    elif pipeline_mode == "Text / Sequence Classification - LSTM":
        text_sequence_classification_mode()


if __name__ == "__main__":
    main()