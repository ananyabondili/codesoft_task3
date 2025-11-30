# iris_classification.py
"""
Iris Flower Classification
- Tries to load 'Iris.csv' from current directory (Kaggle dataset).
- If not available, uses sklearn's built-in iris dataset.
- Trains Logistic Regression and RandomForest, evaluates both, saves best model.
"""

import os
import pandas as pd
import numpy as np
from sklearn import datasets
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt
import joblib

def load_dataset():
    csv_path = "Iris.csv"  # common filename in kaggle download
    if os.path.exists(csv_path):
        print(f"Loading dataset from local file: {csv_path}")
        df = pd.read_csv(csv_path)
        # Kaggle file often contains an Id column named 'Id' or 'id'
        # Drop it if present
        for col in ["Id", "ID", "id"]:
            if col in df.columns:
                df = df.drop(columns=[col])
        # If dataset has column 'Species' or 'species' detect it
        cols_lower = [c.lower() for c in df.columns]
        # Standardize column names if necessary
        if "species" in cols_lower:
            species_col = df.columns[cols_lower.index("species")]
        elif "class" in cols_lower:
            species_col = df.columns[cols_lower.index("class")]
        else:
            # assume last column is label
            species_col = df.columns[-1]
        X = df.drop(columns=[species_col]).values
        y = df[species_col].values
        # encode y if strings
        if y.dtype == object or y.dtype == '<U' or y.dtype == '<S':
            le = LabelEncoder()
            y = le.fit_transform(y)
            label_map = dict(enumerate(le.classes_))
        else:
            label_map = None
        feature_names = list(df.drop(columns=[species_col]).columns)
        return X, y, feature_names, label_map
    else:
        print("Local 'Iris.csv' not found. Loading sklearn's built-in iris dataset.")
        data = datasets.load_iris()
        X = data.data
        y = data.target
        feature_names = data.feature_names
        label_map = dict(enumerate(data.target_names))
        return X, y, feature_names, label_map

def plot_confusion_matrix(cm, classes, title="Confusion matrix"):
    fig, ax = plt.subplots(figsize=(5,4))
    im = ax.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
    ax.figure.colorbar(im, ax=ax)
    ax.set(xticks=np.arange(cm.shape[1]),
           yticks=np.arange(cm.shape[0]),
           xticklabels=classes, yticklabels=classes,
           ylabel='True label', xlabel='Predicted label',
           title=title)
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right",
             rotation_mode="anchor")
    thresh = cm.max() / 2.
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, format(cm[i, j], 'd'),
                    ha="center", va="center",
                    color="white" if cm[i, j] > thresh else "black")
    fig.tight_layout()
    plt.show()

def main():
    X, y, feature_names, label_map = load_dataset()
    print("Features:", feature_names)
    if label_map:
        print("Label map (index -> class):", label_map)

    # Train/test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Models to train
    models = {
        "LogisticRegression": LogisticRegression(max_iter=200, random_state=42),
        "RandomForest": RandomForestClassifier(n_estimators=100, random_state=42)
    }

    results = {}
    for name, model in models.items():
        print(f"\nTraining {name} ...")
        model.fit(X_train_scaled, y_train)
        y_pred = model.predict(X_test_scaled)
        acc = accuracy_score(y_test, y_pred)
        print(f"{name} Accuracy: {acc:.4f}")
        print("Classification Report:")
        print(classification_report(y_test, y_pred, target_names=[label_map[i] for i in sorted(label_map)] if label_map else None))
        cm = confusion_matrix(y_test, y_pred)
        plot_confusion_matrix(cm, classes=[label_map[i] for i in sorted(label_map)] if label_map else [str(i) for i in sorted(set(y))],
                              title=f"{name} Confusion Matrix")
        results[name] = {"model": model, "accuracy": acc, "confusion_matrix": cm}

    # Choose best model by accuracy and save it + scaler
    best_name = max(results.keys(), key=lambda k: results[k]["accuracy"])
    best_model = results[best_name]["model"]
    print(f"\nBest model: {best_name} with accuracy {results[best_name]['accuracy']:.4f}")

    save_path = "best_iris_model.joblib"
    joblib.dump({"model": best_model, "scaler": scaler, "label_map": label_map, "features": feature_names}, save_path)
    print(f"Saved best model and scaler to '{save_path}'")

if __name__ == "__main__":
    main()
