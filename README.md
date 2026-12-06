# Gravitational-waves-glitch-classification
I used k-NN and k-means for classifying and grouping different type of glitches of LIGO using open-source metadata.
If the provided code does not work run in google collab the following,

from pathlib import Path
import py_compile, textwrap, os

script = r'''"""
Gravity Spy glitch-classification project
-----------------------------------------
This script performs:
1. Exploratory data analysis (EDA)
2. Feature engineering and preparation
3. Supervised KNN glitch classification
4. KNN model selection using validation macro-F1
5. Final KNN test evaluation and confusion matrix
6. Unsupervised K-means clustering
7. K-means model selection using silhouette score

Important:
This script classifies/groups known detector glitches. It does NOT determine
whether an unknown detector event is an astrophysical gravitational wave.
"""

import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    ConfusionMatrixDisplay,
    silhouette_score,
)

# ------------------------------------------------------------
# 0. SETTINGS
# ------------------------------------------------------------

CSV_PATH = "trainingset_v1d1_metadata.csv"

# Candidate values for KNN. Values too large for the training set are removed.
KNN_CANDIDATES = [3, 5, 9, 15, 21]

# We will investigate between 2 and 10 K-means clusters.
KMEANS_MIN_CLUSTERS = 2
KMEANS_MAX_CLUSTERS = 10

RANDOM_STATE = 42

# ------------------------------------------------------------
# 1. LOAD DATA AND CHECK THE REQUIRED COLUMNS
# ------------------------------------------------------------

df = pd.read_csv(CSV_PATH)

print("\n========== DATASET OVERVIEW ==========")
print("Shape:", df.shape)
print("\nFirst five rows:")
print(df.head())
print("\nColumns:")
print(df.columns.tolist())

required_columns = ["label", "sample_type"]

for column in required_columns:
    if column not in df.columns:
        raise ValueError(
            f"Required column '{column}' was not found in the CSV file."
        )

# Clean labels and sample-type values.
df["label"] = df["label"].astype("string").str.strip()
df.loc[df["label"] == "", "label"] = pd.NA

df["sample_type_clean"] = (
    df["sample_type"].astype("string").str.strip().str.lower()
)

# The official Gravity Spy sample_type column supplies the original
# Training / Validation / Testing partitions.
train_mask = df["sample_type_clean"].str.contains("train", na=False)
valid_mask = df["sample_type_clean"].str.contains(
    r"valid|val", regex=True, na=False
)
test_mask = df["sample_type_clean"].str.contains("test", na=False)

train = df.loc[train_mask].copy()
valid = df.loc[valid_mask].copy()
test = df.loc[test_mask].copy()

if train.empty or valid.empty or test.empty:
    print("\nValues found in sample_type:")
    print(df["sample_type"].value_counts(dropna=False))
    raise ValueError(
        "Could not identify all three official partitions. "
        "Check the values in the 'sample_type' column."
    )

# Check that a Gravity Spy sample ID has not been assigned to
# more than one partition.
if "gravityspy_id" in df.columns:
    id_partition_counts = (
        df.dropna(subset=["gravityspy_id"])
          .groupby("gravityspy_id")["sample_type_clean"]
          .nunique()
    )

    ids_in_multiple_splits = id_partition_counts[
        id_partition_counts > 1
    ]

    if not ids_in_multiple_splits.empty:
        raise ValueError(
            "At least one gravityspy_id appears in multiple data splits. "
            "Resolve this before modelling to prevent data leakage."
        )

    duplicate_ids = df["gravityspy_id"].duplicated().sum()
    if duplicate_ids:
        print(
            "\nWarning:",
            duplicate_ids,
            "duplicate gravityspy_id rows were found. "
            "Check whether these are repeated samples."
        )

print("\nOriginal sample_type counts:")
print(df["sample_type"].value_counts(dropna=False))

# ------------------------------------------------------------
# 2. EXPLORATORY DATA ANALYSIS (EDA)
# ------------------------------------------------------------

print("\n========== EXPLORATORY DATA ANALYSIS ==========")

print("\nGlitch-class counts in the complete dataset:")
print(df["label"].value_counts(dropna=False))

print("\nGlitch-class counts in the training partition:")
print(train["label"].value_counts(dropna=False))

print("\nClass counts across the official partitions:")
class_split_table = pd.crosstab(
    df["label"],
    df["sample_type"],
)
print(class_split_table)

# Plot class frequencies in the training set.
plt.figure(figsize=(12, 5))
train["label"].value_counts().plot(kind="bar")
plt.title("Gravity Spy Training Set: Number of Samples per Glitch Class")
plt.xlabel("Glitch class")
plt.ylabel("Number of samples")
plt.xticks(rotation=90)
plt.tight_layout()
plt.show()

# ------------------------------------------------------------
# 3. NUMERICAL FEATURES AND FEATURE ENGINEERING
# ------------------------------------------------------------

# These columns are metadata measurements associated with each glitch.
base_features = [
    "peak_frequency",
    "central_freq",
    "bandwidth",
    "duration",
    "amplitude",
    "snr",
]

available_base_features = [
    column for column in base_features if column in df.columns
]

missing_columns = sorted(set(base_features) - set(available_base_features))

if missing_columns:
    print("\nThese requested columns are not present and will be skipped:")
    print(missing_columns)

if not available_base_features:
    raise ValueError("None of the expected numerical feature columns exist.")

# Convert numerical columns to numbers. Invalid entries become NaN.
for column in available_base_features:
    df[column] = pd.to_numeric(df[column], errors="coerce")

# Feature engineering:
# relative bandwidth = bandwidth / central frequency.
# This expresses bandwidth relative to the event's central frequency.
if {"bandwidth", "central_freq"}.issubset(df.columns):
    denominator = df["central_freq"].where(df["central_freq"] > 0)
    df["relative_bandwidth"] = df["bandwidth"] / denominator
    df["relative_bandwidth"] = df["relative_bandwidth"].replace(
        [np.inf, -np.inf], np.nan
    )
    candidate_features = available_base_features + ["relative_bandwidth"]
else:
    candidate_features = available_base_features

# Re-create the three partitions after adding the engineered feature.
train = df.loc[train_mask].copy()
valid = df.loc[valid_mask].copy()
test = df.loc[test_mask].copy()

# Keep features that have at least one observed value in the training set.
features = [
    column
    for column in candidate_features
    if column in train.columns and train[column].notna().any()
]

if not features:
    raise ValueError(
        "No usable numerical features have observed values in the training set."
    )

print("\nFeatures used by both models:")
print(features)

# Remove rows without a label or without any observed feature.
for partition in (train, valid, test):
    partition.dropna(subset=["label"], inplace=True)
    partition.dropna(subset=features, how="all", inplace=True)

# Only evaluate classes that the KNN model has seen during training.
known_classes = set(train["label"].dropna().astype(str).unique())

valid_before = len(valid)
test_before = len(test)

valid = valid[valid["label"].astype(str).isin(known_classes)].copy()
test = test[test["label"].astype(str).isin(known_classes)].copy()

print("\nRows removed because their class was not represented in training:")
print("Validation:", valid_before - len(valid))
print("Testing:", test_before - len(test))

if train.empty or valid.empty or test.empty:
    raise ValueError(
        "At least one partition is empty after cleaning/filtering. "
        "Inspect labels, features, and sample_type."
    )

# Make sure labels are ordinary strings for scikit-learn.
train["label"] = train["label"].astype(str)
valid["label"] = valid["label"].astype(str)
test["label"] = test["label"].astype(str)

print("\nRows available for modelling:")
print("Training:", len(train))
print("Validation:", len(valid))
print("Testing:", len(test))

print("\nTraining feature summary:")
print(train[features].describe().T)

# Plot distributions of the numerical training features.
number_of_features = len(features)
number_of_columns = 3
number_of_rows = int(np.ceil(number_of_features / number_of_columns))

fig, axes = plt.subplots(
    number_of_rows,
    number_of_columns,
    figsize=(13, 3.5 * number_of_rows),
)
axes = np.array(axes).reshape(-1)

for index, column in enumerate(features):
    train[column].dropna().hist(ax=axes[index], bins=30)
    axes[index].set_title(column)
    axes[index].set_xlabel(column)
    axes[index].set_ylabel("Frequency")

for index in range(number_of_features, len(axes)):
    axes[index].set_visible(False)

fig.suptitle("Distributions of Numerical Glitch Features", y=1.02)
plt.tight_layout()
plt.show()

# ------------------------------------------------------------
# 4. KNN: SUPERVISED GLITCH CLASSIFICATION
# ------------------------------------------------------------

print("\n========== KNN CLASSIFICATION ==========")

X_train = train[features]
y_train = train["label"]

X_valid = valid[features]
y_valid = valid["label"]

# Imputation and scaling are placed inside the Pipeline.
# Therefore, their parameters are learned from the training data only.
candidate_k_values = [
    k for k in KNN_CANDIDATES if k <= len(train)
]

if not candidate_k_values:
    raise ValueError(
        "The training set is too small for the chosen KNN candidate values."
    )

best_k = None
best_validation_macro_f1 = -1.0
knn_validation_results = []

for k in candidate_k_values:
    knn_model = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            (
                "knn",
                KNeighborsClassifier(
                    n_neighbors=k,
                    weights="distance",
                ),
            ),
        ]
    )

    knn_model.fit(X_train, y_train)
    valid_predictions = knn_model.predict(X_valid)

    validation_macro_f1 = f1_score(
        y_valid,
        valid_predictions,
        average="macro",
        zero_division=0,
    )

    knn_validation_results.append(
        {
            "k": k,
            "validation_macro_f1": validation_macro_f1,
        }
    )

    print(
        f"k = {k:2d} | "
        f"Validation macro-F1 = {validation_macro_f1:.4f}"
    )

    if validation_macro_f1 > best_validation_macro_f1:
        best_validation_macro_f1 = validation_macro_f1
        best_k = k

print("\nSelected KNN value:")
print("Best k:", best_k)
print("Best validation macro-F1:", round(best_validation_macro_f1, 4))

# Plot validation macro-F1 against k.
knn_results_df = pd.DataFrame(knn_validation_results)

plt.figure(figsize=(7, 4))
plt.plot(
    knn_results_df["k"],
    knn_results_df["validation_macro_f1"],
    marker="o",
)
plt.title("KNN Model Selection")
plt.xlabel("Number of neighbours (k)")
plt.ylabel("Validation macro-F1")
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()

# Refit the selected model using Training + Validation data.
# The official Testing partition remains untouched until final evaluation.
development_data = pd.concat([train, valid], axis=0)

final_knn_model = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        (
            "knn",
            KNeighborsClassifier(
                n_neighbors=best_k,
                weights="distance",
            ),
        ),
    ]
)

final_knn_model.fit(
    development_data[features],
    development_data["label"],
)

# Final evaluation on the official Testing partition.
X_test = test[features]
y_test = test["label"]

test_predictions = final_knn_model.predict(X_test)

test_accuracy = accuracy_score(y_test, test_predictions)
test_macro_f1 = f1_score(
    y_test,
    test_predictions,
    average="macro",
    zero_division=0,
)

print("\n========== FINAL KNN TEST RESULTS ==========")
print("Test accuracy:", round(test_accuracy, 4))
print("Test macro-F1:", round(test_macro_f1, 4))

print("\nClassification report:")
print(
    classification_report(
        y_test,
        test_predictions,
        zero_division=0,
    )
)

# Confusion matrix: rows are actual classes; columns are predicted classes.
labels_for_matrix = sorted(
    set(y_test.astype(str)) | set(pd.Series(test_predictions).astype(str))
)

fig, ax = plt.subplots(figsize=(12, 10))

ConfusionMatrixDisplay.from_predictions(
    y_test,
    test_predictions,
    labels=labels_for_matrix,
    display_labels=labels_for_matrix,
    xticks_rotation=90,
    ax=ax,
    colorbar=False,
)

plt.title("Gravity Spy KNN Classifier: Test Confusion Matrix")
plt.tight_layout()
plt.show()

# Save the predictions so that individual errors can be inspected.
prediction_output = pd.DataFrame(
    {
        "gravityspy_id": (
            test["gravityspy_id"].values
            if "gravityspy_id" in test.columns
            else test.index.values
        ),
        "actual_label": y_test.values,
        "predicted_label": test_predictions,
    }
)

prediction_output.to_csv("knn_test_predictions.csv", index=False)
print("\nSaved KNN test predictions to: knn_test_predictions.csv")

# ------------------------------------------------------------
# 5. K-MEANS: UNSUPERVISED CLUSTERING
# ------------------------------------------------------------

print("\n========== K-MEANS CLUSTERING ==========")

# K-means does not use glitch labels when forming clusters.
# We fit the imputer and scaler using the Training partition only.
kmeans_preprocessor = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ]
)

X_train_scaled = kmeans_preprocessor.fit_transform(train[features])

maximum_clusters = min(
    KMEANS_MAX_CLUSTERS,
    len(train) - 1,
)

candidate_cluster_counts = range(
    KMEANS_MIN_CLUSTERS,
    maximum_clusters + 1,
)

if len(candidate_cluster_counts) == 0:
    raise ValueError(
        "There are too few training observations to perform K-means."
    )

best_kmeans_model = None
best_number_of_clusters = None
best_silhouette = -1.0
kmeans_results = []

# The silhouette score compares within-cluster closeness with
# separation from the nearest alternative cluster.
for number_of_clusters in candidate_cluster_counts:
    kmeans_model = KMeans(
        n_clusters=number_of_clusters,
        random_state=RANDOM_STATE,
        n_init=10,
    )

    cluster_assignments = kmeans_model.fit_predict(X_train_scaled)

    # Silhouette requires at least two non-empty clusters and fewer
    # clusters than observations.
    number_of_distinct_clusters = len(np.unique(cluster_assignments))

    if number_of_distinct_clusters < 2:
        continue

    score = silhouette_score(
        X_train_scaled,
        cluster_assignments,
        sample_size=min(3000, len(train)),
        random_state=RANDOM_STATE,
    )

    kmeans_results.append(
        {
            "number_of_clusters": number_of_clusters,
            "silhouette_score": score,
        }
    )

    print(
        f"Clusters = {number_of_clusters:2d} | "
        f"Silhouette score = {score:.4f}"
    )

    if score > best_silhouette:
        best_silhouette = score
        best_number_of_clusters = number_of_clusters
        best_kmeans_model = kmeans_model

if best_kmeans_model is None:
    raise RuntimeError(
        "K-means did not produce a valid clustering. "
        "Try checking the feature data."
    )

print("\nSelected K-means model:")
print("Number of clusters:", best_number_of_clusters)
print("Training silhouette score:", round(best_silhouette, 4))

# Plot silhouette score against the tested number of clusters.
kmeans_results_df = pd.DataFrame(kmeans_results)

plt.figure(figsize=(7, 4))
plt.plot(
    kmeans_results_df["number_of_clusters"],
    kmeans_results_df["silhouette_score"],
    marker="o",
)
plt.title("K-means Model Selection")
plt.xlabel("Number of clusters")
plt.ylabel("Silhouette score")
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()

# Examine how the discovered clusters relate to the known labels.
# Labels are used only for interpretation here, not to fit K-means.
train_cluster_assignments = best_kmeans_model.labels_

cluster_label_table = pd.crosstab(
    train["label"],
    pd.Series(
        train_cluster_assignments,
        index=train.index,
        name="K-means cluster",
    ),
)

print("\nKnown glitch labels distributed across K-means clusters:")
print(cluster_label_table)

# Save the cluster assignment for each training observation.
cluster_output = pd.DataFrame(
    {
        "gravityspy_id": (
            train["gravityspy_id"].values
            if "gravityspy_id" in train.columns
            else train.index.values
        ),
        "known_glitch_label_for_interpretation": train["label"].values,
        "kmeans_cluster": train_cluster_assignments,
    }
)

cluster_output.to_csv("kmeans_training_clusters.csv", index=False)
print("\nSaved K-means assignments to: kmeans_training_clusters.csv")

# Optional 2-D visualisation using PCA.
# PCA is used only to display the high-dimensional feature vectors
# in two dimensions; K-means itself was fitted in the full feature space.
if X_train_scaled.shape[1] >= 2:
    pca = PCA(n_components=2, random_state=RANDOM_STATE)
    X_train_2d = pca.fit_transform(X_train_scaled)

    plt.figure(figsize=(8, 6))
    scatter = plt.scatter(
        X_train_2d[:, 0],
        X_train_2d[:, 1],
        c=train_cluster_assignments,
        cmap="tab10",
        s=18,
        alpha=0.7,
    )

    plt.title("K-means Clusters Visualised with PCA")
    plt.xlabel("Principal component 1")
    plt.ylabel("Principal component 2")
    plt.legend(
        *scatter.legend_elements(),
        title="Cluster",
        bbox_to_anchor=(1.02, 1),
        loc="upper left",
    )
    plt.tight_layout()
    plt.show()

# ------------------------------------------------------------
# 6. FINAL INTERPRETATION
# ------------------------------------------------------------

print("\n========== PROJECT INTERPRETATION ==========")
print(
    "KNN: supervised model that predicts a known glitch category "
    "from numerical metadata features."
)
print(
    "K-means: unsupervised model that groups similar feature vectors "
    "without using their glitch labels."
)
print(
    "Neither model, in this project, independently determines whether "
    "an unknown detector event is a genuine astrophysical gravitational wave."
)
print(
    "The broader gravitational-wave search requires additional "
    "astrophysical signal analysis and detector/data-quality checks."
)
'''

from pathlib import Path
import py_compile

path = Path("/content/gravity_spy_unified_knn_kmeans.py")

path.parent.mkdir(parents=True, exist_ok=True)

path.write_text(script, encoding="utf-8")

py_compile.compile(str(path), doraise=True)

print("File created and syntax-checked successfully:", path)




 Then run,



from google.colab import files

uploaded = files.upload()


Then upload the python file from the repository and run,



%run /content/gravity_spy_unified_knn_kmeans.py
