import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer, load_iris, load_wine
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    RocCurveDisplay,
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier


def get_cancer_dataframe():
    data = load_breast_cancer()
    df = pd.DataFrame(data.data, columns=data.feature_names)
    df["target"] = data.target
    return df, data.feature_names, data.target_names


# ==========================================
# TASK 1: Load & Inspect Dataset
# ==========================================
def run_task_1(df):
    print("Dataset Shape (rows, columns):", df.shape)
    print("\nFirst 5 Rows:")
    print(df.head())
    print("\nMissing Values Total:", df.isnull().sum().sum())


# ==========================================
# TASK 2: Visualise Class Distribution
# ==========================================
def run_task_2(df, target_names):
    counts = df["target"].value_counts().sort_index()
    labels = [f"{target_names[0]} (0)", f"{target_names[1]} (1)"]

    print("Class Counts:")
    for label, count in zip(labels, counts):
        pct = (count / len(df)) * 100
        print(f"  {label}: {count} samples ({pct:.1f}%)")

    plt.figure(figsize=(6, 4))
    bars = plt.bar(
        labels, counts.values, color=["#C0392B", "#2E86C1"], edgecolor="black"
    )
    plt.title("Class Distribution - Breast Cancer Dataset")
    plt.xlabel("Diagnosis Class")
    plt.ylabel("Number of Samples")

    for bar in bars:
        height = bar.get_height()
        plt.text(
            bar.get_x() + bar.get_width() / 2, height + 5, f"{height}", ha="center"
        )

    plt.tight_layout()
    plt.show()


# ==========================================
# TASK 3: Logistic Regression, Scaling & Feature Importance
# ==========================================
def run_task_3(df, feature_names):
    X = df[feature_names]
    y = df["target"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # --- Part A: Unscaled Logistic Regression ---
    unscaled_model = LogisticRegression(max_iter=5000)
    unscaled_model.fit(X_train, y_train)
    y_pred_unscaled = unscaled_model.predict(X_test)

    print("--- Unscaled Logistic Regression ---")
    print(f"Accuracy:  {accuracy_score(y_test, y_pred_unscaled):.4f}")
    print(f"Precision: {precision_score(y_test, y_pred_unscaled):.4f}")
    print(f"Recall:    {recall_score(y_test, y_pred_unscaled):.4f}")
    print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred_unscaled))

    # --- Part B: Scaled Logistic Regression ---
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    scaled_model = LogisticRegression(max_iter=5000)
    scaled_model.fit(X_train_scaled, y_train)
    y_pred_scaled = scaled_model.predict(X_test_scaled)

    print("\n--- Scaled Logistic Regression (StandardScaler) ---")
    print(f"Accuracy:  {accuracy_score(y_test, y_pred_scaled):.4f}")
    print(f"Precision: {precision_score(y_test, y_pred_scaled):.4f}")
    print(f"Recall:    {recall_score(y_test, y_pred_scaled):.4f}")
    print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred_scaled))

    # Visualise Confusion Matrix and ROC Curve side-by-side
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    ConfusionMatrixDisplay.from_estimator(
        scaled_model,
        X_test_scaled,
        y_test,
        display_labels=["Malignant", "Benign"],
        ax=ax1,
        cmap="Blues",
    )
    ax1.set_title("Confusion Matrix (Scaled Logistic Regression)")

    RocCurveDisplay.from_estimator(scaled_model, X_test_scaled, y_test, ax=ax2)
    ax2.set_title("ROC Curve (Scaled Logistic Regression)")
    plt.tight_layout()
    plt.show()

    # --- Part C: Feature Importance Visualisation ---
    importances = np.abs(scaled_model.coef_[0])
    indices = np.argsort(importances)

    plt.figure(figsize=(10, 8))
    plt.barh(range(len(indices)), importances[indices], color="#1B4F72")
    plt.yticks(range(len(indices)), [feature_names[i] for i in indices])
    plt.xlabel("Absolute Coefficient Magnitude (Importance)")
    plt.title("Feature Importance - Scaled Logistic Regression")
    plt.tight_layout()
    plt.show()


# ==========================================
# EXERCISES 1, 2 & 3: Compare Multiple Classifiers
# ==========================================
def run_exercise_1_2_3(df, feature_names):
    X = df[feature_names]
    y = df["target"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    models = {
        "Logistic Regression": LogisticRegression(max_iter=5000),
        "Support Vector Machine (SVM)": SVC(kernel="rbf", random_state=42),
        "Decision Tree": DecisionTreeClassifier(random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
        "K-Nearest Neighbours (KNN)": KNeighborsClassifier(n_neighbors=5),
    }

    results = []
    fig, axes = plt.subplots(1, len(models), figsize=(18, 4))

    for ax, (name, clf) in zip(axes, models.items()):
        clf.fit(X_train_scaled, y_train)
        y_pred = clf.predict(X_test_scaled)

        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred)
        rec = recall_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        results.append((name, acc, prec, rec, f1))

        ConfusionMatrixDisplay.from_predictions(
            y_test,
            y_pred,
            display_labels=["Mal", "Ben"],
            ax=ax,
            colorbar=False,
            cmap="Blues",
        )
        ax.set_title(name, fontsize=9)

    print(
        f"{'Model':<30} | {'Accuracy':<8} | {'Precision':<9} | {'Recall':<8} | {'F1-Score':<8}"
    )
    print("-" * 75)
    for name, acc, prec, rec, f1 in results:
        print(f"{name:<30} | {acc:<8.4f} | {prec:<9.4f} | {rec:<8.4f} | {f1:<8.4f}")

    plt.suptitle("Confusion Matrices Across Classification Algorithms")
    plt.tight_layout()
    plt.show()


# ==========================================
# EXERCISE 4: Full Pipeline on Iris Dataset
# ==========================================
def run_exercise_4():
    iris = load_iris()
    X = pd.DataFrame(iris.data, columns=iris.feature_names)
    y = iris.target

    print("Iris Shape:", X.shape)
    print("Classes:", list(iris.target_names))
    print("Class Distribution:\n", pd.Series(y).value_counts().sort_index())

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000),
        "SVM": SVC(random_state=42),
        "Decision Tree": DecisionTreeClassifier(random_state=42),
        "Random Forest": RandomForestClassifier(random_state=42),
        "KNN": KNeighborsClassifier(n_neighbors=5),
    }

    print(f"\n{'Model':<22} | {'Accuracy':<8} | {'Macro F1':<8}")
    print("-" * 45)
    for name, clf in models.items():
        clf.fit(X_train_scaled, y_train)
        y_pred = clf.predict(X_test_scaled)
        acc = accuracy_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred, average="macro")
        print(f"{name:<22} | {acc:<8.4f} | {f1:<8.4f}")

    rf = models["Random Forest"]
    ConfusionMatrixDisplay.from_estimator(
        rf, X_test_scaled, y_test, display_labels=iris.target_names, cmap="Greens"
    )
    plt.title("Iris Dataset - Random Forest Confusion Matrix")
    plt.tight_layout()
    plt.show()


# ==========================================
# EXERCISE 5: Another UCI Classification Dataset (Wine)
# ==========================================
def run_exercise_5():
    wine = load_wine()
    X = pd.DataFrame(wine.data, columns=wine.feature_names)
    y = wine.target

    print("UCI Wine Dataset Shape:", X.shape)
    print("Classes:", list(wine.target_names))
    print("Class Distribution:\n", pd.Series(y).value_counts().sort_index())

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000),
        "SVM": SVC(random_state=42),
        "Decision Tree": DecisionTreeClassifier(random_state=42),
        "Random Forest": RandomForestClassifier(random_state=42),
        "KNN": KNeighborsClassifier(n_neighbors=5),
    }

    print(f"\n{'Model':<22} | {'Accuracy':<8} | {'Macro F1':<8}")
    print("-" * 45)
    for name, clf in models.items():
        clf.fit(X_train_scaled, y_train)
        y_pred = clf.predict(X_test_scaled)
        acc = accuracy_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred, average="macro")
        print(f"{name:<22} | {acc:<8.4f} | {f1:<8.4f}")

    svm_model = models["SVM"]
    ConfusionMatrixDisplay.from_estimator(
        svm_model,
        X_test_scaled,
        y_test,
        display_labels=wine.target_names,
        cmap="Purples",
    )
    plt.title("UCI Wine Dataset - SVM Confusion Matrix")
    plt.tight_layout()
    plt.show()


# ==========================================
# MENU SYSTEM
# ==========================================
def main():
    df, feature_names, target_names = get_cancer_dataframe()

    tasks = {
        "1": ("Task 1: Load & Inspect Breast Cancer Dataset", lambda: run_task_1(df)),
        "2": (
            "Task 2: Visualise Class Distribution",
            lambda: run_task_2(df, target_names),
        ),
        "3": (
            "Task 3: Logistic Regression (Unscaled vs Scaled & Feature Importance)",
            lambda: run_task_3(df, feature_names),
        ),
        "4": (
            "Exercises 1-3: Compare SVM, Decision Tree, Random Forest & KNN",
            lambda: run_exercise_1_2_3(df, feature_names),
        ),
        "5": ("Exercise 4: Full Pipeline on Iris Dataset", run_exercise_4),
        "6": ("Exercise 5: Full Pipeline on UCI Wine Dataset", run_exercise_5),
    }

    while True:
        print("\n" + "=" * 55)
        print(" DTS301 Workshop 4: Classification Algorithms Menu ")
        print("=" * 55)
        for key, (desc, _) in tasks.items():
            print(f"[{key}] {desc}")
        print("[q] Quit")

        choice = input("\nSelect a task to run: ").strip().lower()

        if choice == "q":
            break
        elif choice in tasks:
            print(f"\n=== Running {tasks[choice][0]} ===")
            tasks[choice][1]()
        else:
            print("Invalid selection. Try again.")


if __name__ == "__main__":
    main()
