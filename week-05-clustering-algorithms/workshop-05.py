import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.cluster import hierarchy
from sklearn.cluster import KMeans
from sklearn.datasets import load_iris
from sklearn.metrics import silhouette_score


# ==========================================
# TASK 2: Design the Dendrogram for ML Clustering
# ==========================================


def plot_dendrogram_trio(points_array, labels, title_prefix):
    methods = ["single", "complete", "average"]
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    for ax, method in zip(axes, methods):
        linkage_matrix = hierarchy.linkage(points_array, method=method)
        hierarchy.dendrogram(linkage_matrix, labels=labels, ax=ax, leaf_rotation=45)
        ax.set_title(f"{title_prefix}\nLinkage: {method.capitalize()}")
        ax.set_xlabel("Data Points")
        ax.set_ylabel("Euclidean Distance")

    plt.tight_layout()
    plt.show()


def run_task_2():
    # Base Task 2 & Task 2a: 3 points with Single, Complete, and Average linkage
    print("--- Task 2 & 2a: Dendrograms for 3 Data Points (Single, Complete, Average) ---")
    x_small = np.array([[1, 2], [2, 3], [4, 2]])
    labels_small = ["P1", "P2", "P3"]
    plot_dendrogram_trio(x_small, labels_small, "Task 2a (3 Points)")

    # Task 2b: 10 specified points with Single, Complete, and Average linkage
    print("--- Task 2b: Dendrograms for 10 Data Points (Single, Complete, Average) ---")
    x_ten = np.array(
        [
            [1.0, 2.0],
            [2.0, 3.0],
            [4.0, 2.0],
            [1.5, 1.0],
            [3.5, 3.5],
            [5.0, 1.5],
            [2.2, 2.8],
            [0.8, 3.2],
            [4.8, 3.0],
            [3.0, 1.2],
        ]
    )
    labels_ten = [f"P{i}" for i in range(1, 11)]
    plot_dendrogram_trio(x_ten, labels_ten, "Task 2b (10 Points)")

    # Task 2c: 20 random data points with Single, Complete, and Average linkage
    print("--- Task 2c: Dendrograms for 20 Random Data Points (Single, Complete, Average) ---")
    np.random.seed(42)
    x_random = np.random.uniform(0, 10, size=(20, 2))
    labels_random = [f"P{i}" for i in range(1, 21)]
    plot_dendrogram_trio(x_random, labels_random, "Task 2c (20 Random Points)")


# ==========================================
# TASK 3: Implement K-means for Clustering Datasets (+ Exercises 1 & 2)
# ==========================================


def generate_patient_data(size, seed=42):
    np.random.seed(seed)
    ages = np.random.randint(20, 80, size=size)
    bmis = np.random.uniform(18, 35, size=size)
    return pd.DataFrame({"age": ages, "bmi": bmis})


def run_task_3():
    print("--- Task 3: K-Means Clustering on Patient Data (n=25, k=2) ---")
    patient_df = generate_patient_data(size=25, seed=42)
    data = patient_df[["age", "bmi"]]

    kmeans = KMeans(n_clusters=2, random_state=42, n_init=10)
    labels = kmeans.fit_predict(data)
    centroids = kmeans.cluster_centers_

    print(f"Inertia (WCSS): {kmeans.inertia_:.2f}")
    print(f"Silhouette Score: {silhouette_score(data, labels):.4f}")
    for idx, center in enumerate(centroids):
        print(f"  Cluster {idx} Centroid -> Age: {center[0]:.1f}, BMI: {center[1]:.2f}")

    plt.figure(figsize=(6, 4))
    plt.scatter(patient_df["age"], patient_df["bmi"], c=labels, cmap="viridis", s=60, edgecolor="black")
    plt.scatter(
        centroids[:, 0],
        centroids[:, 1],
        c="red",
        marker="X",
        s=180,
        label="Centroids",
    )
    plt.xlabel("Age")
    plt.ylabel("BMI")
    plt.title("Patient Clusters (Age vs BMI, n=25, k=2)")
    plt.legend()
    plt.tight_layout()
    plt.show()


def run_exercises_1_2():
    sizes = [25, 75, 125, 175]

    # --- Exercise 1 (Challenge): Different random sample sizes (25, 75, 125, 175) ---
    print("--- Exercise 1: Patient Datasets Across Sample Sizes (25, 75, 125, 175) ---")
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    datasets = {}

    for ax, size in zip(axes.flatten(), sizes):
        df = generate_patient_data(size=size, seed=42)
        datasets[size] = df
        data = df[["age", "bmi"]]

        kmeans = KMeans(n_clusters=2, random_state=42, n_init=10)
        labels = kmeans.fit_predict(data)
        centroids = kmeans.cluster_centers_

        ax.scatter(df["age"], df["bmi"], c=labels, cmap="viridis", alpha=0.8, edgecolor="black")
        ax.scatter(centroids[:, 0], centroids[:, 1], c="red", marker="X", s=140, label="Centroids")
        ax.set_title(f"Sample Size = {size} (k=2)")
        ax.set_xlabel("Age")
        ax.set_ylabel("BMI")
        ax.legend(loc="upper right")

    plt.suptitle("Exercise 1: K-Means (k=2) Across Different Dataset Sizes")
    plt.tight_layout()
    plt.show()

    # --- Exercise 2 (Challenge): Loop k from 2 to 6 for each sample size ---
    print("\n--- Exercise 2: Looping Clusters k=2..6 for Each Sample Size ---")
    print(f"{'Size':<6} | {'k':<4} | {'Inertia':<12} | {'Silhouette Score':<16}")
    print("-" * 46)

    for size in sizes:
        df = datasets[size]
        data = df[["age", "bmi"]]

        fig, axes = plt.subplots(1, 5, figsize=(18, 3.8))
        for ax, k in zip(axes, range(2, 7)):
            kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
            labels = kmeans.fit_predict(data)
            centroids = kmeans.cluster_centers_
            sil = silhouette_score(data, labels)

            print(f"{size:<6} | {k:<4} | {kmeans.inertia_:<12.2f} | {sil:<16.4f}")

            ax.scatter(df["age"], df["bmi"], c=labels, cmap="viridis", alpha=0.8, s=35)
            ax.scatter(centroids[:, 0], centroids[:, 1], c="red", marker="X", s=90)
            ax.set_title(f"k={k} (Sil: {sil:.2f})", fontsize=9)
            ax.set_xlabel("Age")
            if k == 2:
                ax.set_ylabel("BMI")

        plt.suptitle(f"Exercise 2: Patient Clustering (Sample Size = {size}, k = 2 to 6)")
        plt.tight_layout()
        plt.show()


# ==========================================
# TASK 4: Advanced K-means on Iris Dataset (Exercises 3 & 4)
# ==========================================


def run_task_4():
    iris = load_iris()
    iris_df = pd.DataFrame(iris.data, columns=iris.feature_names)
    X = iris_df[iris.feature_names]

    # --- Exercise 3 (Challenge): Apply K-Means (k=3) to the Iris dataset ---
    print("--- Exercise 3: K-Means Clustering on Iris Dataset (k=3) ---")
    kmeans_3 = KMeans(n_clusters=3, random_state=42, n_init=10)
    pred_labels = kmeans_3.fit_predict(X)
    centroids = kmeans_3.cluster_centers_

    print(f"Iris Shape: {X.shape}")
    print(f"Inertia (k=3): {kmeans_3.inertia_:.2f}")
    print(f"Silhouette Score (k=3): {silhouette_score(X, pred_labels):.4f}")

    # Compare predicted clusters vs actual species on Petal Length vs Petal Width (cols 2 & 3)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    ax1.scatter(X.iloc[:, 2], X.iloc[:, 3], c=pred_labels, cmap="viridis", s=55, edgecolor="black")
    ax1.scatter(
        centroids[:, 2],
        centroids[:, 3],
        c="red",
        marker="X",
        s=180,
        label="Centroids",
    )
    ax1.set_xlabel("Petal Length (cm)")
    ax1.set_ylabel("Petal Width (cm)")
    ax1.set_title("Exercise 3: K-Means Predicted Clusters (k=3)")
    ax1.legend()

    scatter2 = ax2.scatter(X.iloc[:, 2], X.iloc[:, 3], c=iris.target, cmap="viridis", s=55, edgecolor="black")
    ax2.set_xlabel("Petal Length (cm)")
    ax2.set_ylabel("Petal Width (cm)")
    ax2.set_title("Actual Iris Species (Ground Truth)")
    handles, _ = scatter2.legend_elements()
    ax2.legend(handles, list(iris.target_names), title="Species")

    plt.tight_layout()
    plt.show()

    # --- Exercise 4 (Challenge): Loop k from 2 to 7 on the Iris dataset ---
    print("\n--- Exercise 4: K-Means on Iris Dataset Across k = 2 to 7 ---")
    print(f"{'k':<4} | {'Inertia (WCSS)':<15} | {'Silhouette Score':<16}")
    print("-" * 42)

    k_values = list(range(2, 8))
    inertias = []
    silhouettes = []

    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    for ax, k in zip(axes.flatten(), k_values):
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = km.fit_predict(X)
        centers = km.cluster_centers_
        sil = silhouette_score(X, labels)

        inertias.append(km.inertia_)
        silhouettes.append(sil)
        print(f"{k:<4} | {km.inertia_:<15.2f} | {sil:<16.4f}")

        ax.scatter(X.iloc[:, 2], X.iloc[:, 3], c=labels, cmap="viridis", s=40, edgecolor="black")
        ax.scatter(centers[:, 2], centers[:, 3], c="red", marker="X", s=110)
        ax.set_title(f"k = {k} (Inertia: {km.inertia_:.1f}, Sil: {sil:.2f})", fontsize=10)
        ax.set_xlabel("Petal Length (cm)")
        ax.set_ylabel("Petal Width (cm)")

    plt.suptitle("Exercise 4: Iris Dataset K-Means Clustering (k = 2 to 7)")
    plt.tight_layout()
    plt.show()

    # Elbow Curve & Silhouette Score diagnostic plot for k = 2..7
    fig2, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))
    ax1.plot(k_values, inertias, marker="o", color="#1B4F72")
    ax1.set_title("Elbow Method (Inertia vs. k)")
    ax1.set_xlabel("Number of Clusters (k)")
    ax1.set_ylabel("Inertia (WCSS)")
    ax1.grid(True, linestyle=":", alpha=0.6)

    ax2.plot(k_values, silhouettes, marker="s", color="#117864")
    ax2.set_title("Silhouette Score vs. k")
    ax2.set_xlabel("Number of Clusters (k)")
    ax2.set_ylabel("Silhouette Score")
    ax2.grid(True, linestyle=":", alpha=0.6)

    plt.suptitle("Exercise 4: Optimal Cluster Evaluation on Iris (k = 2 to 7)")
    plt.tight_layout()
    plt.show()


# ==========================================
# MENU SYSTEM
# ==========================================


def main():
    tasks = {
        "2": ("Task 2 (2a-2c): Hierarchical Dendrograms (3, 10 & 20 Points)", run_task_2),
        "3": ("Task 3: Basic K-Means on Patient Age & BMI (n=25, k=2)", run_task_3),
        "3e": ("Exercises 1 & 2: Patient Sizes (25..175) & Loop k=2..6", run_exercises_1_2),
        "4": ("Task 4 (Exercises 3 & 4): K-Means on Iris Dataset (k=3 & k=2..7)", run_task_4),
    }

    while True:
        print("\n" + "=" * 62)
        print(" DTS301 Workshop 5: Clustering Algorithms Menu ")
        print("=" * 62)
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
