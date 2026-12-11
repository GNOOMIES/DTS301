import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.datasets import (
    fetch_california_housing,
    load_diabetes,
    load_iris,
    make_classification,
)
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    RocCurveDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    mean_squared_error,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore", category=ConvergenceWarning)


# ==========================================
# TASK 2: Simple NumPy ANN for XNOR Gate
# ==========================================


def sigmoid(x):
    return 1 / (1 + np.exp(-np.clip(x, -500, 500)))


def sigmoid_deriv(a):
    return a * (1 - a)


def relu(x):
    return np.maximum(0, x)


def relu_deriv(a):
    return (a > 0).astype(float)


def tanh(x):
    return np.tanh(x)


def tanh_deriv(a):
    return 1 - a**2


def train_xnor_ann(activation_name, epochs=5000, use_bias=True, learning_rate=0.1):
    X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=float)
    y = np.array([[1], [0], [0], [1]], dtype=float)

    activations = {
        "sigmoid": (sigmoid, sigmoid_deriv),
        "relu": (relu, relu_deriv),
        "tanh": (tanh, tanh_deriv),
    }
    act, act_deriv = activations[activation_name]

    np.random.seed(0)
    hidden_units = 3 if not use_bias else 6

    if activation_name == "relu":
        W1 = np.random.randn(2, hidden_units) * 0.5
        W2 = np.abs(np.random.randn(hidden_units, 1)) * 0.25
        b1 = np.full((1, hidden_units), 0.1)
        b2 = np.full((1, 1), 0.5)
    else:
        W1 = np.random.randn(2, hidden_units)
        W2 = np.random.randn(hidden_units, 1)
        b1 = np.zeros((1, hidden_units))
        b2 = np.zeros((1, 1))

    loss_history = []

    for _ in range(epochs):
        z1 = X @ W1 + (b1 if use_bias else 0)
        hidden = act(z1)
        z2 = hidden @ W2 + (b2 if use_bias else 0)
        output = act(z2)

        error = y - output
        loss = np.mean(error**2)
        loss_history.append(loss)

        output_grad = np.clip(error * act_deriv(output), -1.0, 1.0)
        hidden_grad = np.clip((output_grad @ W2.T) * act_deriv(hidden), -1.0, 1.0)

        W2 += (hidden.T @ output_grad) * learning_rate
        W1 += (X.T @ hidden_grad) * learning_rate
        if use_bias:
            b2 += np.sum(output_grad, axis=0, keepdims=True) * learning_rate
            b1 += np.sum(hidden_grad, axis=0, keepdims=True) * learning_rate

    return output, loss_history


def run_task_2():
    print("\n--- Task 2b: XNOR Gate with Sigmoid (Exact Worksheet Setup, No Bias, 5000 Epochs) ---")
    sig_no_bias_out, _ = train_xnor_ann("sigmoid", epochs=5000, use_bias=False, learning_rate=0.1)
    print("Expected XNOR output: [[1], [0], [0], [1]]")
    print("Actual output (rounded to 4 dp):\n", np.round(sig_no_bias_out, 4))

    print("\n--- Task 2c: XNOR Gate with Sigmoid, ReLU & Tanh (With Biases) ---")
    print("Note: Biases are added so input [0, 0] can output 1 when relu(0)=0 and tanh(0)=0.")

    configs = [
        ("sigmoid", 0.1),
        ("relu", 0.01),
        ("tanh", 0.05),
    ]

    histories = {}
    for act_name, lr in configs:
        for epochs in (5000, 10000):
            out, hist = train_xnor_ann(act_name, epochs=epochs, use_bias=True, learning_rate=lr)
            histories[(act_name, epochs)] = hist
            print(
                f"{act_name.upper():<7} | {epochs:>5} epochs | "
                f"Final MSE: {hist[-1]:.6f} | Preds: {np.round(out.flatten(), 3)}"
            )

    # Task 2d: 4 figures (ReLU & Tanh at 5,000 and 10,000 epochs)
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    plot_specs = [
        (axes[0, 0], "relu", 5000, "tab:orange"),
        (axes[0, 1], "relu", 10000, "tab:red"),
        (axes[1, 0], "tanh", 5000, "tab:blue"),
        (axes[1, 1], "tanh", 10000, "tab:green"),
    ]
    for ax, act_name, epochs, color in plot_specs:
        ax.plot(histories[(act_name, epochs)], color=color)
        ax.set_title(f"{act_name.upper()} Loss History ({epochs} Epochs)")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Mean Squared Error")
        ax.grid(True, linestyle=":", alpha=0.6)

    plt.suptitle("Task 2d: XNOR Loss History (ReLU & Tanh — 5000 vs 10000 Epochs)")
    plt.tight_layout()
    plt.show()

    # Additional comparison plot for Sigmoid (5,000 vs 10,000 epochs)
    fig2, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
    ax1.plot(histories[("sigmoid", 5000)], color="purple")
    ax1.set_title("SIGMOID Loss History (5000 Epochs)")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Mean Squared Error")
    ax1.grid(True, linestyle=":", alpha=0.6)

    ax2.plot(histories[("sigmoid", 10000)], color="indigo")
    ax2.set_title("SIGMOID Loss History (10000 Epochs)")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Mean Squared Error")
    ax2.grid(True, linestyle=":", alpha=0.6)

    plt.suptitle("Sigmoid Baseline Loss History Comparison")
    plt.tight_layout()
    plt.show()


# ==========================================
# TASK 3: Visualisation (California Housing & Iris)
# ==========================================


def get_california_df():
    housing = fetch_california_housing()
    return pd.DataFrame(
        data=np.c_[housing["data"], housing["target"]],
        columns=list(housing["feature_names"]) + ["target"],
    )


def run_task_3():
    data = get_california_df()

    print("\n--- California Housing: First 5 Rows ---")
    print(data.head())
    print("\n--- California Housing: Summary Statistics ---")
    print(data.describe())

    # 1. Correlation Heatmap
    plt.figure(figsize=(10, 8))
    sns.heatmap(data.corr(), annot=True, cmap="coolwarm", fmt=".2f")
    plt.title("California Housing — Correlation Heatmap")
    plt.tight_layout()
    plt.show()

    # 2. Target Histogram
    plt.figure(figsize=(8, 5))
    sns.histplot(data["target"], bins=30, kde=True, color="blue")
    plt.title("Distribution of Target Variable (Median House Value)")
    plt.xlabel("Target (Median House Value in $100,000s)")
    plt.tight_layout()
    plt.show()

    # 3. Standard Scatter Plots (Selected Features)
    selected_features = ["MedInc", "HouseAge", "AveRooms", "AveBedrms"]
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    for ax, feature in zip(axes.flatten(), selected_features):
        sns.scatterplot(x=data[feature], y=data["target"], color="green", alpha=0.4, ax=ax)
        ax.set_title(f"{feature} vs. Target (Scatter)")
        ax.set_xlabel(feature)
        ax.set_ylabel("Median House Value")
    plt.suptitle("California Housing — Scatter Plots Against Target")
    plt.tight_layout()
    plt.show()

    # 4. Task 3a: Different Plotting Types for Each Feature vs Target
    sample = data.sample(n=3000, random_state=42)
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))

    sns.regplot(
        x="MedInc",
        y="target",
        data=sample,
        scatter_kws={"alpha": 0.3, "color": "teal"},
        line_kws={"color": "red"},
        ax=axes[0, 0],
    )
    axes[0, 0].set_title("MedInc vs. Target (Regression Plot)")

    hb = axes[0, 1].hexbin(data["HouseAge"], data["target"], gridsize=25, cmap="YlGnBu")
    fig.colorbar(hb, ax=axes[0, 1], label="Count")
    axes[0, 1].set_title("HouseAge vs. Target (Hexbin Density Plot)")
    axes[0, 1].set_xlabel("HouseAge")
    axes[0, 1].set_ylabel("Target")

    rooms_clipped = data[data["AveRooms"] <= 10].copy()
    rooms_clipped["RoomBin"] = pd.cut(rooms_clipped["AveRooms"], bins=5)
    sns.boxplot(x="RoomBin", y="target", data=rooms_clipped, ax=axes[1, 0], color="skyblue")
    axes[1, 0].set_title("AveRooms (Binned <=10) vs. Target (Box Plot)")
    axes[1, 0].tick_params(axis="x", rotation=25)

    bedrms_clipped = data[data["AveBedrms"] <= 3].copy()
    bedrms_clipped["BedrmBin"] = pd.cut(bedrms_clipped["AveBedrms"], bins=4)
    sns.violinplot(x="BedrmBin", y="target", data=bedrms_clipped, ax=axes[1, 1], color="plum")
    axes[1, 1].set_title("AveBedrms (Binned <=3) vs. Target (Violin Plot)")
    axes[1, 1].tick_params(axis="x", rotation=25)

    plt.suptitle("Task 3a: Feature vs. Target Using Different Plot Types")
    plt.tight_layout()
    plt.show()

    # 5. Task 3b: Repeat Visualisation on Iris Dataset
    print("\n--- Task 3b: Repeating Steps on the Iris Dataset ---")
    iris = load_iris()
    iris_df = pd.DataFrame(
        data=np.c_[iris["data"], iris["target"]],
        columns=list(iris["feature_names"]) + ["target"],
    )
    iris_df["species"] = iris_df["target"].map(dict(enumerate(iris["target_names"])))

    print(iris_df.head())
    print(iris_df.describe())

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
    sns.heatmap(iris_df.drop(columns=["species"]).corr(), annot=True, cmap="coolwarm", fmt=".2f", ax=ax1)
    ax1.set_title("Iris — Correlation Heatmap")

    sns.histplot(iris_df["target"], bins=3, discrete=True, color="steelblue", ax=ax2)
    ax2.set_xticks([0, 1, 2])
    ax2.set_xticklabels(iris["target_names"])
    ax2.set_title("Iris — Target Class Distribution")
    plt.tight_layout()
    plt.show()

    iris_features = list(iris["feature_names"])
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    sns.stripplot(x="species", y=iris_features[0], data=iris_df, ax=axes[0, 0], jitter=True)
    axes[0, 0].set_title(f"{iris_features[0]} vs. Species (Strip Plot)")

    sns.boxplot(x="species", y=iris_features[1], data=iris_df, ax=axes[0, 1])
    axes[0, 1].set_title(f"{iris_features[1]} vs. Species (Box Plot)")

    sns.violinplot(x="species", y=iris_features[2], data=iris_df, ax=axes[1, 0])
    axes[1, 0].set_title(f"{iris_features[2]} vs. Species (Violin Plot)")

    sns.swarmplot(x="species", y=iris_features[3], data=iris_df, ax=axes[1, 1], size=4)
    axes[1, 1].set_title(f"{iris_features[3]} vs. Species (Swarm Plot)")

    plt.suptitle("Task 3b: Iris Features vs. Target (Different Plot Types)")
    plt.tight_layout()
    plt.show()


# ==========================================
# TASK 4: MLP & ANN for Regression (+ Exercises 1 & 2)
# ==========================================


def run_regression_pair(X, y, dataset_label="California Housing", plot_challenge_1=False):
    # --- Part A: 3-Layer MLP Pipeline (Train / Validation / Test split) ---
    X_train_full, X_test_mlp, y_train_full, y_test_mlp = train_test_split(
        X, y, random_state=42
    )
    X_train_mlp, X_valid_mlp, y_train_mlp, y_valid_mlp = train_test_split(
        X_train_full, y_train_full, random_state=42
    )

    mlp_reg = MLPRegressor(hidden_layer_sizes=[25, 25, 25], random_state=42)
    pipeline = make_pipeline(StandardScaler(), mlp_reg)
    pipeline.fit(X_train_mlp, y_train_mlp)
    y_pred_mlp = pipeline.predict(X_valid_mlp)

    mlp_mse = mean_squared_error(y_valid_mlp, y_pred_mlp)
    mlp_rmse = np.sqrt(mlp_mse)

    # --- Part B: Single Wide-Layer ANN (512 units, 80/20 split) ---
    X_train_ann, X_test_ann, y_train_ann, y_test_ann = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_ann)
    X_test_scaled = scaler.transform(X_test_ann)

    ann_model = MLPRegressor(
        hidden_layer_sizes=(512,),
        activation="relu",
        solver="adam",
        max_iter=100,
        batch_size=128,
        random_state=42,
        verbose=False,
    )
    ann_model.fit(X_train_scaled, y_train_ann)
    y_pred_ann = ann_model.predict(X_test_scaled)

    ann_mse = mean_squared_error(y_test_ann, y_pred_ann)
    ann_rmse = np.sqrt(ann_mse)

    print(f"\n=== Regression Results on {dataset_label} ===")
    print(f"MLP [25, 25, 25] (Validation) -> MSE: {mlp_mse:.4f} | RMSE: {mlp_rmse:.4f}")
    print(f"ANN (512,)       (Test 20%)   -> MSE: {ann_mse:.4f} | RMSE: {ann_rmse:.4f}")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))

    ax1.plot(
        [min(y_valid_mlp), max(y_valid_mlp)],
        [min(y_valid_mlp), max(y_valid_mlp)],
        linestyle="--",
        color="red",
    )
    ax1.scatter(y_valid_mlp, y_pred_mlp, alpha=0.4)
    ax1.set_xlabel("Actual Values")
    ax1.set_ylabel("Predicted Values")
    ax1.set_title(f"{dataset_label} — MLP [25,25,25]\nRMSE: {mlp_rmse:.4f}")

    ax2.plot(
        [min(y_test_ann), max(y_test_ann)],
        [min(y_test_ann), max(y_test_ann)],
        linestyle="--",
        color="red",
    )
    ax2.scatter(y_test_ann, y_pred_ann, alpha=0.4, color="darkorange")
    ax2.set_xlabel("Actual Values")
    ax2.set_ylabel("Predicted Values")
    ax2.set_title(f"{dataset_label} — ANN (512,)\nRMSE: {ann_rmse:.4f}")

    plt.tight_layout()
    plt.show()

    # Exercise 1 (Challenge): Correlation heatmap & histogram for the results
    if plot_challenge_1:
        results_df = pd.DataFrame(
            {
                "Actual": np.asarray(y_test_ann),
                "Predicted": y_pred_ann,
                "Residual": np.asarray(y_test_ann) - y_pred_ann,
                "Abs_Error": np.abs(np.asarray(y_test_ann) - y_pred_ann),
            }
        )

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
        sns.heatmap(results_df.corr(), annot=True, cmap="coolwarm", fmt=".2f", ax=ax1)
        ax1.set_title("Exercise 1: Results Correlation Heatmap (ANN)")

        sns.histplot(results_df["Actual"], bins=30, color="steelblue", alpha=0.5, label="Actual", kde=True, ax=ax2)
        sns.histplot(results_df["Predicted"], bins=30, color="darkorange", alpha=0.5, label="Predicted", kde=True, ax=ax2)
        ax2.set_title("Exercise 1: Actual vs. Predicted Value Distribution")
        ax2.set_xlabel("House Value")
        ax2.legend()
        plt.tight_layout()
        plt.show()


def run_task_4():
    housing = fetch_california_housing()
    run_regression_pair(
        housing.data,
        housing.target,
        dataset_label="California Housing",
        plot_challenge_1=True,
    )


def run_exercise_2():
    print("\n--- Exercise 2 (Challenge): External/Alternative Regression Dataset (UCI Diabetes) ---")
    diabetes = load_diabetes()
    run_regression_pair(
        diabetes.data,
        diabetes.target,
        dataset_label="Diabetes Regression Dataset",
        plot_challenge_1=True,
    )


# ==========================================
# TASK 5: MLP & ANN for Classification (+ Exercises 3, 4 & 5)
# ==========================================


def run_task_5():
    X, y = make_classification(n_samples=1000, n_features=20, n_classes=2, random_state=42)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    # MLP Classifier
    mlp_classifier = MLPClassifier(hidden_layer_sizes=(5,), max_iter=1000, random_state=42)
    mlp_classifier.fit(X_train, y_train)
    mlp_predictions = mlp_classifier.predict(X_test)
    mlp_accuracy = accuracy_score(y_test, mlp_predictions)
    print(f"MLP Accuracy (hidden=(5,), max_iter=1000): {mlp_accuracy:.4f}")

    # ANN Classifier
    ann_model = MLPClassifier(
        hidden_layer_sizes=(100,),
        activation="relu",
        solver="adam",
        max_iter=10,
        batch_size=32,
        random_state=42,
        verbose=False,
    )
    ann_model.fit(X_train, y_train)
    y_pred = ann_model.predict(X_test)
    ann_accuracy = accuracy_score(y_test, y_pred)
    print(f"ANN Accuracy (hidden=(100,), max_iter=10): {ann_accuracy:.4f}")

    cm = confusion_matrix(y_test, y_pred)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm)
    disp.plot(cmap=plt.cm.Blues)
    plt.title("Task 5: ANN Confusion Matrix")
    plt.tight_layout()
    plt.show()


def run_exercises_3_4_5():
    X, y = make_classification(n_samples=1000, n_features=20, n_classes=2, random_state=42)

    # --- Exercise 3: Hidden Layer Sizes (256, 512, 1024) & Train/Test Split Ratios ---
    print("\n=== Exercise 3a: Comparing Hidden Layer Sizes (80/20 Split) ===")
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    layer_configs = [(256,), (512,), (1024,), (256, 512, 1024)]
    print(f"{'Hidden Layers':<20} | {'Accuracy':<10}")
    print("-" * 34)
    for layers in layer_configs:
        clf = MLPClassifier(
            hidden_layer_sizes=layers,
            activation="relu",
            solver="adam",
            max_iter=100,
            batch_size=32,
            random_state=42,
        )
        clf.fit(X_train_s, y_train)
        acc = accuracy_score(y_test, clf.predict(X_test_s))
        print(f"{str(layers):<20} | {acc:<10.4f}")

    print("\n=== Exercise 3b: Comparing Train/Test Split Ratios (Hidden=(100,)) ===")
    print(f"{'Train/Test Split':<20} | {'Accuracy':<10}")
    print("-" * 34)
    for label, test_ratio in [("80% / 20% (Baseline)", 0.2), ("70% / 30%", 0.3), ("30% / 70%", 0.7)]:
        X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=test_ratio, random_state=42)
        sc = StandardScaler()
        X_tr_s = sc.fit_transform(X_tr)
        X_te_s = sc.transform(X_te)
        clf = MLPClassifier(hidden_layer_sizes=(100,), max_iter=100, batch_size=32, random_state=42)
        clf.fit(X_tr_s, y_tr)
        acc = accuracy_score(y_te, clf.predict(X_te_s))
        print(f"{label:<20} | {acc:<10.4f}")

    # --- Exercise 4: Iterations, Batch Sizes & Activation Functions ---
    print("\n=== Exercise 4: Hyperparameter Comparison (80/20 Split) ===")
    experiments = [
        (10, 32, "relu"),
        (50, 32, "relu"),
        (200, 32, "relu"),
        (100, 16, "relu"),
        (100, 64, "relu"),
        (100, 128, "relu"),
        (100, 32, "tanh"),
        (100, 32, "logistic"),
    ]
    print(f"{'max_iter':<10} | {'batch_size':<10} | {'activation':<10} | {'Accuracy':<10}")
    print("-" * 48)
    best_acc = -1.0
    best_model = None
    best_cfg = None

    for max_iter, batch_size, activation in experiments:
        clf = MLPClassifier(
            hidden_layer_sizes=(100,),
            activation=activation,
            solver="adam",
            max_iter=max_iter,
            batch_size=batch_size,
            random_state=42,
        )
        clf.fit(X_train_s, y_train)
        acc = accuracy_score(y_test, clf.predict(X_test_s))
        print(f"{max_iter:<10} | {batch_size:<10} | {activation:<10} | {acc:<10.4f}")
        if acc > best_acc:
            best_acc = acc
            best_model = clf
            best_cfg = (max_iter, batch_size, activation)

    # --- Exercise 5: Accuracy, Precision, Recall, F1-Score & ROC Curve ---
    print(
        f"\n=== Exercise 5: Full Evaluation on Best Model "
        f"(iter={best_cfg[0]}, batch={best_cfg[1]}, act='{best_cfg[2]}') ==="
    )
    y_pred = best_model.predict(X_test_s)
    y_prob = best_model.predict_proba(X_test_s)[:, 1]

    print(f"Accuracy:  {accuracy_score(y_test, y_pred):.4f}")
    print(f"Precision: {precision_score(y_test, y_pred):.4f}")
    print(f"Recall:    {recall_score(y_test, y_pred):.4f}")
    print(f"F1-Score:  {f1_score(y_test, y_pred):.4f}")
    print(f"ROC AUC:   {roc_auc_score(y_test, y_prob):.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    ConfusionMatrixDisplay.from_estimator(best_model, X_test_s, y_test, cmap=plt.cm.Blues, ax=ax1)
    ax1.set_title("Exercise 5: Confusion Matrix")

    RocCurveDisplay.from_estimator(best_model, X_test_s, y_test, ax=ax2)
    ax2.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Random Classifier")
    ax2.set_title("Exercise 5: ROC Curve")
    ax2.legend()

    plt.tight_layout()
    plt.show()


# ==========================================
# MENU SYSTEM
# ==========================================


def main():
    tasks = {
        "2": ("Task 2: Simple NumPy ANN for XNOR Gate (Sigmoid, ReLU, Tanh + Loss Plots)", run_task_2),
        "3": ("Task 3: Visualisation of California Housing & Iris Datasets", run_task_3),
        "4": ("Task 4 + Ex 1: MLP & ANN Regression (California Housing + Results Heatmap/Hist)", run_task_4),
        "4e": ("Exercise 2: MLP & ANN Regression on Alternative Dataset (Diabetes)", run_exercise_2),
        "5": ("Task 5: MLP & ANN Classification + Confusion Matrix", run_task_5),
        "5e": ("Exercises 3, 4 & 5: Layer Sizes, Splits, Hyperparameters & ROC Curve", run_exercises_3_4_5),
    }

    while True:
        print("\n" + "=" * 65)
        print(" DTS301 Workshop 6: Artificial Neural Networks Menu ")
        print("=" * 65)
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
