# Week 06: Artificial Neural Networks - Coursework README

## 1. High-Level Overview

Welcome to the **week-06-neural-networks** university coursework folder. This workshop bridges neural network theory and practice—starting with a from-scratch feedforward network in `NumPy` and advancing to Multi-Layer Perceptron regression and classification models in `scikit-learn`.

The primary script, `workshop-06.py`, acts as an interactive command-line application containing all workshop tasks and challenge exercises. It covers:
- Forward propagation, Mean Squared Error (MSE) loss, and backpropagation implemented from scratch in `NumPy` for the non-linear **XNOR** logic gate across **Sigmoid**, **ReLU**, and **Tanh** activations
- Exploratory data analysis and diverse statistical visualisations (`heatmap`, `histplot`, `scatterplot`, `regplot`, `hexbin`, `boxplot`, `violinplot`, `stripplot`, `swarmplot`) on the **California Housing** and **Iris** datasets
- Neural network regression (`MLPRegressor`) comparing multi-layer pipelines (`[25, 25, 25]`) against single wide-layer architectures (`(512,)`) on **California Housing** and **UCI Diabetes**
- Neural network classification (`MLPClassifier`) with systematic hyperparameter tuning across hidden-layer sizes, train/test split ratios, iteration caps, batch sizes, and activation functions, evaluated with Precision, Recall, F1-Score, Confusion Matrices, and ROC Curves

---

## 2. Detailed Breakdown of `workshop-06.py`

The script suppresses `ConvergenceWarning` globally for clean experiment tables and organizes Tasks 2–5 (plus Challenge Exercises 1–5) into modular functions dispatched by `main()`.

### Task 2: Simple NumPy ANN for the XNOR Gate

#### `sigmoid(x)`, `relu(x)`, `tanh(x)` & Derivatives (`sigmoid_deriv`, `relu_deriv`, `tanh_deriv`)
- **Purpose:** Implements core non-linear activation functions and their analytical derivatives for gradient descent.
- **Logic & Concepts:** Clips inputs to `[-500, 500]` in `sigmoid` to prevent exponential overflow, computes `(a > 0).astype(float)` for `relu_deriv`, and `1 - a**2` for `tanh_deriv`.
- **Inputs/Outputs:** Accepts NumPy arrays; returns activated outputs or gradient arrays of matching shape.

#### `train_xnor_ann(activation_name, epochs=5000, use_bias=True, learning_rate=0.1)`
- **Purpose:** Trains a 2-layer feedforward neural network from scratch to learn the 4-row XNOR truth table (`[0,0]->1`, `[0,1]->0`, `[1,0]->0`, `[1,1]->1`).
- **Logic & Concepts:**
  - Uses `3` hidden units when `use_bias=False` (matching the base worksheet setup) and `6` hidden units with bias vectors (`b1`, `b2`) when `use_bias=True` (using positive initial biases for ReLU to avoid dead neurons and allow `[0, 0] -> 1`).
  - Runs matrix-multiplied forward passes (`X @ W1 + b1`), calculates MSE per epoch, clips backpropagated gradients to `[-1.0, 1.0]` for numerical stability, and updates weights/biases by `learning_rate`.
- **Inputs/Outputs:** Accepts activation name (`"sigmoid"`, `"relu"`, or `"tanh"`), epoch count, bias flag, and learning rate; returns `(output, loss_history)`.

#### `run_task_2()`
- **Purpose:** Executes Tasks 2b, 2c, and 2d to compare activation functions and training durations on XNOR.
- **Logic & Concepts:** Evaluates the no-bias Sigmoid baseline (`5,000` epochs), trains biased Sigmoid (`lr=0.1`), ReLU (`lr=0.01`), and Tanh (`lr=0.05`) networks at both `5,000` and `10,000` epochs, prints final MSE and rounded predictions, and plots a 2×2 loss-history grid for ReLU/Tanh plus a 1×2 Sigmoid comparison figure.
- **Inputs/Outputs:** Takes no arguments; prints predictions/MSE metrics and displays loss convergence charts.

---

### Task 3: Exploratory Data Visualisation (California Housing & Iris)

#### `get_california_df()`
- **Purpose:** Fetches `sklearn.datasets.fetch_california_housing()` and combines feature columns with the `"target"` column (median house value).
- **Inputs/Outputs:** Takes no arguments; returns a `pandas.DataFrame`.

#### `run_task_3()`
- **Purpose:** Performs exploratory analysis and multi-style visualisations across two benchmark datasets.
- **Logic & Concepts:**
  - **California Housing (Base & Task 3a):** Prints `.head()` and `.describe()`, renders a correlation heatmap (`sns.heatmap`), target histogram with KDE (`sns.histplot`), a 2×2 scatter grid (`MedInc`, `HouseAge`, `AveRooms`, `AveBedrms`), and a Task 3a 2×2 comparison using distinct plot types (`regplot`, `hexbin`, binned `boxplot`, and binned `violinplot`).
  - **Iris Dataset (Task 3b):** Repeats statistical inspection and plots a correlation heatmap, class distribution histogram, and a 2×2 species comparison grid using `stripplot`, `boxplot`, `violinplot`, and `swarmplot`.
- **Inputs/Outputs:** Takes no arguments; prints tables to the console and displays six Matplotlib/Seaborn figures.

---

### Task 4 (+ Exercises 1 & 2): MLP & ANN for Regression

#### `run_regression_pair(X, y, dataset_label="California Housing", plot_challenge_1=False)`
- **Purpose:** Benchmarks two neural network regression architectures on any continuous feature/target dataset and generates diagnostic plots.
- **Logic & Concepts:**
  - **Part A (3-Layer MLP Pipeline):** Performs a Train/Validation/Test split and fits `make_pipeline(StandardScaler(), MLPRegressor(hidden_layer_sizes=[25, 25, 25], random_state=42))`, reporting validation MSE and RMSE (`np.sqrt(mse)`).
  - **Part B (Single Wide-Layer ANN):** Applies `StandardScaler` to an `80/20` split and trains `MLPRegressor(hidden_layer_sizes=(512,), activation="relu", solver="adam", max_iter=100, batch_size=128)`, reporting test MSE and RMSE.
  - **Exercise 1 (`plot_challenge_1=True`):** Builds a results DataFrame (`Actual`, `Predicted`, `Residual`, `Abs_Error`) and plots a results correlation heatmap alongside overlapping actual-vs-predicted KDE histograms.
- **Inputs/Outputs:** Accepts feature array `X`, target `y`, display title, and challenge plot flag; prints MSE/RMSE metrics and plots actual-vs-predicted scatter comparisons and Exercise 1 diagnostics.

#### `run_task_4()` & `run_exercise_2()`
- **Purpose:** Calls `run_regression_pair(..., plot_challenge_1=True)` on **California Housing** (`fetch_california_housing`) for Task 4 / Exercise 1, and on the **UCI Diabetes** regression dataset (`load_diabetes`) for Exercise 2.
- **Inputs/Outputs:** Takes no arguments; delegates training and plotting to `run_regression_pair`.

---

### Task 5 (+ Exercises 3, 4 & 5): MLP & ANN for Classification & Tuning

#### `run_task_5()`
- **Purpose:** Builds baseline neural network classifiers on a synthetic 20-feature binary dataset (`make_classification(n_samples=1000, n_features=20, n_classes=2)`).
- **Logic & Concepts:** Standardises an `80/20` split with `StandardScaler`, compares a compact `MLPClassifier(hidden_layer_sizes=(5,), max_iter=1000)` against a wider 100-unit ANN (`max_iter=10`, `batch_size=32`, `solver="adam"`), prints both test accuracies, and plots the ANN confusion matrix (`ConfusionMatrixDisplay`).
- **Inputs/Outputs:** Takes no arguments; prints accuracy scores and displays a confusion matrix.

#### `run_exercises_3_4_5()`
- **Purpose:** Runs structured architecture, split-ratio, and hyperparameter experiments followed by full diagnostic evaluation of the winning classifier.
- **Logic & Concepts:**
  - **Exercise 3a & 3b:** Benchmarks hidden-layer configurations `(256,)`, `(512,)`, `(1024,)`, and `(256, 512, 1024)` on an `80/20` split, then compares `80/20`, `70/30`, and `30/70` train/test splits using `hidden_layer_sizes=(100,)`.
  - **Exercise 4:** Evaluates 8 combinations of `max_iter` (`10`, `50`, `100`, `200`), `batch_size` (`16`, `32`, `64`, `128`), and `activation` (`"relu"`, `"tanh"`, `"logistic"`), selecting the highest-accuracy model.
  - **Exercise 5:** Evaluates the winning model using `accuracy_score`, `precision_score`, `recall_score`, `f1_score`, `roc_auc_score`, `classification_report`, and side-by-side Confusion Matrix and ROC Curve (`RocCurveDisplay`) plots.
- **Inputs/Outputs:** Takes no arguments; prints formatted comparison tables and a full classification report, and displays the Exercise 5 diagnostic figure.

---

### Application Core

#### `main()`
- **Purpose:** Central interactive menu dispatcher for Workshop 6.
- **Logic & Concepts:** Maps keys (`"2"`, `"3"`, `"4"`, `"4e"`, `"5"`, `"5e"`) to task descriptions and functions inside a dictionary, looping until `"q"` is entered.
- **Inputs/Outputs:** Console task selection inputs and formatted neural network outputs/plots.

---

## 3. How to Run the Script

Ensure `numpy`, `pandas`, `seaborn`, `matplotlib`, and `scikit-learn` are installed (all are listed in the root `requirements.txt` and pre-installed in the university Anaconda environment).

1. Open a terminal in the root `DTS301` folder.
2. Execute the script:
   ```powershell
   # University Lab PC (Anaconda)
   & "C:\ProgramData\anaconda3\python.exe" .\week-06-neural-networks\workshop-06.py

   # Standard Python / Activated .venv
   python .\week-06-neural-networks\workshop-06.py
