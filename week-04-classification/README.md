
# Week 04: Machine Learning (Classification Algorithms) - Coursework README

## 1. High-Level Overview

Welcome to the **week-04-classification** university coursework folder. This module explores supervised machine learning classification algorithms, feature scaling, model evaluation metrics, and multi-class pipelines using built-in UCI datasets (`Breast Cancer Wisconsin` and `Iris`).

The primary script, `workshop-04.py`, acts as an interactive command-line application housing a centralized menu system. It covers essential classification concepts including:
- Loading structured datasets directly from `scikit-learn` (`load_breast_cancer`, `load_iris`)
- Analysing and visualising class balance vs. class imbalance
- Building, scaling, and evaluating binary classifiers (Logistic Regression, SVM, Decision Trees, Random Forest, and K-Nearest Neighbours)
- Interpreting confusion matrices, ROC curves, Precision, Recall, F1-Score, and feature importance

---

## 2. Detailed Breakdown of `workshop-04.py`

The script is modularly structured, separating individual workshop tasks and challenge exercises into distinct functions and providing a dispatch dictionary inside a `main()` runner loop. Below is a comprehensive breakdown of every function and task implemented in the file.

### Data Loading Helper

#### `get_cancer_dataframe()`
- **Purpose:** Loads the UCI Breast Cancer Wisconsin (Diagnostic) dataset and formats it into a `pandas` DataFrame.
- **Logic & Concepts:** Invokes `sklearn.datasets.load_breast_cancer()`, converts the 30 numeric cell-nucleus feature arrays into a DataFrame with named columns, and appends the binary `target` column (`0` = malignant, `1` = benign).
- **Inputs/Outputs:** Takes no inputs; returns a tuple `(df, feature_names, target_names)`.

---

### Task Group 1 & 2: Inspection and Class Distribution

#### `run_task_1(df)`
- **Purpose:** Inspects the dimensions, sample records, and completeness of the Breast Cancer dataset.
- **Logic & Concepts:** Prints `df.shape` (`569` rows, `31` columns), the first 5 rows via `df.head()`, and verifies there are zero missing values (`df.isnull().sum().sum()`).
- **Inputs/Outputs:** Accepts `df` (`pandas.DataFrame`); prints dataset metadata to standard output.

#### `run_task_2(df, target_names)`
- **Purpose:** Analyses and visualises the distribution of malignant vs. benign tumour samples.
- **Logic & Concepts:**
  - Counts class frequencies using `df["target"].value_counts().sort_index()` and computes class percentages (212 malignant / 37.3% vs. 357 benign / 62.7%).
  - Plots an annotated `matplotlib` bar chart highlighting the moderate class imbalance, demonstrating why metrics beyond raw accuracy (such as Recall and F1-Score) are essential.
- **Inputs/Outputs:** Accepts `df` and `target_names`; prints class counts/percentages and displays a bar chart.

---

### Task Group 3: Logistic Regression, Scaling & Feature Importance

#### `run_task_3(df, feature_names)`
- **Purpose:** Trains and compares unscaled vs. scaled Logistic Regression models, visualises diagnostic plots, and extracts feature importance.
- **Logic & Concepts:**
  - Splits features and labels into an 80/20 train/test split (`random_state=42`).
  - **Unscaled Model:** Fits `LogisticRegression(max_iter=5000)` on raw features and prints Accuracy, Precision, Recall, and the Confusion Matrix.
  - **Feature Scaling:** Applies `StandardScaler()` using `fit_transform(X_train)` and `transform(X_test)` (preventing data leakage from the test set) to standardize all features to mean $0$ and standard deviation $1$.
  - **Visual Evaluation:** Uses `ConfusionMatrixDisplay` and `RocCurveDisplay` to render the 2×2 confusion matrix and ROC curve side-by-side for the scaled model.
  - **Feature Importance:** Extracts `np.abs(scaled_model.coef_[0])`, sorts features by magnitude, and plots a horizontal bar chart showing which cell measurements most strongly influence the diagnosis.
- **Inputs/Outputs:** Accepts `df` and `feature_names`; prints unscaled vs. scaled metrics and displays two `matplotlib` figures (Confusion Matrix/ROC and Feature Importance).

---

### Challenge Exercises 1–5: Algorithm Benchmarking & Multi-Class Pipelines

#### `run_exercise_1_2_3(df, feature_names)`
- **Purpose:** Implements and benchmarks five classification algorithms on the scaled Breast Cancer dataset.
- **Logic & Concepts:**
  - Trains **Logistic Regression**, **Support Vector Machine** (`SVC(kernel="rbf")`), **Decision Tree** (`DecisionTreeClassifier`), **Random Forest** (`RandomForestClassifier(n_estimators=100)`), and **K-Nearest Neighbours** (`KNeighborsClassifier(n_neighbors=5)`) on the identical scaled 80/20 split.
  - Evaluates every classifier on Accuracy, Precision, Recall, and F1-Score, printing a formatted comparison table.
  - Renders all five confusion matrices side-by-side in a single figure for direct visual comparison of False Positives and False Negatives.
- **Inputs/Outputs:** Accepts `df` and `feature_names`; prints a benchmark table and displays a multi-panel confusion matrix figure.

#### `run_exercise_4()`
- **Purpose:** Tests the full classification and scaling pipeline on a multi-class dataset (the UCI Iris dataset).
- **Logic & Concepts:**
  - Loads `load_iris()` (150 samples, 4 sepal/petal features, 3 balanced classes: `setosa`, `versicolor`, `virginica`).
  - Applies `train_test_split` and `StandardScaler`, then evaluates all five classifiers using Accuracy and **Macro F1-Score** (`f1_score(..., average="macro")`) to account for 3-class evaluation.
  - Displays the 3×3 confusion matrix for the Random Forest classifier.
- **Inputs/Outputs:** Takes no inputs; prints Iris metadata, model comparison table, and displays a confusion matrix chart.

#### `run_exercise_5()`
- **Purpose:** Placeholder hook for applying the same preprocessing, scaling, and multi-model benchmarking pipeline to an additional UCI classification dataset (such as `load_wine()` or a downloaded UCI CSV).
- **Logic & Concepts:** Designed to reuse the `train_test_split` $\rightarrow$ `StandardScaler` $\rightarrow$ classifier evaluation workflow from Exercise 4.
- **Inputs/Outputs:** Configurable per chosen dataset.

---

### Application Core

#### `main()`
- **Purpose:** Central control hub and menu dispatcher for the Week 4 workshop script.
- **Logic & Concepts:**
  - Loads the Breast Cancer dataset once via `get_cancer_dataframe()`.
  - Stores task mappings inside a dictionary using `lambda` wrappers where dataset arguments are required.
  - Runs an infinite `while` loop that displays the menu, captures user input via `.strip().lower()`, executes the chosen task, or exits when `"q"` is entered.
- **Inputs/Outputs:** Terminal menu navigation inputs and dynamic function execution outputs.

---

## 3. How to Run the Script

Ensure you have **Python 3.10 or higher** and the required libraries (`pandas`, `numpy`, `matplotlib`, `scikit-learn`) installed.

1. Open your terminal or command prompt.
2. Navigate to the directory containing `workshop-04.py`:
   ```bash
   cd path/to/week-04-classification
   ```
3. Execute the script using Python:
   ```bash
   python workshop-04.py
   ```
4. Follow the on-screen interactive menu prompts by typing the corresponding task identifier (`1` through `6`) and pressing **Enter**. Type `q` to exit the program.