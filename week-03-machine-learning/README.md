# Week 03: Machine Learning (Linear Regression) - Coursework README

## 1. High-Level Overview

Welcome to the **week-03-machine-learning** university coursework folder. This module introduces supervised machine learning using single-variable and multivariable linear regression on real-world tabular data from the UCI Machine Learning Repository (`student-mat.csv`).

The primary script, `workshop-03.py`, acts as an interactive command-line application housing a centralized menu system. It covers essential data science and machine learning workflows including:
- Environment setup and path-safe CSV dataset loading with `pandas`
- Exploratory data analysis (shape, summary statistics, missing values, duplicates, and data types)
- Statistical visualisation (Pearson correlation heatmaps and feature distribution histograms using `matplotlib` and `seaborn`)
- Supervised regression modelling, train/test splitting, and error evaluation (MAE, MSE, RMSE, and $R^2$) using `scikit-learn`

---

## 2. Detailed Breakdown of `workshop-03.py`

The script is modularly structured, separating individual workshop tasks into distinct functions and providing a dispatch dictionary inside a `main()` runner loop. Below is a comprehensive breakdown of every function and task implemented in the file.

### Data Loading & Path Configuration

#### `load_data()`
- **Purpose:** Loads the UCI Student Performance dataset (`student-mat.csv`) into a `pandas` DataFrame.
- **Logic & Concepts:** Uses `pathlib.Path(__file__).resolve().parent` to locate `student-mat.csv` relative to the script's own directory, preventing `FileNotFoundError` when running from the repository root. Passes `sep=";"` to `pd.read_csv()` because the UCI dataset uses semicolons as column delimiters.
- **Inputs/Outputs:** Takes no inputs; returns a `pandas.DataFrame` containing 395 student records and 33 attributes.

---

### Task Group 1: Dataset Exploration

#### `run_task_1(df)`
- **Purpose:** Audits the structure, quality, and data types of the loaded dataset.
- **Logic & Concepts:**
  - Prints the first 5 rows via `df.head()` (using `print()` for standalone `.py` compatibility).
  - Outputs dataset dimensions (`df.shape`) and full column headers (`list(df.columns)`).
  - Generates summary statistics (count, mean, standard deviation, min, quartiles, max) with `df.describe()`.
  - Checks data integrity by summing null entries (`df.isnull().sum()`) and exact duplicate rows (`df.duplicated().sum()`).
  - Displays column data types (`df.dtypes`) to identify numeric features valid for regression.
- **Inputs/Outputs:** Accepts `df` (`pandas.DataFrame`); prints all diagnostic summaries to standard output.

---

### Task Group 2: Statistical Visualisation

#### `run_task_2(df)`
- **Purpose:** Computes feature correlations and visualises both relationships and feature distributions.
- **Logic & Concepts:**
  - Calculates the Pearson correlation matrix ($r \in [-1, 1]$) using `df.corr(numeric_only=True)` to safely exclude categorical string columns in `pandas` 3.x.
  - Renders an annotated `seaborn` heatmap (`cmap="coolwarm"`, `fmt=".2f"`) highlighting strong positive predictors of final grade `G3` (such as `G2` and `G1`) and negative predictors (such as `failures`).
  - Plots a multi-panel grid of histograms (`df.hist(bins=15)`) to inspect skewness (e.g., right-skewed `absences`) and outliers (such as the zero-grade spike in `G3`).
- **Inputs/Outputs:** Accepts `df` (`pandas.DataFrame`); prints top correlations with `G3` and displays two interactive `matplotlib` chart windows.

---

### Task Group 3: Linear Regression Modelling & Evaluation

#### `evaluate_regression(df, features, target="G3", test_size=0.2, random_state=42, plot=False, title_suffix="")`
- **Purpose:** Reusable helper that trains a `LinearRegression` model, evaluates its performance on unseen test data, and optionally plots the regression line.
- **Logic & Concepts:**
  - Splits `X` (2D feature DataFrame) and `y` (1D target Series) using `train_test_split` with a fixed `random_state=42` for reproducible comparisons.
  - Fits an Ordinary Least Squares model (`model.fit(X_train, y_train)`) to learn the linear relationship $\hat{y} = b_0 + b_1 x$ (or multivariable plane).
  - Evaluates predictions against actual test values using Mean Absolute Error ($\text{MAE} = \frac{1}{n}\sum |y - \hat{y}|$), Mean Squared Error ($\text{MSE} = \frac{1}{n}\sum (y - \hat{y})^2$), Root Mean Squared Error ($\text{RMSE} = \sqrt{\text{MSE}}$), and $R^2$.
  - When `plot=True` and a single feature is used, renders a scatter plot of actual test grades overlaid with the predicted regression line.
- **Inputs/Outputs:** Accepts the DataFrame, feature list, target name, split ratio, and plot flag; prints metrics, optionally displays a chart, and returns a dictionary of evaluation scores.

#### `run_task_3(df)` (Tasks 3a, 3b, 3c, and 3d)
- **Purpose:** Executes the full sequence of single-variable and multivariable regression experiments.
- **Logic & Concepts:**
  - **Base Model & Task 3a:** Trains a single-variable model predicting `G3` from `G2` using an 80/20 split and plots actual vs. predicted values for comparison against the original *Cortez & Silva (2008)* benchmark.
  - **Task 3b (Split Comparison):** Re-evaluates `G2 -> G3` using a 70/30 train/test split (`test_size=0.3`) to observe how training size affects generalization error.
  - **Task 3c (Single-Variable Comparison):** Iterates over three numeric predictors (`["G2", "G1", "failures"]`), compares their MAE/MSE, and programmatically identifies the best single predictor (`G2`).
  - **Task 3d (Multiple Linear Regression):** Combines top correlated numeric features (`["G1", "G2", "failures", "absences", "studytime"]`) to predict `G3` without 2D plotting, comparing multi-feature error against the single-feature baseline.
- **Inputs/Outputs:** Accepts `df` (`pandas.DataFrame`); prints comparative evaluation metrics and displays regression plots for single-variable runs.

---

### Application Core

#### `main()`
- **Purpose:** Central control hub and menu dispatcher for the Week 3 workshop script.
- **Logic & Concepts:**
  - Loads the dataset once at startup via `load_data()`.
  - Maps menu keys (`"1"`, `"2"`, `"3"`) to task descriptions and callable functions inside a dictionary.
  - Runs an infinite `while` loop that prompts for user input (`.strip().lower()`), executes the selected task, or exits cleanly when `"q"` is entered.
- **Inputs/Outputs:** Terminal menu navigation inputs and dynamic task execution outputs.

---

## 3. How to Run the Script

Ensure you have **Python 3.10 or higher** and the required libraries (`pandas`, `numpy`, `matplotlib`, `seaborn`, `scikit-learn`) installed, and that `student-mat.csv` is placed inside the `week-03-machine-learning` folder.

1. Open your terminal or command prompt.
2. Navigate to the directory containing `workshop-03.py`:
   ```bash
   cd path/to/week-03-machine-learning
   ```
3. Execute the script using Python:
   ```bash
   python workshop-03.py
   ```
4. Follow the on-screen interactive menu prompts by typing the corresponding task identifier (`1`, `2`, `3`) and pressing **Enter**. Type `q` to exit the program.

---
---