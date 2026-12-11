# Week 05: Unsupervised Learning (Clustering Algorithms) - Coursework README

## 1. High-Level Overview

Welcome to the **week-05-clustering-algorithms** university coursework folder. This workshop explores unsupervised machine learning techniques for grouping unlabelled datasets without predefined output categories using `scipy`, `scikit-learn`, `pandas`, `numpy`, and `matplotlib`.

The primary script, `workshop-05.py`, acts as an interactive command-line application housing all hierarchical and partitioning clustering tasks from the workshop. It covers:
- Agglomerative hierarchical clustering and linkage dendrograms (`single`, `complete`, and `average` linkage)
- K-Means partitioning on synthetic medical patient data (`Age` vs. `BMI`)
- Scaling experiments across varying sample sizes (`25`, `75`, `125`, `175`) and cluster counts ($k = 2$ to $6$)
- Multi-feature K-Means clustering on the UCI Iris dataset ($k = 3$ and $k = 2$ to $7$) with Elbow Method (Inertia/WCSS) and Silhouette Score validation

---

## 2. Detailed Breakdown of `workshop-05.py`

The script is modularly structured around reusable plotting and data-generation helpers, task-specific runner functions, and a central menu loop inside `main()`. Below is a breakdown of every function implemented in the file.

### Task 2: Hierarchical Clustering Dendrograms

#### `plot_dendrogram_trio(points_array, labels, title_prefix)`
- **Purpose:** Renders a side-by-side 1×3 comparison of hierarchical clustering dendrograms using three linkage criteria.
- **Logic & Concepts:** Iterates over `["single", "complete", "average"]`, computes the hierarchical linkage matrix via `scipy.cluster.hierarchy.linkage()`, and plots each tree using `hierarchy.dendrogram()` with Euclidean distance on the y-axis and rotated point labels on the x-axis.
- **Inputs/Outputs:** Accepts a 2D NumPy coordinate array (`points_array`), a list of point label strings (`labels`), and a subplot title prefix (`title_prefix`); displays a 3-panel Matplotlib figure.

#### `run_task_2()`
- **Purpose:** Executes Task 2 (base, 2a, 2b, and 2c) by generating dendrogram trios across three progressively larger point sets.
- **Logic & Concepts:**
  - **Task 2 & 2a:** Evaluates the 3-point dataset (`P1`–`P3`: `[1, 2]`, `[2, 3]`, `[4, 2]`) across single, complete, and average linkage.
  - **Task 2b:** Applies all three linkage methods to the 10 specified worksheet coordinates (`P1`–`P10`).
  - **Task 2c:** Uses `np.random.seed(42)` and `np.random.uniform(0, 10, size=(20, 2))` to generate 20 random 2D points (`P1`–`P20`) and compare linkage behaviour (such as chaining in single linkage vs. compact clusters in complete/average linkage).
- **Inputs/Outputs:** Takes no arguments; prints section headers and displays three 1×3 dendrogram figures sequentially.

---

### Task 3 (+ Exercises 1 & 2): K-Means on Synthetic Patient Data

#### `generate_patient_data(size, seed=42)`
- **Purpose:** Generates reproducible synthetic medical datasets pairing patient age and BMI.
- **Logic & Concepts:** Seeds NumPy (`np.random.seed(seed)`), samples integer ages in `[20, 80)` via `np.random.randint`, samples continuous BMIs in `[18, 35)` via `np.random.uniform`, and returns them as a two-column `pandas.DataFrame`.
- **Inputs/Outputs:** Accepts `size` (integer sample count) and optional `seed`; returns a `DataFrame` with `"age"` and `"bmi"` columns.

#### `run_task_3()`
- **Purpose:** Implements the baseline K-Means clustering model on 25 patient records with $k = 2$.
- **Logic & Concepts:** Fits `KMeans(n_clusters=2, random_state=42, n_init=10)` on the `age` and `bmi` features, extracts cluster assignments (`fit_predict`) and centroid coordinates (`cluster_centers_`), computes Within-Cluster Sum of Squares (`kmeans.inertia_`) and `silhouette_score`, and renders a scatter plot marking centroids with red `X` symbols.
- **Inputs/Outputs:** Takes no arguments; prints inertia, silhouette score, and centroid coordinates, and displays a scatter plot.

#### `run_exercises_1_2()`
- **Purpose:** Runs Challenge Exercises 1 and 2 to examine how dataset density and cluster count affect K-Means partitions.
- **Logic & Concepts:**
  - **Exercise 1:** Generates four patient datasets of sizes `25`, `75`, `125`, and `175`, fits `KMeans(n_clusters=2)` on each, and plots a 2×2 comparison grid.
  - **Exercise 2:** For each of the four sample sizes, loops $k$ from `2` to `6`, logging a formatted table of `Size`, `k`, `Inertia`, and `Silhouette Score` while displaying a 1×5 scatter grid per sample size.
- **Inputs/Outputs:** Takes no arguments; prints a 20-row metrics table and displays five Matplotlib figures (one 2×2 grid for Exercise 1 and four 1×5 grids for Exercise 2).

---

### Task 4 (+ Exercises 3 & 4): Advanced K-Means on the Iris Dataset

#### `run_task_4()`
- **Purpose:** Applies K-Means clustering to the 4-feature UCI Iris dataset (`150` samples) and evaluates cluster counts across $k = 2$ to $7$.
- **Logic & Concepts:**
  - **Exercise 3:** Loads `sklearn.datasets.load_iris()`, fits `KMeans(n_clusters=3, random_state=42, n_init=10)` across all four sepal/petal features, prints inertia and silhouette score, and plots predicted cluster assignments alongside the ground-truth species labels using Petal Length vs. Petal Width.
  - **Exercise 4:** Loops $k$ from `2` to `7`, recording inertia and `silhouette_score` at each step, plotting a 2×3 grid of cluster partitions, and rendering a side-by-side **Elbow Method** (Inertia vs. $k$) and **Silhouette Score vs. $k$** diagnostic figure to assess optimal cluster count.
- **Inputs/Outputs:** Takes no arguments; prints Iris summary metrics and displays three Matplotlib figures.

---

### Application Core

#### `main()`
- **Purpose:** Central interactive menu loop and task dispatcher for the Workshop 5 script.
- **Logic & Concepts:** Maps menu keys (`"2"`, `"3"`, `"3e"`, `"4"`) to task descriptions and callable functions inside a dictionary, running a `while True` loop until `"q"` is entered.
- **Inputs/Outputs:** Reads console menu selections via `input().strip().lower()` and executes the corresponding clustering workflow.

---

## 3. How to Run the Script

Ensure `numpy`, `pandas`, `scipy`, `matplotlib`, and `scikit-learn` are installed (all are included in the root `requirements.txt` and university Anaconda environment).

1. Open a terminal in the root `DTS301` folder.
2. Run the script:
   ```powershell
   # University Lab PC (Anaconda)
   & "C:\ProgramData\anaconda3\python.exe" .\week-05-clustering-algorithms\workshop-05.py

   # Standard Python / Activated .venv
   python .\week-05-clustering-algorithms\workshop-05.py
