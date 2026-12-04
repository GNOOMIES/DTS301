![Python](https://img.shields.io/badge/Python-3.12+-blue?logo=python&logoColor=white)

# DTS301 – Applied Artificial Intelligence

Portfolio repository for the **DTS301 Applied Artificial Intelligence** module. Each weekly folder contains a self-contained, menu-driven Python script alongside a detailed breakdown `README.md`.

## Weekly Workshops

| Week | Folder | Script | Summary |
| :--- | :--- | :--- | :--- |
| **Week 01** | [`week-01-python/`](week-01-python/README.md) | `workshop1.py` | Python fundamentals: loops, Fibonacci sequence, list/string functions, temperature converter, Caesar cipher, and Hangman game. |
| **Week 02** | [`week-02-search-algorithms/`](week-02-search-algorithms/README.md) | `workshop2.py` | Uninformed and informed graph search algorithms (BFS, DFS, UCS, Greedy Best-First, and A* Search) with execution timing and regional map routing. |
| **Week 03** | [`week-03-machine-learning/`](week-03-machine-learning/README.md) | `workshop3.py` | Exploratory data analysis (heatmaps, histograms) and single/multiple linear regression on the UCI Student Performance dataset (`student-mat.csv`). |
| **Week 04** | [`week-04-classification/`](week-04-classification/README.md) | `workshop4.py` | Binary and multi-class classification pipelines (Logistic Regression, SVM, Decision Trees, Random Forest, KNN) with feature scaling and evaluation metrics on UCI Breast Cancer, Iris, and Wine datasets. |

## Environment Setup (Windows)

1. Clone the repository and open the `DTS301` folder in VS Code.
2. Run the setup script from the VS Code terminal to create `.venv` and install all dependencies from `requirements.txt`:
   ```powershell
   .\setup.bat