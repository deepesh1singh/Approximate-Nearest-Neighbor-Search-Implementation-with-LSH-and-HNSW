# Approximate Nearest Neighbor (ANN) Search: LSH vs. HNSW

An empirical implementation and benchmarking study of **Approximate Nearest Neighbor (ANN)** search algorithms, comparing **Locality-Sensitive Hashing (LSH)** and **Hierarchical Navigable Small World (HNSW)** graphs against exact brute-force nearest neighbor search.

---

## 📋 Overview

High-dimensional vector similarity search is a foundational component in modern information retrieval, recommendation engines, and vector databases. Exact nearest neighbor search suffers from the *curse of dimensionality*, making exhaustive linear scans computationally prohibitive at scale. 

This repository implements, evaluates, and visualizes the trade-offs between **search latency (query time)** and **retrieval accuracy (Recall@$k$)** across two prominent ANN paradigms:
1. **Locality-Sensitive Hashing (LSH):** A hash-based partitioning approach that groups similar vectors into the same buckets with high probability.
2. **Hierarchical Navigable Small World (HNSW):** A multi-layered proximity graph structure enabling logarithmic-time greedy routing.

---

## 📂 Repository Structure

```text
Approximate-Nearest-Neighbor-Search-Implementation-with-LSH-and-HNSW-main/
├── ANN_LSH_HNSW_Assignment.py              # Core Python implementation, benchmarking, and plotting script
├── ANN_LSH_HNSW_Assignment_Template (1).pdf # Assignment specifications, theoretical questions, and report template
├── ann_results.csv                         # Tabulated benchmark metrics (Recall@k, build time, query latency)
├── recall@5_vs_time.png                    # Trade-off visualization for Recall@5 vs. Query Time
├── recall@10_vs_time.png                   # Trade-off visualization for Recall@10 vs. Query Time
├── recall@15_vs_time.png                   # Trade-off visualization for Recall@15 vs. Query Time
└── README.md                               # Project documentation
```

---

## ✨ Key Features

* **Algorithmic Implementations:** Side-by-side indexing and querying pipelines for LSH and HNSW (with exact $k$-NN ground-truth baseline).
* **Hyperparameter Exploration:** Evaluates how structural parameters (e.g., number of hash tables $L$ and hash functions $K$ for LSH; `M`, `efConstruction`, and `efSearch` for HNSW) impact performance.
* **Comprehensive Evaluation Metrics:** Measures index construction time, average query latency, and **Recall@$k$** for $k \in \{5, 10, 15\}$.
* **Automated Reporting & Visualization:** Exports raw experimental data to `ann_results.csv` and generates Pareto-frontier comparison plots (`recall@5_vs_time.png`, `recall@10_vs_time.png`, `recall@15_vs_time.png`).

---

## 🛠️ Prerequisites & Installation

Ensure you have **Python 3.8+** installed. Install the required scientific computing and visualization libraries:

```bash
pip install numpy pandas matplotlib scikit-learn
```

*(Note: Depending on the specific backend utilized inside `ANN_LSH_HNSW_Assignment.py` for HNSW or LSH—such as `faiss-cpu` or `hnswlib`—install them as needed via `pip install faiss-cpu hnswlib`.)*

---

## 🚀 Usage

1. **Clone or extract the repository:**
   ```bash
   cd Approximate-Nearest-Neighbor-Search-Implementation-with-LSH-and-HNSW-main
   ```

2. **Run the main benchmarking script:**
   ```bash
   python ANN_LSH_HNSW_Assignment.py
   ```

3. **Inspect the outputs:**
   * Check **`ann_results.csv`** for detailed numerical comparisons across configurations.
   * View **`recall@5_vs_time.png`**, **`recall@10_vs_time.png`**, and **`recall@15_vs_time.png`** to analyze the accuracy-speed trade-off curves.

---

## 📊 Experimental Evaluation

The project evaluates retrieval quality using **Recall@$k$**, defined as:

$$\text{Recall}@k = \frac{|G_k \cap A_k|}{k}$$

where $G_k$ is the set of true $k$ nearest neighbors computed via exact search, and $A_k$ is the set of $k$ neighbors returned by the approximate algorithm.

### Generated Visualizations
* **`recall@5_vs_time.png`**: Compares high-precision top-5 retrieval latency.
* **`recall@10_vs_time.png`**: Evaluates standard top-10 retrieval throughput vs. accuracy.
* **`recall@15_vs_time.png`**: Examines broader neighborhood recall scaling across query budgets.

---

## 📄 Reference & Report

Refer to **`ANN_LSH_HNSW_Assignment_Template (1).pdf`** for the theoretical background, experimental setup guidelines, and detailed analysis prompts accompanying the code.
