# Approximate Nearest Neighbor (ANN) Search with LSH and HNSW

This project implements and evaluates Approximate Nearest Neighbor (ANN) search algorithms, specifically focusing on Locality-Sensitive Hashing (LSH) and Hierarchical Navigable Small World (HNSW) graphs.

## Project Structure

- `ANN_LSH_HNSW_Assignment.py`: Main Python script containing the implementation of ANN algorithms
- `ann_results.csv`: Results of the ANN search performance evaluation
- `recall@5_vs_time.png`: Performance plot showing recall@5 vs time
- `recall@10_vs_time.png`: Performance plot showing recall@10 vs time
- `recall@15_vs_time.png`: Performance plot showing recall@15 vs time

## Requirements

To run this project, you'll need:
- Python 3.6+
- Required Python packages (install using `pip install -r requirements.txt`):
  - numpy
  - pandas
  - matplotlib
  - hnswlib
  - scikit-learn
  - scipy

## Usage

1. Clone the repository
2. Install the required dependencies
3. Run the main script:
   ```
   python ANN_LSH_HNSW_Assignment.py
   ```

The script will:
1. Load or generate the dataset
2. Implement and run LSH and HNSW algorithms
3. Evaluate performance using recall metrics
4. Generate performance plots

## Performance Metrics

The project evaluates the following metrics:
- Recall@5
- Recall@10
- Recall@15
- Query time

Results are saved in `ann_results.csv` and visualized in the corresponding PNG files.

## Results

Performance plots showing the trade-off between recall and query time are available as:
- `recall@5_vs_time.png`
- `recall@10_vs_time.png`
- `recall@15_vs_time.png`
