# Approximate Nearest Neighbor Search Using LSH and HNSW

A Python implementation and experimental evaluation of **Approximate
Nearest Neighbor (ANN) search** using **Locality-Sensitive Hashing
(LSH)** and **Hierarchical Navigable Small World (HNSW)** indices from
FAISS. The project uses image embeddings extracted from the CIFAR-10
dataset with a pretrained ResNet-18 model and compares approximate
search methods against an exact L2-search baseline.

The experiments evaluate the trade-off between retrieval accuracy and
query speed using Recall@5, Recall@10, Recall@15, average query time,
and index build time.

------------------------------------------------------------------------

## Table of Contents

-   [Overview](#overview)
-   [Objectives](#objectives)
-   [How It Works](#how-it-works)
    -   [Dataset and Embedding
        Extraction](#1-dataset-and-embedding-extraction)
    -   [Exact Nearest Neighbor
        Search](#2-exact-nearest-neighbor-search)
    -   [Locality-Sensitive Hashing](#3-locality-sensitive-hashing-lsh)
    -   [Hierarchical Navigable Small
        World](#4-hierarchical-navigable-small-world-hnsw)
-   [Project Structure](#project-structure)
-   [Technologies Used](#technologies-used)
-   [Requirements](#requirements)
-   [Installation](#installation)
-   [Running the Project](#running-the-project)
-   [Experimental Configuration](#experimental-configuration)
-   [Evaluation Metrics](#evaluation-metrics)
-   [Experimental Results](#experimental-results)
-   [Performance Analysis](#performance-analysis)
-   [Output Files](#output-files)
-   [Implementation Details](#implementation-details)
-   [Reproducibility Notes](#reproducibility-notes)
-   [Troubleshooting](#troubleshooting)
-   [References](#references)

------------------------------------------------------------------------

## Overview

Nearest Neighbor Search is a fundamental operation in machine learning,
information retrieval, recommendation systems, and computer vision.
Given a query vector, the objective is to retrieve the most similar
vectors from a database.

An exact nearest-neighbor search compares a query against every database
vector. This can become computationally expensive as the database grows,
particularly for high-dimensional representations.

Approximate Nearest Neighbor algorithms address this problem by
organizing the database so that likely neighbors can be retrieved
without exhaustively comparing every vector. This project studies two
approaches:

-   **Locality-Sensitive Hashing (LSH):** uses hash-based
    representations to retrieve approximate neighbors.
-   **Hierarchical Navigable Small World (HNSW):** uses a navigable
    graph to efficiently explore a vector database.

Both methods are evaluated against FAISS `IndexFlatL2`, which provides
exact L2 nearest-neighbor search and serves as the ground-truth
baseline.

## Objectives

The main objectives are:

1.  Load the CIFAR-10 training and test datasets.
2.  Extract feature embeddings using a pretrained ResNet-18 model.
3.  L2-normalize the extracted embeddings.
4.  Compute exact nearest neighbors using FAISS.
5.  Build and evaluate FAISS LSH indices with different numbers of hash
    bits.
6.  Build and evaluate FAISS HNSW indices with different graph and
    search parameters.
7.  Measure Recall@5, Recall@10, Recall@15, average query time, and
    index build time.
8.  Compare accuracy and speed across the evaluated configurations.
9.  Generate recall-versus-query-time plots and save the experiment
    results to CSV.

------------------------------------------------------------------------

## How It Works

The implementation follows this general pipeline:

``` text
                 CIFAR-10 Dataset
                         |
             +-----------+-----------+
             |                       |
        Training Images          Test Images
             |                       |
             +-----------+-----------+
                         |
                Pretrained ResNet-18
                         |
                Feature Extraction
                         |
                 L2 Normalization
                         |
             +-----------+-----------+
             |                       |
       Database Embeddings      Query Embeddings
             |                       |
             +-----------+-----------+
                         |
              Exact L2 Ground Truth
                         |
             +-----------+-----------+
             |                       |
            LSH                     HNSW
             |                       |
       Approximate Search      Approximate Search
             |                       |
             +-----------+-----------+
                         |
               Recall and Time Metrics
                         |
               Results CSV and Plots
```

### 1. Dataset and Embedding Extraction

The project uses the **CIFAR-10** image classification dataset through
`torchvision.datasets.CIFAR10`.

CIFAR-10 contains: - 50,000 training images. - 10,000 test images. - 10
image classes. - RGB images with original dimensions of 32 × 32 pixels.

The implementation resizes the images to 224 × 224 pixels to make them
suitable for the pretrained ResNet-18 model.

#### Image preprocessing

The following transformations are applied:

1.  Resize images to 224 × 224.
2.  Convert images into PyTorch tensors.
3.  Normalize using ImageNet mean and standard deviation.

``` python
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

transform = transforms.Compose([
    transforms.Resize(224),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=IMAGENET_MEAN,
        std=IMAGENET_STD
    )
])
```

#### ResNet-18 feature extraction

A pretrained ResNet-18 model with ImageNet weights is used to extract
image features.

The final classification layer is replaced with `nn.Identity()` so that
the model returns feature embeddings instead of class predictions.

``` python
model = models.resnet18(
    weights=models.ResNet18_Weights.IMAGENET1K_V1
)

model.fc = nn.Identity()
model.eval()
```

The resulting feature representation has **512 dimensions** per image.

#### L2 normalization

Each embedding is normalized to unit length:

\[ `\hat{x}`{=tex} = `\frac{x}{\max(\|x\|_2,\epsilon)}`{=tex} \]

where: - (x) is the original embedding. - (\|x\|\_2) is its L2 norm. -
(`\epsilon`{=tex}) is a small positive value used to avoid division by
zero.

The implementation uses a minimum norm of (10\^{-6}).

The normalized embeddings are converted to NumPy arrays with `float32`
data type for FAISS.

### 2. Exact Nearest Neighbor Search

Exact nearest-neighbor search is performed using FAISS `IndexFlatL2`.

``` python
index = faiss.IndexFlatL2(D)
index.add(database_embeddings)

distances, indices = index.search(
    query_embeddings,
    k
)
```

Here, `D` is the embedding dimension and `k` is the number of neighbors
to retrieve.

`IndexFlatL2` calculates exact squared L2 distances between query
vectors and database vectors. The returned neighbor indices are used as
the ground truth for evaluating LSH and HNSW.

The exact-search implementation is also measured as a baseline.

### 3. Locality-Sensitive Hashing (LSH)

Locality-Sensitive Hashing is an approximate search technique that maps
high-dimensional vectors into compact hash representations.

The objective is to make similar vectors more likely to have similar
hash representations, allowing approximate retrieval without performing
a complete exact search.

This project uses FAISS `IndexLSH`.

``` python
index = faiss.IndexLSH(D, nbits)
index.add(embeddings)
```

The implementation evaluates four hash configurations:

  Parameter                       Values
  ------------------------------- -------------------
  Number of hash bits (`nbits`)   64, 128, 256, 512

The number of bits controls the size of the binary representation.
Different values are evaluated to understand how the hash configuration
affects retrieval quality and query time.

**Important:** LSH results are evaluated against the exact L2
nearest-neighbor results, so the reported recall measures agreement with
the exact L2 ranking.

### 4. Hierarchical Navigable Small World (HNSW)

HNSW is a graph-based approximate nearest-neighbor algorithm.

It constructs a hierarchical graph in which each vector is represented
by a node. The graph contains connections between nearby vectors,
allowing search to navigate toward promising candidates rather than
scanning the entire database.

This project implements HNSW using FAISS `IndexHNSWFlat` with the L2
distance metric.

``` python
index = faiss.IndexHNSWFlat(D, M)
index.hnsw.efConstruction = efConstruction
index.add(embeddings)
```

Three important parameters control the behavior of HNSW.

#### M --- Number of connections

`M` controls the number of graph connections maintained for each node.
Larger values generally create a denser graph and can improve search
quality, but may increase memory consumption and index construction
time.

Evaluated values:

``` python
M_values = [8, 16, 32, 64]
```

#### efConstruction --- Index construction parameter

`efConstruction` controls the size of the candidate list considered
during graph construction.

A larger value can improve graph quality at the cost of additional
construction time.

The experiment keeps this parameter fixed:

``` python
efConstruction = 40
```

#### efSearch --- Search parameter

`efSearch` controls the size of the candidate list considered during
querying.

A larger value generally improves recall by exploring more candidates,
but increases query time.

Evaluated values:

``` python
efSearch_values = [32, 64, 128, 256]
```

The search parameter is assigned before querying:

``` python
index.hnsw.efSearch = efSearch

distances, indices = index.search(
    queries,
    k
)
```

The experiment therefore evaluates 16 HNSW configurations:

\[ 4 M`\text{ values}`{=tex}
`\times 4`{=tex} efSearch`\text{ values}`{=tex} =
16`\text{ configurations}`{=tex} \]

------------------------------------------------------------------------

## Project Structure

``` text
Approximate-Nearest-Neighbor-Search-Implementation-with-LSH-and-HNSW/
│
├── ANN_LSH_HNSW_Assignment.py
│   └── Main implementation and evaluation pipeline
│
├── ANN_LSH_HNSW_Assignment_Template (1).pdf
│   └── Assignment description, requirements, and code template
│
├── ann_results.csv
│   └── Recorded evaluation results for all configurations
│
├── recall@5_vs_time.png
│   └── Recall@5 versus average query time
│
├── recall@10_vs_time.png
│   └── Recall@10 versus average query time
│
├── recall@15_vs_time.png
│   └── Recall@15 versus average query time
│
├── README.md
│   └── Project documentation
│
└── data/
    └── CIFAR-10 dataset (downloaded when required)
```

The `data/` directory is created or populated by `torchvision` when the
dataset needs to be downloaded. It is not included among the supplied
project files.

## Technologies Used

  Technology    Purpose
  ------------- -------------------------------------------------
  Python        Main programming language
  NumPy         Numerical operations and embedding arrays
  PyTorch       Deep learning model execution
  Torchvision   CIFAR-10 loading, preprocessing, and ResNet-18
  FAISS         Exact and approximate nearest-neighbor indexing
  Pandas        Experiment result management and CSV export
  Matplotlib    Performance visualization
  tqdm          Progress bars during embedding extraction

## Requirements

The implementation imports the following Python packages:

-   `numpy`
-   `torch`
-   `torchvision`
-   `faiss-cpu`
-   `tqdm`
-   `matplotlib`
-   `pandas`

It also uses Python standard-library modules such as `time`, `os`,
`sys`, and `warnings`.

**Note:** The supplied Python script uses FAISS, PyTorch, and
Torchvision. It does not use `hnswlib`, `scikit-learn`, or `scipy` in
the implementation shown in this repository.

A Python environment compatible with the installed PyTorch, Torchvision,
and FAISS versions is required.

## Installation

### 1. Clone the repository

``` bash
git clone <YOUR_REPOSITORY_URL>
cd Approximate-Nearest-Neighbor-Search-Implementation-with-LSH-and-HNSW
```

Replace `<YOUR_REPOSITORY_URL>` with the actual Git repository URL.

Alternatively, download and extract the project ZIP file, then open a
terminal in the extracted directory.

### 2. Create a virtual environment (recommended)

**Windows:**

``` bash
python -m venv venv
venv\Scripts\activate
```

**Linux / macOS:**

``` bash
python3 -m venv venv
source venv/bin/activate
```

### 3. Upgrade pip

``` bash
python -m pip install --upgrade pip
```

### 4. Install dependencies

``` bash
pip install numpy pandas matplotlib tqdm
pip install torch torchvision
pip install faiss-cpu
```

If installation fails because of a Python or platform compatibility
issue, install compatible PyTorch, Torchvision, and FAISS builds for
your environment. For CPU-only execution, use the CPU-compatible PyTorch
installation instructions.

### 5. Verify the installation

``` bash
python -c "import numpy, pandas, matplotlib, torch, torchvision, faiss, tqdm; print('All dependencies imported successfully.')"
```

------------------------------------------------------------------------

## Running the Project

Run the main Python script from the project directory:

``` bash
python ANN_LSH_HNSW_Assignment.py
```

The program executes the following stages.

  Stage   Operation
  ------- ------------------------------------------
  1       Load CIFAR-10 training and test datasets
  2       Extract ResNet-18 embeddings
  3       Normalize the embeddings
  4       Compute exact L2 ground truth
  5       Evaluate exact-search baseline
  6       Build and evaluate LSH indices
  7       Build and evaluate HNSW indices
  8       Calculate recall and query-time metrics
  9       Save results to CSV
  10      Generate recall-versus-query-time plots

### First execution

On the first run, the program may need to download:

1.  The CIFAR-10 dataset.
2.  The pretrained ResNet-18 ImageNet weights.

An internet connection and sufficient disk space are therefore required
for the initial setup.

The code is configured to use the CPU:

``` python
DEVICE = 'cpu'
```

Consequently, embedding extraction and indexing may take a considerable
amount of time, depending on the computer's hardware.

------------------------------------------------------------------------

## Experimental Configuration

The main experiment uses the following configuration:

  Parameter                            Value
  ----------------------------- ------------
  Feature extraction model         ResNet-18
  Embedding dimension                    512
  Device                                 CPU
  Batch size                             128
  Training database size              50,000
  Test query size                     10,000
  Maximum retrieved neighbors             15
  Random seed                             42
  FAISS OpenMP threads                     4
  Distance metric                 Squared L2
  HNSW efConstruction                     40

The training embeddings form the search database, while test embeddings
are used as queries.

The configuration selects up to 50,000 training samples and 10,000 test
samples. Since these are the full CIFAR-10 training and test set sizes,
the supplied configuration uses the complete datasets.

### LSH experiments

``` python
lsh_nbits_values = [64, 128, 256, 512]
```

Four LSH configurations are evaluated.

### HNSW experiments

``` python
hnsw_M_values = [8, 16, 32, 64]
hnsw_efSearch_values = [32, 64, 128, 256]
efConstruction_const = 40
```

Sixteen HNSW configurations are evaluated.

Together with the exact-search baseline, the experiment records:

\[ 1 + 4 + 16 = 21`\text{ configurations}`{=tex} \]

------------------------------------------------------------------------

## Evaluation Metrics

### 1. Recall@K

Recall@K measures the proportion of exact top-K neighbors that are also
returned by the approximate search method.

The formula used is:

\[ `\operatorname{Recall@K}`{=tex} = `\frac{
\sum_{i=1}^{N}
\left|G_i^K \cap P_i^K\right|
}{
N \times K
}`{=tex} \]

where:

-   \(N\) is the number of query vectors.
-   (G_i\^K) is the set of exact top-K neighbor indices for query (i).
-   (P_i\^K) is the set of predicted top-K neighbor indices.
-   \(K\) is the number of neighbors considered.

The project calculates:

-   **Recall@5:** overlap between the five predicted and five exact
    nearest neighbors.
-   **Recall@10:** overlap between the ten predicted and ten exact
    nearest neighbors.
-   **Recall@15:** overlap between the fifteen predicted and fifteen
    exact nearest neighbors.

A recall of `1.0` means all returned top-K neighbors match the exact
top-K neighbor set for every query, under the implemented recall
calculation.

### 2. Average Query Time

Average query time measures the time required to search all test queries
divided by the number of queries.

\[ T\_{`\text{avg}`{=tex}} = `\frac{T_{\text{total}}}{N}`{=tex}
`\times 1000`{=tex} \]

The result is reported in milliseconds per query.

### 3. Index Build Time

Index build time measures the time taken to construct an index and add
the database embeddings to it.

It is reported in seconds.

For the exact-search baseline, the CSV records a build time of `0.0` as
configured in the experiment. This should not be interpreted as a
measurement of the actual time taken to create the exact FAISS index.

------------------------------------------------------------------------

## Experimental Results

The supplied `ann_results.csv` contains 21 recorded configurations.

The following table presents the recorded results. Query time is in
milliseconds per query and build time is in seconds.

  --------------------------------------------------------------------------
  Method        Recall@5    Recall@10    Recall@15   Query time   Build time
                                                           (ms)          (s)
  --------- ------------ ------------ ------------ ------------ ------------
  Exact          1.00000      1.00000     1.000000     0.435727     0.000000
  Search                                                        

  LSH 64         0.02430      0.02938     0.032767     0.017965     0.031581
  bits                                                          

  LSH 128        0.07456      0.08197     0.089867     0.023232     0.072968
  bits                                                          

  LSH 256        0.17376      0.18933     0.200300     0.036907     0.097535
  bits                                                          

  LSH 512        0.30276      0.32459     0.339227     0.074625     0.185319
  bits                                                          

  HNSW M=8,      0.87662      0.85272     0.832473     0.043214     2.991684
  ef=32                                                         

  HNSW M=8,      0.93972      0.92654     0.914973     0.056349     2.991684
  ef=64                                                         

  HNSW M=8,      0.97350      0.96679     0.960920     0.109861     2.991684
  ef=128                                                        

  HNSW M=8,      0.98836      0.98561     0.983080     0.215093     2.991684
  ef=256                                                        

  HNSW           0.92918      0.91022     0.894727     0.061077     3.407606
  M=16,                                                         
  ef=32                                                         

  HNSW           0.97204      0.96342     0.956300     0.081244     3.407606
  M=16,                                                         
  ef=64                                                         

  HNSW           0.99058      0.98726     0.984620     0.152336     3.407606
  M=16,                                                         
  ef=128                                                        

  HNSW           0.99720      0.99629     0.995327     0.269378     3.407606
  M=16,                                                         
  ef=256                                                        

  HNSW           0.97676      0.97010     0.963040     0.093399     6.423095
  M=32,                                                         
  ef=32                                                         

  HNSW           0.99342      0.99125     0.988787     0.141956     6.423095
  M=32,                                                         
  ef=64                                                         

  HNSW           0.99870      0.99821     0.997347     0.274439     6.423095
  M=32,                                                         
  ef=128                                                        

  HNSW           0.99980      0.99969     0.999440     0.455228     6.423095
  M=32,                                                         
  ef=256                                                        

  HNSW           0.98768      0.98351     0.979513     0.220105     7.837627
  M=64,                                                         
  ef=32                                                         

  HNSW           0.99688      0.99555     0.994147     0.198764     7.837627
  M=64,                                                         
  ef=64                                                         

  HNSW           0.99926      0.99902     0.998680     0.327548     7.837627
  M=64,                                                         
  ef=128                                                        

  HNSW           0.99984      0.99980     0.999767     0.521061     7.837627
  M=64,                                                         
  ef=256                                                        
  --------------------------------------------------------------------------

### Best recorded configurations

**Highest LSH recall:** LSH with 512 bits.

-   Recall@5: 0.30276
-   Recall@10: 0.32459
-   Recall@15: 0.339227
-   Average query time: 0.074625 ms

**Highest HNSW recall:** HNSW with M=64 and efSearch=256.

-   Recall@5: 0.99984
-   Recall@10: 0.99980
-   Recall@15: 0.999767
-   Average query time: 0.521061 ms

**Fastest recorded approximate configuration:** LSH with 64 bits.

-   Recall@5: 0.02430
-   Recall@10: 0.02938
-   Recall@15: 0.032767
-   Average query time: 0.017965 ms

**High-recall HNSW configuration:** HNSW with M=32 and efSearch=64.

-   Recall@5: 0.99342
-   Recall@10: 0.99125
-   Recall@15: 0.988787
-   Average query time: 0.141956 ms

These are results from the supplied CSV, not guaranteed timings for a
new run.

------------------------------------------------------------------------

## Performance Analysis

### LSH analysis

The recorded LSH experiments show that increasing the number of hash
bits improves recall.

  LSH configuration     Recall@10   Query time (ms)
  ------------------- ----------- -----------------
  64 bits                 0.02938          0.017965
  128 bits                0.08197          0.023232
  256 bits                0.18933          0.036907
  512 bits                0.32459          0.074625

Observations:

-   LSH with 64 bits provides the lowest query time among the recorded
    approximate configurations.
-   Increasing the number of bits improves agreement with the exact
    nearest-neighbor results.
-   LSH with 512 bits achieves the highest recall among the tested LSH
    configurations.
-   The improvement in recall comes with increased query time and index
    build time.
-   In these experiments, LSH is faster than HNSW but has substantially
    lower recall.

### HNSW analysis

The HNSW experiments demonstrate how `M` and `efSearch` affect retrieval
quality and query time.

Observations:

-   Increasing `efSearch` generally improves recall because more
    candidates are explored.
-   Increasing `M` generally improves graph connectivity and can improve
    recall.
-   Larger graph configurations take more time to build.
-   Higher search effort generally increases query time.
-   HNSW achieves recall values close to exact search in several tested
    configurations.

For example, HNSW with M=32 and efSearch=64 achieves Recall@10 of
`0.99125` with an average query time of `0.141956 ms`.

HNSW with M=64 and efSearch=256 achieves the highest recorded
approximate Recall@10 of `0.99980`, but its average query time is
`0.521061 ms`.

### LSH versus HNSW

  -----------------------------------------------------------------------
  Comparison              LSH                     HNSW
  ----------------------- ----------------------- -----------------------
  Main approach           Hash-based indexing     Graph-based indexing

  Fastest recorded query  0.017965 ms             0.043214 ms

  Highest recorded        0.32459                 0.99980
  Recall@10                                       

  Highest-recall          512 bits                M=64, efSearch=256
  configuration                                   

  Main trade-off          Very fast queries,      Higher recall, more
                          lower recall            construction and search
                                                  effort
  -----------------------------------------------------------------------

The recorded experiments show that HNSW provides substantially higher
recall than LSH for this dataset and evaluation setup. LSH provides the
lowest query times, but its recall is considerably lower.

### Exact search comparison

Exact search achieves recall of `1.0` by definition because its results
are used as the ground truth.

Its recorded average query time is `0.435727 ms`.

Some HNSW configurations achieve high recall with lower recorded query
time than the exact baseline. However, the highest-recall HNSW
configuration is slower than the exact baseline in this particular CSV.

These measurements should be interpreted as results from the supplied
experiment, not as universal performance guarantees. Actual results
depend on hardware, software versions, indexing parameters, and system
load.

------------------------------------------------------------------------

## Output Files

### 1. `ann_results.csv`

Contains the recorded results for all 21 configurations.

Columns:

  Column                Description
  --------------------- -------------------------------------------
  `method`              Search method and parameter configuration
  `recall@5`            Recall at 5 neighbors
  `recall@10`           Recall at 10 neighbors
  `recall@15`           Recall at 15 neighbors
  `avg_query_time_ms`   Average query time in milliseconds
  `build_time_s`        Index build time in seconds

The CSV is generated by the Python script after the evaluation.

### 2. `recall@5_vs_time.png`

Scatter plot comparing Recall@5 against average query time for exact
search, LSH, and HNSW configurations.

### 3. `recall@10_vs_time.png`

Scatter plot comparing Recall@10 against average query time.

### 4. `recall@15_vs_time.png`

Scatter plot comparing Recall@15 against average query time.

The plots show the accuracy-versus-speed trade-off across the tested
index configurations.

------------------------------------------------------------------------

## Implementation Details

The main implementation is contained in:

``` text
ANN_LSH_HNSW_Assignment.py
```

The major functions are:

  -----------------------------------------------------------------------
  Function                            Responsibility
  ----------------------------------- -----------------------------------
  `load_cifar10_data()`               Loads CIFAR-10 and applies image
                                      preprocessing

  `extract_embeddings()`              Extracts normalized ResNet-18
                                      feature vectors

  `compute_ground_truth()`            Computes exact nearest neighbors
                                      using FAISS

  `build_lsh_index()`                 Builds an LSH index

  `search_lsh()`                      Searches the LSH index and measures
                                      query time

  `build_hnsw_index()`                Builds an HNSW index

  `search_hnsw()`                     Searches the HNSW index and
                                      measures query time

  `calculate_recall()`                Calculates Recall@K

  `main()`                            Runs the full experiment and
                                      generates outputs
  -----------------------------------------------------------------------

### Random seed

The implementation sets NumPy and PyTorch random seeds to 42:

``` python
np.random.seed(42)
torch.manual_seed(42)
```

It also configures FAISS to use four OpenMP threads:

``` python
faiss.omp_set_num_threads(4)
```

These settings help make the experiment more reproducible, although they
do not guarantee identical timings across machines or runs.

------------------------------------------------------------------------

## Reproducibility Notes

-   The supplied script uses CPU execution.
-   The CIFAR-10 dataset is downloaded automatically when it is not
    found locally.
-   Pretrained ResNet-18 weights may also be downloaded on the first
    execution.
-   The database and query sets are selected using NumPy's random
    generator with seed 42.
-   FAISS is configured to use four OpenMP threads.
-   Query times can vary with hardware, background processes, software
    versions, and system load.
-   The values in the results table are taken from the supplied
    `ann_results.csv`. Running the program again can overwrite the CSV
    and plot files with new measurements.

## Troubleshooting

### 1. `ModuleNotFoundError: No module named 'faiss'`

Install the CPU FAISS package:

``` bash
pip install faiss-cpu
```

### 2. PyTorch or Torchvision installation errors

Install compatible versions of PyTorch and Torchvision for your Python
version and operating system. Refer to the official PyTorch installation
instructions.

### 3. CIFAR-10 download failure

Check your internet connection and ensure that the process can write to
the project directory. The dataset is stored under:

``` text
./data
```

### 4. Pretrained model download failure

The ResNet-18 ImageNet weights must be available locally or downloadable
when the model is initialized. Check your internet connection and
available disk space.

### 5. Slow execution

The implementation uses CPU execution and processes up to 60,000 images
through ResNet-18. Feature extraction and exact ground-truth computation
can take considerable time.

The script also builds and evaluates multiple indices, so the complete
experiment can take longer than a single search.

------------------------------------------------------------------------

## References

-   **FAISS:** <https://github.com/facebookresearch/faiss>
-   **PyTorch:** <https://pytorch.org/>
-   **Torchvision:** <https://pytorch.org/vision/stable/index.html>
-   **CIFAR-10 Dataset:** <https://www.cs.toronto.edu/~kriz/cifar.html>
-   **ResNet Paper:** [Deep Residual Learning for Image
    Recognition](https://arxiv.org/abs/1512.03385)
-   **HNSW Paper:** [Efficient and robust approximate nearest neighbor
    search using Hierarchical Navigable Small World
    graphs](https://arxiv.org/abs/1603.09320)

------------------------------------------------------------------------

## Conclusion

This project implements and evaluates two approximate nearest-neighbor
search techniques, LSH and HNSW, using ResNet-18 embeddings extracted
from CIFAR-10 images.

The experimental results demonstrate different accuracy-speed
trade-offs:

-   LSH provides very fast approximate queries but relatively low recall
    in the tested configurations.
-   HNSW achieves recall close to exact search, with query time
    depending on its graph and search parameters.
-   Increasing LSH hash bits improves recall, while increasing HNSW
    search effort generally improves retrieval quality at additional
    computational cost.
-   Exact FAISS L2 search provides the ground-truth neighbor rankings
    used to evaluate both approximate methods.

Overall, the experiments illustrate how ANN indexing strategies and
hyperparameter selection influence the balance between retrieval
accuracy, query latency, and index construction cost.
