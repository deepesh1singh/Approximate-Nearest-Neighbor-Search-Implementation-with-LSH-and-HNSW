import numpy as np
import torch
import torch.nn as nn
import torchvision
import torchvision.models as models
import torchvision.transforms as transforms
from torch.utils.data import DataLoader, Subset
import faiss
import time
from tqdm import tqdm
import matplotlib.pyplot as plt
import pandas as pd
from typing import Tuple, Dict, List, Any
import os
import sys
import warnings

# Suppress harmless user warnings
warnings.filterwarnings("ignore", category=UserWarning)

# --- Configuration ---
DEVICE = 'cpu'
print(f"Using device: {DEVICE}")

# Set random seeds for reproducibility
np.random.seed(42)
torch.manual_seed(42)
faiss.omp_set_num_threads(4) 

# --- Utility Functions ---

def load_cifar10_data(data_dir: str = './data') -> \
        Tuple[torchvision.datasets.CIFAR10, torchvision.datasets.CIFAR10]:
    """
    Load CIFAR-10 dataset. 
    """
    IMAGENET_MEAN = [0.485, 0.456, 0.406]
    IMAGENET_STD = [0.229, 0.224, 0.225]

    transform = transforms.Compose([
        transforms.Resize(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)
    ])
    
    # Check if data exists, if not download it
    data_exists = os.path.exists(os.path.join(data_dir, 'cifar-10-batches-py'))
    download_flag = not data_exists
    
    if download_flag:
        print(f"CIFAR-10 not found. Downloading to {os.path.abspath(data_dir)}...")
    else:
        print(f"Loading local CIFAR-10 data from {os.path.abspath(data_dir)}...")

    try:
        train_dataset = torchvision.datasets.CIFAR10(root=data_dir, train=True, 
                                                     download=download_flag, transform=transform)
        test_dataset = torchvision.datasets.CIFAR10(root=data_dir, train=False, 
                                                    download=download_flag, transform=transform)
    except Exception as e:
        print(f"Error during CIFAR-10 load: {e}")
        print("Trying to download fresh copy...")
        train_dataset = torchvision.datasets.CIFAR10(root=data_dir, train=True, 
                                                     download=True, transform=transform)
        test_dataset = torchvision.datasets.CIFAR10(root=data_dir, train=False, 
                                                    download=True, transform=transform) 
    
    print("CIFAR-10 data successfully loaded.")
    return train_dataset, test_dataset

def extract_embeddings(dataset: torchvision.datasets.CIFAR10,
                       model_name: str = 'resnet18',
                       batch_size: int = 128, 
                       device: str = DEVICE) -> \
                       Tuple[np.ndarray, np.ndarray]:
    """
    Extract L2-normalized embeddings using a pretrained ResNet model.
    """
    
    print(f"Loading pretrained {model_name} model...")
    if model_name == 'resnet18':
        model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
    else:
        raise ValueError(f"Model {model_name} not supported.")
    print(f"Model {model_name} successfully loaded.")
        
    # Remove the classification layer to get the embeddings
    model.fc = nn.Identity() 
    model.to(device)
    model.eval()
    
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    
    all_embeddings = []
    all_labels = []
    
    with torch.no_grad():
        for images, labels in tqdm(dataloader, desc=f"Extracting {len(dataset)} embeddings on {device}"):
            images = images.to(device) 
            output = model(images)
            
            # L2-normalize embeddings
            norm = torch.linalg.norm(output, dim=1, keepdim=True)
            output_normalized = output / norm.clamp(min=1e-6)
            
            all_embeddings.append(output_normalized.cpu().numpy())
            all_labels.extend(labels.numpy())
    
    embeddings = np.concatenate(all_embeddings).astype('float32')
    labels = np.array(all_labels)
    
    return embeddings, labels

# --- FAISS Index Functions ---

def compute_ground_truth(database_embeddings: np.ndarray, query_embeddings: np.ndarray, k: int = 15) -> Tuple[np.ndarray, np.ndarray]:
    """
    Computes ground truth using Exact L2 search (as per assignment requirement).
    """
    D = database_embeddings.shape[1]
    # Use IndexFlatL2 for exact L2 distance search (assignment standard)
    index = faiss.IndexFlatL2(D) 
    index.add(database_embeddings)
    
    distances, indices = index.search(query_embeddings, k)
    return indices, distances

def build_lsh_index(embeddings: np.ndarray, nbits: int = 256) -> faiss.Index:
    """ LSH Indexing. """
    D = embeddings.shape[1]
    index = faiss.IndexLSH(D, nbits)
    index.add(embeddings)
    return index

def search_lsh(index: faiss.Index, queries: np.ndarray, k: int = 15) -> Tuple[np.ndarray, np.ndarray, float]:
    num_queries = queries.shape[0]
    start_time = time.time()
    distances, indices = index.search(queries, k)
    end_time = time.time()
    avg_time_ms = ((end_time - start_time) / num_queries) * 1000 
    return indices, distances, avg_time_ms

def build_hnsw_index(embeddings: np.ndarray, M: int = 32, efConstruction: int = 40) -> faiss.Index:
    """
    HNSW Indexing using L2 distance.
    """
    d = embeddings.shape[1]
    
    # Use IndexHNSWFlat with L2 metric (default)
    index = faiss.IndexHNSWFlat(d, M) 
    
    # Set the construction parameter
    index.hnsw.efConstruction = efConstruction
    
    # Add data to the index
    index.add(embeddings)
    return index

def search_hnsw(index: faiss.Index, queries: np.ndarray, k: int = 15, efSearch: int = 64) -> Tuple[np.ndarray, np.ndarray, float]:
    num_queries = queries.shape[0]
    # Set the search parameter
    index.hnsw.efSearch = efSearch 
    
    start_time = time.time()
    distances, indices = index.search(queries, k) 
    end_time = time.time()
    avg_time_ms = ((end_time - start_time) / num_queries) * 1000 
    return indices, distances, avg_time_ms

def calculate_recall(ground_truth_indices: np.ndarray, predicted_indices: np.ndarray, k: int) -> float:
    """
    Calculates Recall@k by comparing the top-k predicted indices to the top-k ground truth indices.
    """
    gt_k = ground_truth_indices[:, :k]
    pred_k = predicted_indices[:, :k]
    hits = 0
    num_queries = gt_k.shape[0]
    
    for i in range(num_queries):
        hits += np.sum(np.isin(pred_k[i], gt_k[i])) 
    
    total_neighbors = num_queries * k
    return hits / total_neighbors 

# --- Main Execution ---

if __name__ == '__main__':
    def main():
        print("="*80)
        print("ANN Assignment - LSH and HNSW Evaluation")
        print("="*80)
        
        # FIXED: Configuration parameters according to assignment
        config = {
            'model_name': 'resnet18',
            'batch_size': 128,  # Increased for efficiency
            'k_neighbors': 15,  # Maximum k for recall calculations
            'use_subset': True, 
            # FIXED: Using assignment-specified sizes
            'subset_size_train': 50000,  # Full training set
            'subset_size_test': 10000    # Full test set
        }
        
        # --- Step 1 & 2: Load Data and Extract Embeddings ---
        print("\n[Step 1 & 2] Starting Data Loading and Embedding Extraction...")
        try:
            train_dataset, test_dataset = load_cifar10_data()
            
            # FIXED: Subset creation with correct sizes
            if config['use_subset']:
                train_indices = np.random.choice(len(train_dataset), 
                                               min(config['subset_size_train'], len(train_dataset)), 
                                               replace=False)
                test_indices = np.random.choice(len(test_dataset), 
                                              min(config['subset_size_test'], len(test_dataset)), 
                                              replace=False)
                train_dataset = Subset(train_dataset, train_indices)
                test_dataset = Subset(test_dataset, test_indices)
                print(f"Using subset - Train: {len(train_dataset)}, Test: {len(test_dataset)}")
            
            train_embeddings, train_labels = extract_embeddings(train_dataset, config['model_name'], config['batch_size'], device=DEVICE)
            test_embeddings, test_labels = extract_embeddings(test_dataset, config['model_name'], config['batch_size'], device=DEVICE)
            print(f"Extraction complete. Train embeddings: {train_embeddings.shape}, Test embeddings: {test_embeddings.shape}")
        except Exception as e:
            print(f"FATAL ERROR during data/embedding stage: {e}")
            return
            
        # --- Step 3: Compute Ground Truth ---
        print("\n[Step 3] Computing ground truth (Exact L2 Search)...")
        try:
            gt_indices, gt_distances = compute_ground_truth(train_embeddings, test_embeddings, config['k_neighbors'])
            print(f"Ground truth shape: {gt_indices.shape}")
        except Exception as e:
            print(f"ERROR in ground truth computation: {e}")
            return
            
        all_results: List[Dict[str, Any]] = []
        
        # --- Step 4: Exact Search (Baseline) ---
        print("\n[Step 4] Exact Search (FAISS IndexFlatL2) Baseline...")
        try:
            D = train_embeddings.shape[1]
            exact_index = faiss.IndexFlatL2(D)
            exact_index.add(train_embeddings)
            
            start_time = time.time()
            distances, indices = exact_index.search(test_embeddings, config['k_neighbors'])
            avg_time = ((time.time() - start_time) / len(test_embeddings)) * 1000
            
            recall_5 = calculate_recall(gt_indices, indices, 5)
            recall_10 = calculate_recall(gt_indices, indices, 10)
            recall_15 = calculate_recall(gt_indices, indices, 15)
            
            exact_results = {
                'method': 'Exact_Search',
                'recall@5': recall_5,
                'recall@10': recall_10,
                'recall@15': recall_15,
                'avg_query_time_ms': avg_time,
                'build_time_s': 0.0
            }
            all_results.append(exact_results)
            print(f"  Recall@5: {recall_5:.4f}, Recall@10: {recall_10:.4f}, Recall@15: {recall_15:.4f}")
            print(f"  Avg query time: {avg_time:.4f}ms")
            
        except Exception as e:
            print(f"  ERROR in Exact Search: {e}")

        # --- Step 5: Test LSH ---
        print("\n[Step 5] Testing LSH (Locality-Sensitive Hashing)...")
        try:
            # FIXED: Testing all required nbits values
            lsh_nbits_values = [64, 128, 256, 512] 
            for nbits in lsh_nbits_values: 
                print(f"\n  LSH with nbits={nbits}:")
                start = time.time()
                lsh_index = build_lsh_index(train_embeddings, nbits=nbits)
                build_time = time.time() - start
                print(f"    Build time: {build_time:.4f}s")
                
                pred_indices, pred_distances, avg_time = search_lsh(lsh_index, test_embeddings, config['k_neighbors'])
                
                recall_5 = calculate_recall(gt_indices, pred_indices, 5)
                recall_10 = calculate_recall(gt_indices, pred_indices, 10)
                recall_15 = calculate_recall(gt_indices, pred_indices, 15)
                
                results = {
                    'method': f'LSH_{nbits}bits',
                    'recall@5': recall_5,
                    'recall@10': recall_10,
                    'recall@15': recall_15,
                    'avg_query_time_ms': avg_time,
                    'build_time_s': build_time
                }
                all_results.append(results)
                print(f"    Recall@5: {recall_5:.4f}, Recall@10: {recall_10:.4f}, Recall@15: {recall_15:.4f}")
                print(f"    Avg query time: {avg_time:.4f}ms")
                
        except Exception as e:
            print(f"  ERROR in LSH: {e}")
            
        # --- Step 6: Test HNSW ---
        print("\n[Step 6] Testing HNSW (Hierarchical Navigable Small World)...")
        try:
            # FIXED: Testing all required M values including 64
            hnsw_M_values = [8, 16, 32, 64] 
            hnsw_efSearch_values = [32, 64, 128, 256]
            efConstruction_const = 40 
            
            for M in hnsw_M_values: 
                print(f"\n  HNSW - Building index M={M}, efConstruction={efConstruction_const}:")
                start = time.time()
                hnsw_index = build_hnsw_index(train_embeddings, M=M, efConstruction=efConstruction_const)
                build_time = time.time() - start
                print(f"    Build time: {build_time:.4f}s")
                
                for efSearch in hnsw_efSearch_values: 
                    print(f"    HNSW - Searching M={M}, efSearch={efSearch}:")
                    
                    pred_indices, pred_distances, avg_time = search_hnsw(hnsw_index, test_embeddings, config['k_neighbors'], efSearch=efSearch)
                    
                    recall_5 = calculate_recall(gt_indices, pred_indices, 5)
                    recall_10 = calculate_recall(gt_indices, pred_indices, 10)
                    recall_15 = calculate_recall(gt_indices, pred_indices, 15)
                    
                    results = {
                        'method': f'HNSW_M{M}_ef{efSearch}',
                        'recall@5': recall_5,
                        'recall@10': recall_10,
                        'recall@15': recall_15,
                        'avg_query_time_ms': avg_time,
                        'build_time_s': build_time
                    }
                    all_results.append(results)
                    print(f"      Recall@5: {recall_5:.4f}, Recall@10: {recall_10:.4f}, Recall@15: {recall_15:.4f}")
                    print(f"      Avg query time: {avg_time:.4f}ms")

        except Exception as e:
            print(f"  ERROR in HNSW: {e}")

        # --- Step 7: Results Summary & Plot Generation ---
        print("\n" + "="*80)
        print("RESULTS SUMMARY")
        print("="*80)
        
        if len(all_results) > 0:
            df_results = pd.DataFrame(all_results)
            df_results_sorted = df_results.sort_values('avg_query_time_ms')
            
            print("\nAll Methods (sorted by query time):")
            print(df_results_sorted[['method', 'recall@5', 'recall@10', 'recall@15', 'avg_query_time_ms']].to_string(index=False))
            
            # FIXED: Save to single CSV file without duplicate headers
            df_results.to_csv('ann_results.csv', index=False)
            print("\nResults saved to ann_results.csv")
            
            # Plot for each recall value (5, 10, 15)
            for recall_k in [5, 10, 15]:
                plt.figure(figsize=(12, 7))
                
                # Plot Exact Search
                exact_data = df_results[df_results['method'] == 'Exact_Search']
                if len(exact_data) > 0:
                    plt.scatter(exact_data['avg_query_time_ms'], 
                               exact_data[f'recall@{recall_k}'],
                               label='Exact Search', s=200, alpha=0.8, marker='*', c='red', edgecolors='black')
                
                # Plot LSH
                lsh_data = df_results[df_results['method'].str.contains('LSH')]
                if len(lsh_data) > 0:
                    plt.scatter(lsh_data['avg_query_time_ms'], 
                               lsh_data[f'recall@{recall_k}'],
                               label='LSH', s=100, alpha=0.7, marker='s', c='blue')
                    # Label LSH points with nbits
                    for _, row in lsh_data.iterrows():
                        nbits = row['method'].split('_')[1].replace('bits', '')
                        plt.annotate(nbits, (row['avg_query_time_ms'], row[f'recall@{recall_k}']),
                                   textcoords="offset points", xytext=(0,10), ha='center', fontsize=8)
                
                # Plot HNSW with different colors for different M values
                hnsw_data = df_results[df_results['method'].str.contains('HNSW')]
                if len(hnsw_data) > 0:
                    M_colors = {8: 'green', 16: 'orange', 32: 'purple', 64: 'brown'}
                    for M_val in [8, 16, 32, 64]:
                        M_subset = hnsw_data[hnsw_data['method'].str.contains(f'M{M_val}_')]
                        if len(M_subset) > 0:
                            plt.scatter(M_subset['avg_query_time_ms'], 
                                       M_subset[f'recall@{recall_k}'],
                                       label=f'HNSW (M={M_val})', s=100, alpha=0.7, 
                                       marker='o', c=M_colors.get(M_val, 'gray'))
                            # Label with efSearch
                            for _, row in M_subset.iterrows():
                                ef = row['method'].split('_ef')[1]
                                plt.annotate(f'ef{ef}', (row['avg_query_time_ms'], row[f'recall@{recall_k}']),
                                           textcoords="offset points", xytext=(5,5), ha='left', fontsize=7)
                
                plt.xlabel('Average Query Time (ms)', fontsize=12)
                plt.ylabel(f'Recall@{recall_k}', fontsize=12)
                plt.title(f'Recall@{recall_k} vs Query Time Trade-off', fontsize=14)
                plt.legend(fontsize=10)
                plt.grid(True, alpha=0.3)
                plt.tight_layout()
                filename = f'recall@{recall_k}_vs_time.png'
                plt.savefig(filename, dpi=150)
                plt.close()
                print(f"Generated plot: {filename}")

        else:
            print("\nNo results to display. Check for errors above.")
            
        print("\n" + "="*80)
        print("Evaluation complete!")
        print("="*80)
    
    main()