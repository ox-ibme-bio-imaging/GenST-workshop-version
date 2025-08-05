import torch
import numpy as np
from scipy.stats import spearmanr

def spearman_rank_correlation(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """
    Computes the Spearman rank correlation for each sample (row) in x and y.
    
    Parameters:
        x (torch.Tensor): Tensor of shape (N, L)
        y (torch.Tensor): Tensor of shape (N, L)
    
    Returns:
        torch.Tensor: A tensor of shape (N,) containing the Spearman rank correlation 
                      for each sample. If a correlation is NaN (e.g., due to constant inputs),
                      its value is replaced with 0.
    """
    # Ensure inputs are in floating point.
    x = x.float()
    y = y.float()
    
    # Compute the ranks: double argsort over dimension 1.
    # For each row, argsort(x) returns the indices that would sort the row.
    # Applying argsort again gives the rank.
    x_rank = torch.argsort(torch.argsort(x, dim=1), dim=1).float()
    y_rank = torch.argsort(torch.argsort(y, dim=1), dim=1).float()
    
    # Center the rank vectors by subtracting the mean of each row.
    x_mean = x_rank.mean(dim=1, keepdim=True)
    y_mean = y_rank.mean(dim=1, keepdim=True)
    x_centered = x_rank - x_mean
    y_centered = y_rank - y_mean
    
    # Compute the covariance (numerator) and standard deviations (denominator) for each sample.
    covariance = (x_centered * y_centered).sum(dim=1)
    std_x = torch.sqrt((x_centered ** 2).sum(dim=1))
    std_y = torch.sqrt((y_centered ** 2).sum(dim=1))
    
    # Calculate Pearson correlation on the ranks (i.e. Spearman correlation)
    corr = covariance / (std_x * std_y)
    
    # Replace any NaN values (which can occur if an input has zero variance)
    corr[torch.isnan(corr)] = 0.0 # torch.Size([128])
    return corr.mean()


def pearson_correlation(x, y):
    """
    Compute Pearson correlation for 1D torch tensors.
    
    Args:
        x (torch.Tensor): 1D tensor of values.
        y (torch.Tensor): 1D tensor of values.
        
    Returns:
        float: Pearson correlation coefficient.
    """
    x_mean = torch.mean(x)
    y_mean = torch.mean(y)
    numerator = torch.sum((x - x_mean) * (y - y_mean))
    denominator = torch.sqrt(torch.sum((x - x_mean)**2) * torch.sum((y - y_mean)**2))
    return (numerator / denominator).item() if denominator != 0 else 0.0

def compute_topk_recall(pred, target, k):
    """
    Computes the top-k recall for a single sample.

    For a given sample, the top k indices (by expression) are selected from the
    ground truth (target), and likewise from the prediction. Recall is defined
    as the fraction of indices in the ground truth top-k that are found in the
    prediction's top-k.

    Args:
        pred (torch.Tensor): 1D tensor for predicted expression.
        target (torch.Tensor): 1D tensor for true expression.
        k (int): Number of top elements to use.
        
    Returns:
        float: The fraction of top-k genes in the target that are also in pred.
    """
    pred_topk = torch.argsort(pred, descending=True)[:k]
    target_topk = torch.argsort(target, descending=True)[:k]
    intersection = set(pred_topk.tolist()) & set(target_topk.tolist())
    return len(intersection) / float(k)

def compute_top50_spearman(x_tensor, y_tensor):
    """
    Computes the Spearman rank correlation for each sample on the top 50 genes.

    For every sample (row) in the tensors, the top 50 genes are selected from the
    ground truth (y_tensor). Then, Spearman correlation is computed between the
    predicted and ground truth values (subset to these indices). Finally, the
    function returns the average Spearman correlation over all samples.
    
    Args:
        x_tensor (torch.Tensor): Predicted expression (N x D).
        y_tensor (torch.Tensor): Ground truth expression (N x D).
        
    Returns:
        float: Average Spearman rank correlation (using top-50 from ground truth) over samples.
    """
    spearman_values = []
    # Convert to numpy arrays for convenience.
    x_np = x_tensor.numpy()
    y_np = y_tensor.numpy()
    N = x_np.shape[0]
    for i in range(N):
        # Determine the top 50 indices from the ground truth for this sample.
        target = y_np[i]
        pred = x_np[i]
        top50_idx = np.argsort(-target)[:50]
        # Subset predictions and target.
        pred_top50 = pred[top50_idx]
        target_top50 = target[top50_idx]
        # If there's no variance in either, skip (or assign NaN).
        if len(np.unique(pred_top50)) == 1 or len(np.unique(target_top50)) == 1:
            continue
        else:
            r, _ = spearmanr(pred_top50, target_top50)
            spearman_values.append(r)
    # Return the average; if no sample is valid, return NaN.
    return np.mean(spearman_values) if len(spearman_values) > 0 else float('nan')

def compute_metrics(x_tensor, y_tensor, topk_list=[50, 200, 1000], return_topk_spearman=False):
    """
    Compute evaluation metrics between two tensors.

    Args:
        x_tensor (torch.Tensor): Predicted expression tensor (N x D).
        y_tensor (torch.Tensor): Ground truth expression tensor (N x D).
        topk_list (list of int): List of top-k thresholds (e.g. [50, 200, 1000]).
        return_topk_spearman (bool): If True, also compute and return a list of average Spearman
                                     correlations for each top-k in topk_list. (Default: False)
        
    Returns:
        If return_topk_spearman is False, returns a tuple:
            (l1, pearson, topk_recalls, top50_spearman)
        If True, returns a tuple:
            (l1, pearson, topk_recalls, top50_spearman, topk_spearman)
    """
    # 1. Compute L1 Loss.
    l1 = torch.mean(torch.abs(x_tensor - y_tensor)).item()
    
    # 2. Compute Pearson correlation over flattened tensors.
    flatten_x = x_tensor.flatten()
    flatten_y = y_tensor.flatten()
    pearson = pearson_correlation(flatten_x, flatten_y)
    
    # 3. Compute Top-k recall for each threshold in topk_list.
    topk_recalls = []
    N = x_tensor.size(0)
    for k in topk_list:
        recalls = []
        for i in range(N):
            recall = compute_topk_recall(x_tensor[i], y_tensor[i], k)
            recalls.append(recall)
        topk_recalls.append(np.mean(recalls))
    
    # 4. Compute Top-50 Spearman.
    top50_spearman = compute_top50_spearman(x_tensor, y_tensor)
    
    if return_topk_spearman:
        # 5. Compute Top-k Spearman for each threshold in topk_list.
        def compute_average_spearman_for_k(k, x_tensor, y_tensor):
            # Convert to numpy arrays (ensuring CPU tensors).
            x_np = x_tensor.cpu().numpy()
            y_np = y_tensor.cpu().numpy()
            spearman_vals = []
            for i in range(x_np.shape[0]):
                target = y_np[i]
                pred = x_np[i]
                # Determine the indices of the top-k genes based on the target.
                topk_idx = np.argsort(-target)[:k]
                pred_topk = pred[topk_idx]
                target_topk = target[topk_idx]
                # Only compute Spearman if both vectors have variance.
                if len(np.unique(pred_topk)) == 1 or len(np.unique(target_topk)) == 1:
                    continue
                r, _ = spearmanr(pred_topk, target_topk)
                spearman_vals.append(r)
            return np.mean(spearman_vals) if len(spearman_vals) > 0 else float('nan')
        
        topk_spearman = []
        for k in topk_list:
            avg_sp = compute_average_spearman_for_k(k, x_tensor, y_tensor)
            topk_spearman.append(avg_sp)
        return l1, pearson, topk_recalls, top50_spearman, topk_spearman
    else:
        return l1, pearson, topk_recalls, top50_spearman