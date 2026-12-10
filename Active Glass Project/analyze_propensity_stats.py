import os
import numpy as np
import torch
import matplotlib.pyplot as plt
from scipy.spatial import cKDTree
from scipy.stats import gaussian_kde
from egnn_attentional import AttentionalEGNNModel
from torch_geometric.data import Data

# Attempt to import extract_all_frames and spatial_gaussian_smooth
# from the existing evaluation script. We will redefine them if they fail.
def extract_all_frames(dump_file):
    frames = []
    with open(dump_file, 'r') as fh:
        lines = fh.readlines()
        
    i = 0
    box = None
    while i < len(lines):
        tok = lines[i].strip()
        if tok == "ITEM: TIMESTEP":
            ts = int(lines[i + 1].strip())
            i += 2
        elif tok == "ITEM: NUMBER OF ATOMS":
            num_atoms = int(lines[i + 1].strip())
            i += 2
        elif tok.startswith("ITEM: BOX BOUNDS"):
            xlo, xhi = map(float, lines[i + 1].split()[:2])
            ylo, yhi = map(float, lines[i + 2].split()[:2])
            if box is None:
                box = (xlo, xhi, ylo, yhi)
            i += 4
        elif tok.startswith("ITEM: ATOMS"):
            i += 1
            ids = np.empty(num_atoms, dtype=np.int32)
            pos = np.empty((num_atoms, 2), dtype=np.float64)
            vec = np.empty((num_atoms, 2), dtype=np.float32)
            feat = np.empty((num_atoms, 3), dtype=np.float32)
            
            for k in range(num_atoms):
                parts = lines[i].split()
                ids[k] = int(parts[0])
                pos[k, 0] = float(parts[2])
                pos[k, 1] = float(parts[3])
                vec[k, 0] = float(parts[4])
                vec[k, 1] = float(parts[5])
                feat[k, 0] = float(parts[6])
                feat[k, 1] = float(parts[7])
                feat[k, 2] = float(parts[8])
                i += 1
                
            # Sort by id
            order = np.argsort(ids)
            frames.append({
                'ts': ts,
                'pos': pos[order],
                'vec': vec[order],
                'feat': feat[order]
            })
        else:
            i += 1
            
    return frames, box

def spatial_gaussian_smooth(pos, values, sigma, r_cut):
    tree = cKDTree(pos)
    D = tree.sparse_distance_matrix(tree, max_distance=r_cut, output_type="coo_matrix")
    W = D.copy()
    W.data = np.exp(-0.5 * (W.data / sigma) ** 2)
    W_csr = W.tocsr()
    row_sum = np.asarray(W_csr.sum(axis=1)).ravel()
    smoothed = W_csr.dot(values) / row_sum
    return smoothed.astype(np.float32)

def main():
    # Use V1 or V2 files
    # We will prioritize V2 if it exists
    if os.path.exists('trajectory_80k_v2.dump'):
        dump_file = 'trajectory_80k_v2.dump'
        model_path = 'egnn_attentional_model_80k_v2.pth'
    elif os.path.exists('trajectory_80k.dump'):
        dump_file = 'trajectory_80k.dump'
        model_path = 'egnn_attentional_model_80k.pth'
    else:
        raise FileNotFoundError("Could not find V1 or V2 trajectory_80k.dump files.")
        
    print(f"Using Data: {dump_file} and Model: {model_path}")
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    frames, box = extract_all_frames(dump_file)
    
    WINDOW = 5 # 50,000 steps
    SIGMA = 2.0
    R_SMOOTH = 4 * SIGMA
    Lx = box[1] - box[0]
    Ly = box[3] - box[2]
    
    # Extract first available window for GT
    f_now = frames[0]
    f_future = frames[WINDOW]
    
    delta = f_future['pos'] - f_now['pos']
    delta[:, 0] -= Lx * np.round(delta[:, 0] / Lx)
    delta[:, 1] -= Ly * np.round(delta[:, 1] / Ly)
    sq_disp = (delta ** 2).sum(axis=1)
    
    gt_smoothed = spatial_gaussian_smooth(f_now['pos'], sq_disp, SIGMA, R_SMOOTH)
    # Log-transformed, spatially smoothed target: log(chi_i + epsilon)
    y_gt = np.log(gt_smoothed + 1e-8)
    
    # Run Inference
    model = AttentionalEGNNModel(
        scalar_in_dim=3, vector_dim=2, hidden_dim=64, edge_dim=32, num_layers=4, heads=4
    ).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
    model.eval()
    
    # Standardize features
    pos = torch.tensor(f_now['pos'], dtype=torch.float)
    vec = torch.tensor(f_now['vec'], dtype=torch.float)
    x_feat = torch.tensor(f_now['feat'], dtype=torch.float)
    x_feat = (x_feat - x_feat.mean(dim=0, keepdim=True)) / (x_feat.std(dim=0, keepdim=True) + 1e-8)
    
    tree = cKDTree(pos.numpy())
    pairs = tree.query_pairs(r=4.0, output_type='ndarray')
    edges_ij = pairs.T
    edges_ji = np.vstack([edges_ij[1], edges_ij[0]])
    edge_index = torch.tensor(np.hstack([edges_ij, edges_ji]), dtype=torch.long)
    
    data = Data(x=x_feat, pos=pos, vec=vec, edge_index=edge_index).to(device)
    
    with torch.no_grad():
        y_pred = model(data).cpu().numpy().flatten()
        
    # Statistical Calculation
    mu_gt = np.mean(y_gt)
    var_gt = np.var(y_gt)
    
    mu_pred = np.mean(y_pred)
    var_pred = np.var(y_pred)
    
    diff_mu = ((mu_pred - mu_gt) / abs(mu_gt)) * 100
    diff_var = ((var_pred - var_gt) / var_gt) * 100
    
    # Text Summary Output
    summary_text = (
        f"Statistical Analysis: Ground Truth vs. EGNN Prediction\n"
        f"======================================================\n"
        f"Ground Truth Mean (mu)      : {mu_gt:.6f}\n"
        f"EGNN Predicted Mean (mu)    : {mu_pred:.6f}\n"
        f"Percentage Difference (Mean): {diff_mu:+.2f}%\n\n"
        f"Ground Truth Variance (sigma^2)      : {var_gt:.6f}\n"
        f"EGNN Predicted Variance (sigma^2)    : {var_pred:.6f}\n"
        f"Percentage Difference (Variance)     : {diff_var:+.2f}%\n"
    )
    
    with open('propensity_stats_summary.txt', 'w') as f:
        f.write(summary_text)
        
    print(summary_text)
    
    # Visualization (KDE Plot)
    plt.figure(figsize=(10, 6))
    
    kde_gt = gaussian_kde(y_gt)
    kde_pred = gaussian_kde(y_pred)
    
    x_vals = np.linspace(min(np.min(y_gt), np.min(y_pred)) - 1.0, 
                         max(np.max(y_gt), np.max(y_pred)) + 1.0, 1000)
                         
    density_gt = kde_gt(x_vals)
    density_pred = kde_pred(x_vals)
    
    # Ground truth in standard blue
    plt.plot(x_vals, density_gt, color='#1f77b4', linewidth=2, label='Ground Truth')
    plt.fill_between(x_vals, density_gt, color='#1f77b4', alpha=0.3)
    
    # Prediction in vibrant orange
    plt.plot(x_vals, density_pred, color='#ff7f0e', linewidth=2, label='EGNN Prediction')
    plt.fill_between(x_vals, density_pred, color='#ff7f0e', alpha=0.3)
    
    # Vertical dashed lines for exact mean
    plt.axvline(mu_gt, color='#1f77b4', linestyle='--', linewidth=2)
    plt.axvline(mu_pred, color='#ff7f0e', linestyle='--', linewidth=2)
    
    # Formatting
    plt.title('Distribution of Ground Truth vs. Predicted Propensity', fontsize=16)
    plt.xlabel(r'$\log(\mathcal{P}_i)$ over $\Delta t = 50,000$ steps', fontsize=14)
    plt.ylabel('Density', fontsize=14)
    plt.legend(loc='upper right', fontsize=12)
    
    # Remove top and right spines
    ax = plt.gca()
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    
    plt.tight_layout()
    plt.savefig('propensity_variance_comparison.png', dpi=300)
    print("Saved plot to propensity_variance_comparison.png")

if __name__ == "__main__":
    main()
