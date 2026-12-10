import os
import sys
import torch
import numpy as np
import matplotlib.pyplot as plt
import scipy.stats as stats
from scipy.spatial import cKDTree
import freud
from torch_geometric.data import Data

from egnn_attentional import AttentionalEGNNModel

# Constants
SIGMA = 2.0
R_SMOOTH = 4 * SIGMA
R_CUT_GRAPH = 4.0
F_ACT = 1.0

def extract_two_frames_80k(dump_file, idx1=0, idx2=5):
    f1, f2, box = None, None, None
    with open(dump_file, 'r') as fh:
        frame_idx = -1
        parsing_atoms = False
        num_atoms = 0
        
        while True:
            line = fh.readline()
            if not line: break
            
            tok = line.strip()
            if tok == "ITEM: TIMESTEP":
                frame_idx += 1
                ts = int(fh.readline().strip())
                if frame_idx > max(idx1, idx2): break
            elif tok == "ITEM: NUMBER OF ATOMS":
                num_atoms = int(fh.readline().strip())
            elif tok.startswith("ITEM: BOX BOUNDS"):
                xlo, xhi = map(float, fh.readline().split()[:2])
                ylo, yhi = map(float, fh.readline().split()[:2])
                _ = fh.readline() # z
                if box is None:
                    box = (xlo, xhi, ylo, yhi)
            elif tok.startswith("ITEM: ATOMS"):
                if frame_idx == idx1 or frame_idx == idx2:
                    ids = np.empty(num_atoms, dtype=np.int32)
                    pos = np.empty((num_atoms, 2), dtype=np.float64)
                    vec = np.empty((num_atoms, 2), dtype=np.float32)
                    feat = np.empty((num_atoms, 3), dtype=np.float32)
                    
                    for k in range(num_atoms):
                        parts = fh.readline().split()
                        ids[k] = int(parts[0])
                        pos[k, 0] = float(parts[2])
                        pos[k, 1] = float(parts[3])
                        vec[k, 0] = float(parts[4])
                        vec[k, 1] = float(parts[5])
                        feat[k, 0] = float(parts[6])
                        feat[k, 1] = float(parts[7])
                        feat[k, 2] = float(parts[8])
                        
                    order = np.argsort(ids)
                    frame_data = {'ts': ts, 'pos': pos[order], 'vec': vec[order], 'feat': feat[order]}
                    
                    if frame_idx == idx1: f1 = frame_data
                    if frame_idx == idx2: f2 = frame_data
                else:
                    # Skip atom lines
                    for _ in range(num_atoms): fh.readline()
    return f1, f2, box

def extract_two_frames_1k(dump_file, idx1=0, idx2=1000):
    f1, f2, box = None, None, None
    with open(dump_file, 'r') as fh:
        frame_idx = -1
        num_atoms = 0
        
        while True:
            line = fh.readline()
            if not line: break
            
            tok = line.strip()
            if tok == "ITEM: TIMESTEP":
                frame_idx += 1
                ts = int(fh.readline().strip())
                if frame_idx > max(idx1, idx2): break
            elif tok == "ITEM: NUMBER OF ATOMS":
                num_atoms = int(fh.readline().strip())
            elif tok.startswith("ITEM: BOX BOUNDS"):
                xlo, xhi = map(float, fh.readline().split()[:2])
                ylo, yhi = map(float, fh.readline().split()[:2])
                _ = fh.readline() # z
                if box is None:
                    box = (xlo, xhi, ylo, yhi)
            elif tok.startswith("ITEM: ATOMS"):
                if frame_idx == idx1 or frame_idx == idx2:
                    ids = np.empty(num_atoms, dtype=np.int32)
                    pos = np.empty((num_atoms, 2), dtype=np.float64)
                    vec = np.empty((num_atoms, 2), dtype=np.float32)
                    
                    for k in range(num_atoms):
                        parts = fh.readline().split()
                        ids[k] = int(parts[0])
                        pos[k, 0] = float(parts[2])
                        pos[k, 1] = float(parts[3])
                        # vx vy for 1K are at index 8 and 9
                        vec[k, 0] = float(parts[8])
                        vec[k, 1] = float(parts[9])
                        
                    order = np.argsort(ids)
                    frame_data = {'ts': ts, 'pos': pos[order], 'vec': vec[order]}
                    
                    if frame_idx == idx1: f1 = frame_data
                    if frame_idx == idx2: f2 = frame_data
                else:
                    for _ in range(num_atoms): fh.readline()
    return f1, f2, box

def spatial_gaussian_smooth(pos, values, sigma, r_cut):
    tree = cKDTree(pos)
    D = tree.sparse_distance_matrix(tree, max_distance=r_cut, output_type="coo_matrix")
    W = D.copy()
    W.data = np.exp(-0.5 * (W.data / sigma) ** 2)
    W_csr = W.tocsr()
    row_sum = np.asarray(W_csr.sum(axis=1)).ravel()
    smoothed = W_csr.dot(values) / row_sum
    return smoothed.astype(np.float32)

def compute_gt(f_now, f_future, box):
    Lx = box[1] - box[0]
    Ly = box[3] - box[2]
    
    delta = f_future['pos'] - f_now['pos']
    delta[:, 0] -= Lx * np.round(delta[:, 0] / Lx)
    delta[:, 1] -= Ly * np.round(delta[:, 1] / Ly)
    sq_disp = (delta ** 2).sum(axis=1)
    
    gt_smoothed = spatial_gaussian_smooth(f_now['pos'], sq_disp, SIGMA, R_SMOOTH)
    y_gt = np.log(gt_smoothed + 1e-8)
    return y_gt

def eval_80k(device):
    print("Evaluating 80K...")
    dump_file = 'trajectory_80k.dump'
    if not os.path.exists(dump_file):
        dump_file = 'trajectory_80k_v2.dump' # fallback
    
    model_path = 'egnn_attentional_model_80k.pth'
    if not os.path.exists(model_path):
        model_path = 'egnn_attentional_model_80k_v2.pth' # fallback

    f1, f2, box = extract_two_frames_80k(dump_file, 0, 5)
    y_gt = compute_gt(f1, f2, box)
    
    model = AttentionalEGNNModel(
        scalar_in_dim=3, vector_dim=2, hidden_dim=64, edge_dim=32, num_layers=4, heads=4
    ).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
    model.eval()
    
    x_feat = torch.tensor(f1['feat'], dtype=torch.float)
    x_feat = (x_feat - x_feat.mean(dim=0, keepdim=True)) / (x_feat.std(dim=0, keepdim=True) + 1e-8)
    
    pos = torch.tensor(f1['pos'], dtype=torch.float)
    vec = torch.tensor(f1['vec'], dtype=torch.float)
    
    tree = cKDTree(pos.numpy())
    pairs = tree.query_pairs(r=R_CUT_GRAPH, output_type='ndarray')
    edges_ij = pairs.T
    edges_ji = np.vstack([edges_ij[1], edges_ij[0]])
    edge_index = torch.tensor(np.hstack([edges_ij, edges_ji]), dtype=torch.long)
    
    data = Data(x=x_feat, pos=pos, vec=vec, edge_index=edge_index).to(device)
    
    with torch.no_grad():
        y_pred = model(data).cpu().numpy().flatten()
        
    return y_gt, y_pred

def eval_1k(device):
    print("Evaluating 1K...")
    dump_file = 'mips_2025.1K.dump.2.0'
    model_path = 'egnn_universal_model.pth'
    
    f1, f2, box = extract_two_frames_1k(dump_file, 0, 1000)
    y_gt = compute_gt(f1, f2, box)
    
    Lx = box[1] - box[0]
    Ly = box[3] - box[2]
    freud_box = freud.Box.from_box([Lx, Ly, 0])
    
    pos = f1['pos']
    N = len(pos)
    pos_3d = np.zeros((N, 3))
    pos_3d[:, :2] = pos
    
    vor = freud.locality.Voronoi()
    vor.compute((freud_box, pos_3d))
    A_Vor = vor.volumes
    
    hex_order = freud.order.Hexatic(k=6)
    hex_order.compute((freud_box, pos_3d))
    q_6_complex = hex_order.particle_order
    
    x_feat_np = np.zeros((N, 4), dtype=np.float32)
    x_feat_np[:, 0] = A_Vor
    x_feat_np[:, 1] = q_6_complex.real
    x_feat_np[:, 2] = q_6_complex.imag
    x_feat_np[:, 3] = F_ACT
    
    for col in range(3):
        x_feat_np[:, col] = (x_feat_np[:, col] - x_feat_np[:, col].mean()) / (x_feat_np[:, col].std() + 1e-8)
        
    x_feat = torch.tensor(x_feat_np, dtype=torch.float)
    
    pos_t = torch.tensor(pos, dtype=torch.float)
    vec_t = torch.tensor(f1['vec'], dtype=torch.float)
    
    tree = cKDTree(pos)
    pairs = tree.query_pairs(r=R_CUT_GRAPH, output_type='ndarray')
    edges_ij = pairs.T
    edges_ji = np.vstack([edges_ij[1], edges_ij[0]])
    edge_index = torch.tensor(np.hstack([edges_ij, edges_ji]), dtype=torch.long)
    
    data = Data(x=x_feat, pos=pos_t, vec=vec_t, edge_index=edge_index).to(device)
    
    model = AttentionalEGNNModel(
        scalar_in_dim=4, vector_dim=2, hidden_dim=64, edge_dim=32, num_layers=4, heads=4
    ).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
    model.eval()
    
    with torch.no_grad():
        y_pred = model(data).cpu().numpy().flatten()
        
    return y_gt, y_pred

def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # 80K Evaluation
    y_gt_80k, y_pred_80k = eval_80k(device)
    R_80k, p_80k = stats.pearsonr(y_gt_80k, y_pred_80k)
    r2_80k = R_80k**2
    mse_80k = np.mean((y_gt_80k - y_pred_80k)**2)
    
    # 1K Evaluation
    y_gt_1k, y_pred_1k = eval_1k(device)
    R_1k, p_1k = stats.pearsonr(y_gt_1k, y_pred_1k)
    r2_1k = R_1k**2
    mse_1k = np.mean((y_gt_1k - y_pred_1k)**2)
    
    # Text Output
    summary = (
        "Statistical Pearson Correlation Comparison: 1K vs 80K Systems\n"
        "============================================================\n"
        "| Metric          | N=1,000 (1K) | N=80,000 (80K) |\n"
        "|-----------------|--------------|----------------|\n"
        f"| Pearson R       | {R_1k:12.4f} | {R_80k:14.4f} |\n"
        f"| p-value         | {p_1k:12.4e} | {p_80k:14.4e} |\n"
        f"| R^2             | {r2_1k:12.4f} | {r2_80k:14.4f} |\n"
        f"| MSE             | {mse_1k:12.4f} | {mse_80k:14.4f} |\n"
    )
    
    print(summary)
    with open('pearson_comparison_summary.txt', 'w') as f:
        f.write(summary)
        
    # Visualization
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    # Left: 1K System
    ax1 = axes[0]
    ax1.scatter(y_gt_1k, y_pred_1k, alpha=0.6, s=20, color='royalblue')
    
    m_1k, b_1k = np.polyfit(y_gt_1k, y_pred_1k, 1)
    x_fit_1k = np.linspace(min(y_gt_1k), max(y_gt_1k), 100)
    ax1.plot(x_fit_1k, m_1k * x_fit_1k + b_1k, color='black', linewidth=2)
    
    min_val_1k = min(min(y_gt_1k), min(y_pred_1k))
    max_val_1k = max(max(y_gt_1k), max(y_pred_1k))
    ax1.plot([min_val_1k, max_val_1k], [min_val_1k, max_val_1k], linestyle='--', color='gray', zorder=0)
    
    textstr_1k = '\n'.join((
        r'$N = 1,000$',
        r'$R = %.4f$' % (R_1k, ),
        r'$p < 10^{-5}$'
    ))
    props = dict(boxstyle='round', facecolor='white', alpha=0.8)
    ax1.text(0.05, 0.95, textstr_1k, transform=ax1.transAxes, fontsize=12,
             verticalalignment='top', bbox=props)
             
    ax1.set_xlabel('Ground Truth Log-Propensity')
    ax1.set_ylabel('Predicted Log-Propensity')
    ax1.set_title('1K System Correlation (Finite-Size Regimes)')
    ax1.spines['top'].set_visible(False)
    ax1.spines['right'].set_visible(False)
    
    # Right: 80K System
    ax2 = axes[1]
    
    # Subsample 80k for plotting if > 10000
    if len(y_gt_80k) > 10000:
        idx = np.random.choice(len(y_gt_80k), 10000, replace=False)
        plot_gt = y_gt_80k[idx]
        plot_pred = y_pred_80k[idx]
    else:
        plot_gt = y_gt_80k
        plot_pred = y_pred_80k
        
    ax2.scatter(plot_gt, plot_pred, alpha=0.6, s=20, color='darkorange')
    
    m_80k, b_80k = np.polyfit(y_gt_80k, y_pred_80k, 1)
    x_fit_80k = np.linspace(min(y_gt_80k), max(y_gt_80k), 100)
    ax2.plot(x_fit_80k, m_80k * x_fit_80k + b_80k, color='black', linewidth=2)
    
    min_val_80k = min(min(y_gt_80k), min(y_pred_80k))
    max_val_80k = max(max(y_gt_80k), max(y_pred_80k))
    ax2.plot([min_val_80k, max_val_80k], [min_val_80k, max_val_80k], linestyle='--', color='gray', zorder=0)
    
    textstr_80k = '\n'.join((
        r'$N = 80,000$',
        r'$R = %.4f$' % (R_80k, ),
        r'$p < 10^{-5}$'
    ))
    ax2.text(0.05, 0.95, textstr_80k, transform=ax2.transAxes, fontsize=12,
             verticalalignment='top', bbox=props)
             
    ax2.set_xlabel('Ground Truth Log-Propensity')
    ax2.set_ylabel('Predicted Log-Propensity')
    ax2.set_title('80K System Correlation (Ensemble Baseline)')
    ax2.spines['top'].set_visible(False)
    ax2.spines['right'].set_visible(False)
    
    plt.tight_layout()
    plt.savefig('pearson_r_1k_vs_80k.png', dpi=300, bbox_inches='tight')
    print("Saved plot to pearson_r_1k_vs_80k.png")

if __name__ == '__main__':
    main()
