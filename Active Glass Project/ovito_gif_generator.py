import os
import torch
import numpy as np
import matplotlib.pyplot as plt
import imageio.v2 as imageio
from scipy.spatial import cKDTree
from torch_geometric.data import Data

from egnn_attentional import AttentionalEGNNModel
from prepare_80k_labels import parse_two_frames, SIGMA, R_SMOOTH, spatial_gaussian_smooth

DUMP_V1 = 'trajectory_80k.dump'
DUMP_V2 = 'trajectory_80k_v2.dump'
MODEL_PATH = 'egnn_universal_model.pth'

def get_frame_data(dump_file, target_t0, f_act):
    pos0, pos50, box = parse_two_frames(dump_file, target_t0, target_t0 + 50000)
    if len(pos0) == 0:
        return None
        
    Lx = box[1] - box[0]
    Ly = box[3] - box[2]
    
    N = len(pos0)
    vec = torch.zeros((N, 2), dtype=torch.float)
    x_feat = torch.zeros((N, 4), dtype=torch.float)
    
    with open(dump_file, 'r') as fh:
        lines = fh.readlines()
        
    i = 0
    while i < len(lines):
        if lines[i].strip() == "ITEM: TIMESTEP":
            ts = int(lines[i+1].strip())
            if ts == target_t0:
                num_atoms = int(lines[i+3].strip())
                i += 9
                for _ in range(num_atoms):
                    parts = lines[i].split()
                    idx = int(parts[0]) - 1
                    vec[idx, 0] = float(parts[4])
                    vec[idx, 1] = float(parts[5])
                    x_feat[idx, 0] = float(parts[6])
                    x_feat[idx, 1] = float(parts[7])
                    x_feat[idx, 2] = float(parts[8])
                    x_feat[idx, 3] = f_act
                    i += 1
                break
            else:
                i += 1
        else:
            i += 1
            
    for col in range(3):
        x_feat[:, col] = (x_feat[:, col] - x_feat[:, col].mean()) / (x_feat[:, col].std() + 1e-8)
        
    delta = pos50 - pos0
    delta[:, 0] -= Lx * np.round(delta[:, 0] / Lx)
    delta[:, 1] -= Ly * np.round(delta[:, 1] / Ly)
    sq_disp = (delta ** 2).sum(axis=1)
    
    gt_smoothed = spatial_gaussian_smooth(pos0, sq_disp, SIGMA, R_SMOOTH)
    gt_log = np.log(gt_smoothed + 1e-8)
    
    pos = torch.tensor(pos0, dtype=torch.float)
    tree = cKDTree(pos.numpy())
    pairs = tree.query_pairs(r=4.0, output_type='ndarray')
    edges_ij = pairs.T
    edges_ji = np.vstack([edges_ij[1], edges_ij[0]])
    edge_index = torch.tensor(np.hstack([edges_ij, edges_ji]), dtype=torch.long)
    
    data = Data(x=x_feat, pos=pos, vec=vec, edge_index=edge_index)
    return data, gt_log, pos0, box

def create_ovito_gif(dump_file, f_act, out_gif_name, model, device):
    print(f"Starting pipeline for {out_gif_name} (F_act={f_act})...")
    time_steps = list(range(70000, 470001, 50000))
    
    frame_data_list = []
    
    # Pass 1: Inference & Data Collection
    print("  Collecting data and running inference...")
    for t in time_steps:
        print(f"    Evaluating T={t}...")
        res = get_frame_data(dump_file, t, f_act)
        if res:
            data, gt_log, pos0, box = res
            data = data.to(device)
            with torch.no_grad():
                pred_log = model(data).cpu().numpy().flatten()
            frame_data_list.append((t, pos0, gt_log, pred_log, box))
            
    if not frame_data_list:
        print("  No frames extracted!")
        return
        
    # Find Global Min/Max
    all_gt = np.concatenate([item[2] for item in frame_data_list])
    all_pred = np.concatenate([item[3] for item in frame_data_list])
    vmin = min(np.percentile(all_gt, 5), np.percentile(all_pred, 5))
    vmax = max(np.percentile(all_gt, 95), np.percentile(all_pred, 95))
    print(f"  Global color scale: vmin={vmin:.2f}, vmax={vmax:.2f}")
    
    # Pass 2: Plotting and PNG generation
    print("  Generating frames...")
    temp_files = []
    
    for idx, (t, pos0, gt_log, pred_log, box) in enumerate(frame_data_list):
        # 1x2 subplot, tight spacing to mimic the raw visual
        fig, axes = plt.subplots(1, 2, figsize=(16, 8))
        
        for i, (ax, values, title) in enumerate(zip(axes, [gt_log, pred_log], [f'Ground Truth (T={t})', f'EGNN Prediction (T={t})'])):
            ax.set_aspect('equal', adjustable='box')
            ax.set_facecolor('white')
            
            sc = ax.scatter(
                pos0[:, 0], pos0[:, 1],
                c=values, cmap='hot_r',
                s=2, edgecolors='none', alpha=1.0,
                vmin=vmin, vmax=vmax
            )
            
            # Academic labels and title
            ax.set_xlabel(r'$x/\sigma$', fontsize=14, fontweight='bold')
            ax.set_ylabel(r'$y/\sigma$', fontsize=14, fontweight='bold')
            ax.set_title(title, fontsize=16, fontweight='bold', pad=15)
            
            # Show ticks for academic plot
            ax.tick_params(axis='both', which='major', labelsize=12)
            
            # Keep all spines visible to create the bounding box
            for spine in ax.spines.values():
                spine.set_visible(True)
                spine.set_color('black')
                spine.set_linewidth(1.5)
            
            ax.set_xlim(box[0], box[1])
            ax.set_ylim(box[2], box[3])
            
        plt.subplots_adjust(wspace=0.05, hspace=0)
        
        # Add colorbar with improved physics description
        cbar = fig.colorbar(sc, ax=axes, fraction=0.046, pad=0.04)
        cbar.set_label(r'Log Dynamic Propensity $\log(\mathcal{P}_i)$' + '\n' + r'(Smoothed Sq. Displacement over $\Delta t = 50,000$)', rotation=270, labelpad=30, fontsize=14, fontweight='bold')
        
        temp_filename = f"temp_frame_{f_act}_{idx}.png"
        plt.savefig(temp_filename, format='png', dpi=150, bbox_inches='tight', pad_inches=0.1)
        plt.close(fig)
        temp_files.append(temp_filename)
        
    print(f"  Compiling {out_gif_name}...")
    images = []
    for filename in temp_files:
        images.append(imageio.imread(filename))
    
    imageio.mimsave(out_gif_name, images, duration=500, loop=0) # duration is ms per frame
    
    for filename in temp_files:
        os.remove(filename)
        
    print(f"  Successfully saved {out_gif_name}")


def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")
    
    model = AttentionalEGNNModel(
        scalar_in_dim=4, vector_dim=2, hidden_dim=64, edge_dim=32, num_layers=4, heads=4
    ).to(device)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    model.eval()

    create_ovito_gif(DUMP_V1, 1.0, 'results_heatmap_V1.gif', model, device)
    create_ovito_gif(DUMP_V2, 1.25, 'results_heatmap_V2.gif', model, device)

if __name__ == '__main__':
    main()
