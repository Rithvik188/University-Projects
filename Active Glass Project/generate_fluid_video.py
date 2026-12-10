import os
import torch
import numpy as np
import matplotlib.pyplot as plt
import freud
from torch_geometric.data import Data
from scipy.spatial import cKDTree
import imageio

from egnn_attentional import AttentionalEGNNModel

DUMP_FILE = 'dump.3.0.T1'
MODEL_PATH = 'egnn_universal_model.pth'
OUT_GIF = 'fluid_test_100frames.gif'

F_ACT = 1.0  
SIGMA = 2.0
R_CUT = 4.0
R_SMOOTH = 4.0

def load_all_frames(filepath):
    print(f"Parsing frames from {filepath}...")
    frames_wrap = []
    frames_unwrap = []
    frames_vec = []
    box_bounds = None
    
    with open(filepath, 'r') as fh:
        lines = fh.readlines()
        
    i = 0
    while i < len(lines):
        if lines[i].strip() == "ITEM: TIMESTEP":
            i += 2
        elif lines[i].strip() == "ITEM: NUMBER OF ATOMS":
            num_atoms = int(lines[i+1].strip())
            i += 2
        elif lines[i].startswith("ITEM: BOX BOUNDS"):
            if box_bounds is None:
                xlo, xhi = map(float, lines[i+1].split()[:2])
                ylo, yhi = map(float, lines[i+2].split()[:2])
                box_bounds = (xlo, xhi, ylo, yhi)
            i += 4
        elif lines[i].startswith("ITEM: ATOMS"):
            i += 1
            ids = np.empty(num_atoms, dtype=np.int32)
            pos_unwrap = np.empty((num_atoms, 2), dtype=np.float64)
            pos_wrap = np.empty((num_atoms, 2), dtype=np.float64)
            vec = np.empty((num_atoms, 2), dtype=np.float64)
            for k in range(num_atoms):
                parts = lines[i].split()
                ids[k] = int(parts[0])
                pos_unwrap[k, 0] = float(parts[2])  # xu
                pos_unwrap[k, 1] = float(parts[3])  # yu
                pos_wrap[k, 0] = float(parts[4])    # x
                pos_wrap[k, 1] = float(parts[5])    # y
                vec[k, 0] = float(parts[10])        # mux
                vec[k, 1] = float(parts[11])        # muy
                i += 1
                
            order = np.argsort(ids)
            frames_wrap.append(pos_wrap[order])
            frames_unwrap.append(pos_unwrap[order])
            frames_vec.append(vec[order])
        else:
            i += 1
            
    print(f"Loaded {len(frames_wrap)} frames.")
    return frames_wrap, frames_unwrap, frames_vec, box_bounds

def spatial_gaussian_smooth(pos_wrap, values, sigma, r_cut, box_bounds):
    xlo, xhi, ylo, yhi = box_bounds
    Lx = xhi - xlo
    Ly = yhi - ylo
    pos_shifted = np.zeros_like(pos_wrap)
    pos_shifted[:, 0] = (pos_wrap[:, 0] - xlo) % Lx
    pos_shifted[:, 1] = (pos_wrap[:, 1] - ylo) % Ly
    tree = cKDTree(pos_shifted, boxsize=[Lx, Ly])
    smoothed = np.zeros_like(values)
    for i in range(len(pos_shifted)):
        idx = tree.query_ball_point(pos_shifted[i], r_cut)
        diff = pos_shifted[idx] - pos_shifted[i]
        diff[:, 0] -= Lx * np.round(diff[:, 0] / Lx)
        diff[:, 1] -= Ly * np.round(diff[:, 1] / Ly)
        dist = np.linalg.norm(diff, axis=1)
        
        weights = np.exp(-0.5 * (dist / sigma) ** 2)
        weight_sum = np.sum(weights)
        smoothed[i] = np.sum(weights * values[idx]) / weight_sum if weight_sum > 0 else 0.0
    return smoothed

def prepare_graph(pos_wrap0, pos_unwrap0, pos_unwrap_future, vec0, box_bounds):
    xlo, xhi, ylo, yhi = box_bounds
    Lx = xhi - xlo
    Ly = yhi - ylo
    N = len(pos_wrap0)
    
    freud_box = freud.Box.from_box([Lx, Ly, 0])
    pos_3d = np.zeros((N, 3))
    pos_3d[:, :2] = pos_wrap0
    
    vor = freud.locality.Voronoi()
    vor.compute((freud_box, pos_3d))
    A_Vor = vor.volumes
    
    hex_order = freud.order.Hexatic(k=6)
    hex_order.compute((freud_box, pos_3d))
    q_6_complex = hex_order.particle_order
    
    x_feat = np.zeros((N, 4), dtype=np.float32)
    x_feat[:, 0] = A_Vor
    x_feat[:, 1] = q_6_complex.real
    x_feat[:, 2] = q_6_complex.imag
    x_feat = np.nan_to_num(x_feat)
    
    for col in range(3):
        x_feat[:, col] = (x_feat[:, col] - x_feat[:, col].mean()) / (x_feat[:, col].std() + 1e-8)
        
    x_feat[:, 3] = F_ACT
        
    aq = freud.locality.AABBQuery(freud_box, pos_3d)
    nlist = aq.query(pos_3d, dict(r_max=R_CUT, exclude_ii=True)).toNeighborList()
    edge_index = np.vstack((nlist.query_point_indices, nlist.point_indices)).astype(np.int64)
    
    data = Data(
        x=torch.tensor(x_feat, dtype=torch.float),
        pos=torch.tensor(pos_wrap0, dtype=torch.float),
        pos_unwrap=torch.tensor(pos_unwrap0, dtype=torch.float), # Save for dynamic plotting
        vec=torch.tensor(vec0, dtype=torch.float),
        edge_index=torch.tensor(edge_index, dtype=torch.long)
    )
    
    # COM Drift Subtraction for True Internal Structural MSD
    delta = pos_unwrap_future - pos_unwrap0
    delta -= np.mean(delta, axis=0) 
    sq_disp = (delta ** 2).sum(axis=1)
    
    gt_smoothed = spatial_gaussian_smooth(pos_wrap0, sq_disp, SIGMA, R_SMOOTH, box_bounds)
    gt_log = np.log(gt_smoothed + 1e-8)
    data.y = torch.tensor(gt_log, dtype=torch.float)
        
    return data

def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")
    
    frames_wrap, frames_unwrap, frames_vec, box = load_all_frames(DUMP_FILE)
    
    model = AttentionalEGNNModel(
        scalar_in_dim=4, vector_dim=2, hidden_dim=64, edge_dim=32, num_layers=4, heads=4
    ).to(device)
    
    print(f"Loading weights from {MODEL_PATH} for ZERO-SHOT INFERENCE...")
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    model.eval()

    start_frame = 2000
    end_frame = 2100
    lookahead = 1000
    
    print("Pre-computing dynamic propensity bounds to lock colorbar...")
    sample_gts = []
    sample_preds = []
    with torch.no_grad():
        for i in [2000, 2050, 2099]:
            data = prepare_graph(frames_wrap[i], frames_unwrap[i], frames_unwrap[i+lookahead], frames_vec[i], box).to(device)
            sample_gts.extend(data.y.cpu().numpy())
            sample_preds.extend(model(data).cpu().numpy().flatten())
            
    vmin = min(np.percentile(sample_gts, 5), np.percentile(sample_preds, 5))
    vmax = max(np.percentile(sample_gts, 95), np.percentile(sample_preds, 95))
    
    print(f"Global Colorbar Locked: vmin={vmin:.3f}, vmax={vmax:.3f}")
    
    temp_files = []
    
    # Set dark background theme
    plt.style.use('dark_background')
    
    print("Generating Verification Video Frames...")
    for i in range(start_frame, end_frame):
        data = prepare_graph(frames_wrap[i], frames_unwrap[i], frames_unwrap[i+lookahead], frames_vec[i], box).to(device)
        
        with torch.no_grad():
            pred = model(data).cpu().numpy().flatten()
            
        gt = data.y.cpu().numpy()
        pos_unwrap_np = data.pos_unwrap.cpu().numpy()
        
        fig, axes = plt.subplots(1, 2, figsize=(16, 8))
        fig.patch.set_facecolor('#111111')
        
        # Dynamic Camera Tracking Limits
        x_min, x_max = pos_unwrap_np[:, 0].min() - 5, pos_unwrap_np[:, 0].max() + 5
        y_min, y_max = pos_unwrap_np[:, 1].min() - 5, pos_unwrap_np[:, 1].max() + 5
        
        for ax in axes:
            ax.set_aspect('equal')
            ax.set_facecolor('#111111')
            ax.set_xlim(x_min, x_max)
            ax.set_ylim(y_min, y_max)
            ax.axis('off') # Hide axes for cleaner cinematic look
            
        sc1 = axes[0].scatter(pos_unwrap_np[:, 0], pos_unwrap_np[:, 1], c=gt, cmap='plasma', s=20, vmin=vmin, vmax=vmax, alpha=0.9, linewidths=0)
        axes[0].set_title(f"Ground Truth Propensity | Frame {i}", color='white', fontsize=16)
        
        sc2 = axes[1].scatter(pos_unwrap_np[:, 0], pos_unwrap_np[:, 1], c=pred, cmap='plasma', s=20, vmin=vmin, vmax=vmax, alpha=0.9, linewidths=0)
        axes[1].set_title(f"EGNN Zero-Shot Prediction | Frame {i}", color='white', fontsize=16)
        
        # Proper shared colorbar
        cbar = fig.colorbar(sc2, ax=axes.ravel().tolist(), fraction=0.015, pad=0.04)
        cbar.set_label(r'Log Propensity', rotation=270, labelpad=20, fontsize=14, color='white')
        cbar.ax.yaxis.set_tick_params(color='white')
        plt.setp(plt.getp(cbar.ax.axes, 'yticklabels'), color='white')
        
        filename = f"temp_frame_{i:04d}.png"
        plt.savefig(filename, dpi=150, bbox_inches='tight', facecolor=fig.get_facecolor())
        temp_files.append(filename)
        plt.close(fig)
        
        if (i - start_frame + 1) % 10 == 0:
            print(f"Rendered {i - start_frame + 1}/100 frames...")

    print("Stitching into animated GIF...")
    with imageio.get_writer(OUT_GIF, mode='I', duration=0.1) as writer:
        for filename in temp_files:
            image = imageio.imread(filename)
            writer.append_data(image)
            os.remove(filename)

    print(f"SUCCESS: Verification GIF saved as {OUT_GIF}")

if __name__ == '__main__':
    main()
