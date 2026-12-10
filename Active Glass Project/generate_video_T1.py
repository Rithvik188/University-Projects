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
OUT_GIF = 'heatmap_T1_trajectory.gif'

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
        vec=torch.tensor(vec0, dtype=torch.float),
        edge_index=torch.tensor(edge_index, dtype=torch.long)
    )
    
    # Ground Truth MSD with CoM Drift subtraction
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
    
    if os.path.exists(MODEL_PATH):
        print(f"Loading weights from {MODEL_PATH}")
        model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    else:
        raise FileNotFoundError(f"Could not find model weights at {MODEL_PATH}")
        
    model.eval()
    
    print("Estimating global vmin/vmax using subset of frames...")
    sample_gt = []
    sample_pred = []
    # Using a small subset to quickly get global percentiles for stable colormapping
    for idx in range(0, min(2901, len(frames_wrap) - 1000), 200):
        d = prepare_graph(frames_wrap[idx], frames_unwrap[idx], frames_unwrap[idx+1000], frames_vec[idx], box).to(device)
        with torch.no_grad():
            out = model(d).cpu().numpy().flatten()
        sample_gt.extend(d.y.cpu().numpy().tolist())
        sample_pred.extend(out.tolist())
        
    vmin = min(np.percentile(sample_gt, 2), np.percentile(sample_pred, 2))
    vmax = max(np.percentile(sample_gt, 98), np.percentile(sample_pred, 98))
    print(f"Global vmin: {vmin:.4f}, vmax: {vmax:.4f}")
    
    plt.style.use('dark_background')
    fig, axes = plt.subplots(1, 2, figsize=(16, 8), facecolor='#111111')
    
    temp_files = []
    total_frames = 2901
    
    # Try using older imageio or newer
    try:
        import imageio.v2 as iio
    except ImportError:
        import imageio as iio
    
    print(f"Generating 1x2 subplots for {total_frames} frames...")
    
    for i in range(total_frames):
        if i + 1000 >= len(frames_wrap):
            print(f"Frame {i} + 1000 lookahead exceeds available frames. Stopping.")
            break
            
        if i % 100 == 0:
            print(f"Processing frame {i}/{total_frames}...")
            
        data = prepare_graph(
            frames_wrap[i], 
            frames_unwrap[i], 
            frames_unwrap[i+1000], 
            frames_vec[i], 
            box
        ).to(device)
        
        with torch.no_grad():
            pred_propensity = model(data).cpu().numpy().flatten()
            
        gt_propensity = data.y.cpu().numpy().flatten()
        pos_np = data.pos.cpu().numpy()
        
        axes[0].clear()
        axes[1].clear()
        
        for ax in axes:
            ax.set_facecolor('#111111')
            ax.set_aspect('equal')
            ax.set_xlim(box[0], box[1])
            ax.set_ylim(box[2], box[3])
            ax.set_xlabel(r'$x/\sigma$', fontsize=12, color='white')
            ax.set_ylabel(r'$y/\sigma$', fontsize=12, color='white')
            ax.spines['top'].set_visible(False)
            ax.spines['right'].set_visible(False)
            ax.spines['bottom'].set_color('white')
            ax.spines['left'].set_color('white')
            ax.tick_params(colors='white')
        
        sc1 = axes[0].scatter(pos_np[:, 0], pos_np[:, 1], c=gt_propensity, cmap='hot', s=15, alpha=0.9, linewidths=0.1, edgecolors='black', vmin=vmin, vmax=vmax)
        axes[0].set_title(f"Ground Truth Propensity (t={i})", fontsize=14, color='white')
        
        sc2 = axes[1].scatter(pos_np[:, 0], pos_np[:, 1], c=pred_propensity, cmap='hot', s=15, alpha=0.9, linewidths=0.1, edgecolors='black', vmin=vmin, vmax=vmax)
        axes[1].set_title(f"EGNN Zero-Shot Prediction (t={i})", fontsize=14, color='white')
        
        tmp_file = f'temp_frame_{i:04d}.png'
        fig.savefig(tmp_file, format='png', dpi=100, bbox_inches='tight', facecolor='#111111')
        temp_files.append(tmp_file)
        
    plt.close(fig)
    
    print(f"Stitching {len(temp_files)} frames into {OUT_GIF}...")
    with iio.get_writer(OUT_GIF, mode='I', duration=100) as writer: # duration in ms for PIL/imageio plugins
        for tmp_file in temp_files:
            image = iio.imread(tmp_file)
            writer.append_data(image)
            
    print("Cleaning up temporary files...")
    for tmp_file in temp_files:
        if os.path.exists(tmp_file):
            os.remove(tmp_file)
            
    print(f"Successfully saved {OUT_GIF}")

if __name__ == '__main__':
    main()
