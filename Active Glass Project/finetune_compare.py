import os
import torch
import numpy as np
import matplotlib.pyplot as plt
import freud
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader
import torch.nn.functional as F

from egnn_attentional import AttentionalEGNNModel
from prepare_80k_labels import spatial_gaussian_smooth

DUMP_FILE = 'mips_2025.1K.dump.2.0'
MODEL_PATH = 'egnn_attentional_model_80k.pth'  # User referred to it as best_model_80k.pth
OUT_IMAGE = 'finetune_comparison.png'
F_ACT = 1.0  
SIGMA = 2.0
R_CUT = 2.0 * SIGMA  # 4.0

def load_all_frames(filepath):
    print(f"Parsing all frames from {filepath}...")
    frames_pos = []
    frames_vec = []
    box_bounds = None
    
    with open(filepath, 'r') as fh:
        lines = fh.readlines()
        
    i = 0
    while i < len(lines):
        if lines[i].strip() == "ITEM: TIMESTEP":
            ts = int(lines[i+1].strip())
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
            pos = np.empty((num_atoms, 2), dtype=np.float64)
            vec = np.empty((num_atoms, 2), dtype=np.float64)
            for k in range(num_atoms):
                parts = lines[i].split()
                ids[k] = int(parts[0])
                pos[k, 0] = float(parts[2])
                pos[k, 1] = float(parts[3])
                vec[k, 0] = float(parts[8])
                vec[k, 1] = float(parts[9])
                i += 1
                
            order = np.argsort(ids)
            frames_pos.append(pos[order])
            frames_vec.append(vec[order])
        else:
            i += 1
            
    print(f"Loaded {len(frames_pos)} frames.")
    return frames_pos, frames_vec, box_bounds

def prepare_graph(pos0, pos_future, vec0, box_bounds, compute_label=True):
    xlo, xhi, ylo, yhi = box_bounds
    Lx = xhi - xlo
    Ly = yhi - ylo
    N = len(pos0)
    
    freud_box = freud.Box.from_box([Lx, Ly, 0])
    pos_3d = np.zeros((N, 3))
    pos_3d[:, :2] = pos0
    
    vor = freud.locality.Voronoi()
    vor.compute((freud_box, pos_3d))
    A_Vor = vor.volumes
    
    hex_order = freud.order.Hexatic(k=6)
    hex_order.compute((freud_box, pos_3d))
    q_6_complex = hex_order.particle_order
    q_6_real = q_6_complex.real
    q_6_imag = q_6_complex.imag
    
    x_feat = np.zeros((N, 3), dtype=np.float32)
    x_feat[:, 0] = A_Vor
    x_feat[:, 1] = q_6_real
    x_feat[:, 2] = q_6_imag
    
    for col in range(3):
        x_feat[:, col] = (x_feat[:, col] - x_feat[:, col].mean()) / (x_feat[:, col].std() + 1e-8)
        
    aq = freud.locality.AABBQuery(freud_box, pos_3d)
    nlist = aq.query(pos_3d, dict(r_max=R_CUT, exclude_ii=True)).toNeighborList()
    edge_index = np.vstack((nlist.query_point_indices, nlist.point_indices)).astype(np.int64)
    
    data = Data(
        x=torch.tensor(x_feat, dtype=torch.float),
        pos=torch.tensor(pos0, dtype=torch.float),
        vec=torch.tensor(vec0, dtype=torch.float),
        edge_index=torch.tensor(edge_index, dtype=torch.long)
    )
    
    if compute_label and pos_future is not None:
        delta = pos_future - pos0
        delta[:, 0] -= Lx * np.round(delta[:, 0] / Lx)
        delta[:, 1] -= Ly * np.round(delta[:, 1] / Ly)
        sq_disp = (delta ** 2).sum(axis=1)
        
        gt_smoothed = spatial_gaussian_smooth(pos0, sq_disp, SIGMA, R_CUT * 2.0)
        gt_log = np.log(gt_smoothed + 1e-8)
        data.y = torch.tensor(gt_log, dtype=torch.float)
        
    return data

def standard_mse_loss(pred, target):
    sq_err = (pred - target) ** 2
    return sq_err.mean()

def train_model(model, train_loader, device, epochs=10, lr=1e-5):
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    model.train()
    for ep in range(epochs):
        total_loss = 0
        for batch in train_loader:
            batch = batch.to(device)
            optimizer.zero_grad()
            out = model(batch).flatten()
            loss = standard_mse_loss(out, batch.y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
    return model

def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")
    
    frames_pos, frames_vec, box = load_all_frames(DUMP_FILE)
    
    print("Preparing training graphs...")
    graphs = []
    for i in range(100):
        data = prepare_graph(frames_pos[i], frames_pos[i+1000], frames_vec[i], box)
        graphs.append(data)
        
    subset_10 = graphs[0:10]
    subset_100 = graphs[0:100]
    
    loader_10 = DataLoader(subset_10, batch_size=1, shuffle=True)
    loader_100 = DataLoader(subset_100, batch_size=1, shuffle=True)
    
    EPOCHS = 5
    LR = 1e-5
    
    test_data = prepare_graph(frames_pos[1999], None, frames_vec[1999], box, compute_label=False).to(device)
    
    # 1. Baseline (Zero-Shot)
    print("Loading Baseline (Zero-Shot) Model...")
    model_zero = AttentionalEGNNModel(scalar_in_dim=3, vector_dim=2, hidden_dim=64, edge_dim=32, num_layers=4, heads=4).to(device)
    model_zero.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    model_zero.eval()
    with torch.no_grad():
        pred_zero = model_zero(test_data).cpu().numpy().flatten()
        
    # 2. Fine-Tuning (10-Shot)
    print("Fine-tuning 10-Shot Model...")
    model_10 = AttentionalEGNNModel(scalar_in_dim=3, vector_dim=2, hidden_dim=64, edge_dim=32, num_layers=4, heads=4).to(device)
    model_10.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    model_10 = train_model(model_10, loader_10, device, epochs=EPOCHS, lr=LR)
    model_10.eval()
    with torch.no_grad():
        pred_10 = model_10(test_data).cpu().numpy().flatten()
        
    # 3. Fine-Tuning (100-Shot)
    print("Fine-tuning 100-Shot Model...")
    model_100 = AttentionalEGNNModel(scalar_in_dim=3, vector_dim=2, hidden_dim=64, edge_dim=32, num_layers=4, heads=4).to(device)
    model_100.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    model_100 = train_model(model_100, loader_100, device, epochs=EPOCHS, lr=LR)
    model_100.eval()
    with torch.no_grad():
        pred_100 = model_100(test_data).cpu().numpy().flatten()
        
    # Visualization
    all_preds = np.concatenate([pred_zero, pred_10, pred_100])
    vmin = np.percentile(all_preds, 5)
    vmax = np.percentile(all_preds, 95)
    
    print("Generating Finetuning Comparison Heatmap...")
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    
    pos_test = frames_pos[1999]
    xlo, xhi, ylo, yhi = box
    
    preds = [pred_zero, pred_10, pred_100]
    titles = ["Zero-Shot Baseline", "10-Shot Fine-Tuned", "100-Shot Fine-Tuned"]
    
    for i, ax in enumerate(axes):
        sc = ax.scatter(pos_test[:, 0], pos_test[:, 1], c=preds[i], cmap='plasma', s=20.0, vmin=vmin, vmax=vmax)
        ax.set_title(titles[i], fontsize=14)
        ax.set_xlabel(r'$x/\sigma$', fontsize=12)
        ax.set_ylabel(r'$y/\sigma$', fontsize=12)
        ax.set_xlim(xlo, xhi)
        ax.set_ylim(ylo, yhi)
        ax.set_aspect('equal')
        
    cbar = fig.colorbar(sc, ax=axes.ravel().tolist(), fraction=0.015, pad=0.04)
    cbar.set_label(r'$\log(\mathcal{P}_i)$ over $\Delta t = 50,000$ steps', rotation=270, labelpad=15, fontsize=12)
    
    plt.savefig(OUT_IMAGE, format='png', dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f"Saved {OUT_IMAGE}")

if __name__ == '__main__':
    main()
