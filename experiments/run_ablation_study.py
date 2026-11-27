import time
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from snntorch import surrogate
import matplotlib.pyplot as plt
from run_tsp_experiment import prepare_dataloaders, set_seed, download_etth1

class RevIN(nn.Module):
    def __init__(self, num_features: int, eps=1e-5):
        super().__init__()
        self.eps = eps
        self.affine_weight = nn.Parameter(torch.ones(1, 1, num_features))
        self.affine_bias = nn.Parameter(torch.zeros(1, 1, num_features))

    def forward(self, x, mode: str):
        if mode == 'norm':
            self.mean = x.mean(dim=1, keepdim=True).detach()
            self.stdev = torch.sqrt(x.var(dim=1, keepdim=True, unbiased=False) + self.eps).detach()
            x = (x - self.mean) / self.stdev
            return x * self.affine_weight + self.affine_bias
        elif mode == 'denorm':
            x = (x - self.affine_bias) / (self.affine_weight + self.eps)
            return x * self.stdev + self.mean

class ConfigurablePLIF(nn.Module):
    """Hỗ trợ bật/tắt chế độ Đa thang đo (Multi-scale) vs Đồng nhất (Fixed beta=0.9)"""
    def __init__(self, hidden_dim, T, spike_grad, use_multiscale=True, threshold=1.0):
        super().__init__()
        self.T = T
        self.threshold = threshold
        self.spike_grad = spike_grad
        self.use_multiscale = use_multiscale
        
        if use_multiscale:
            init_betas = torch.linspace(0.5, 0.99, hidden_dim)
            init_w = torch.log(init_betas / (1.0 - init_betas))
            self.w_beta = nn.Parameter(init_w)
        else:
            self.register_buffer("fixed_beta", torch.tensor(0.9))

    def forward(self, x_seq):
        beta = torch.sigmoid(self.w_beta).unsqueeze(0) if self.use_multiscale else self.fixed_beta
        mem = torch.zeros_like(x_seq[0])
        spk_rec = []
        
        for t in range(self.T):
            mem = beta * mem + x_seq[t]
            spk = self.spike_grad(mem - self.threshold)
            mem = mem - spk * self.threshold
            spk_rec.append(spk)
            
        return torch.stack(spk_rec, dim=0)

class AblationSpikingForecaster(nn.Module):
    def __init__(
        self, 
        seq_len=96, 
        pred_len=720, 
        num_channels=7, 
        hidden_dim=128, 
        patch_len=16, 
        T=4,
        use_revin=True,
        use_multiscale=True,
        use_patching=True,
        use_ts_norm=True,
        skip_rank=16
    ):
        super().__init__()
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.hidden_dim = hidden_dim
        self.T = T
        self.use_revin = use_revin
        self.use_patching = use_patching
        self.use_ts_norm = use_ts_norm
        self.skip_rank = skip_rank
        
        if use_revin:
            self.revin = RevIN(num_channels)
            
        spike_grad = surrogate.atan(alpha=2.0)
        
        # 1. Bộ mã hóa: Patching vs Chiếu tuyến tính trực tiếp
        if use_patching:
            self.patch_embed = nn.Conv1d(1, hidden_dim // 2, kernel_size=patch_len, stride=patch_len)
            num_patches = seq_len // patch_len
            self.encoder = nn.Linear((hidden_dim // 2) * num_patches, hidden_dim)
        else:
            self.encoder = nn.Linear(seq_len, hidden_dim)
            
        self.norm_in = nn.LayerNorm(hidden_dim)
        
        # 2. Khối SNN
        self.fc1 = nn.Linear(hidden_dim, hidden_dim)
        self.lif1 = ConfigurablePLIF(hidden_dim, T, spike_grad, use_multiscale=use_multiscale)
        
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.lif2 = ConfigurablePLIF(hidden_dim, T, spike_grad, use_multiscale=use_multiscale)
        
        # 3. Tổng hợp thời gian: Trọng số học được vs Trung bình đều
        if use_ts_norm:
            self.time_weights = nn.Parameter(torch.ones(T) / T)
            
        # 4. Đầu giải mã & Nhánh phụ Low-Rank Linear Skip tiết kiệm năng lượng
        self.decoder = nn.Linear(hidden_dim, pred_len)
        if skip_rank > 0:
            self.skip_down = nn.Linear(seq_len, skip_rank, bias=False)
            self.skip_up = nn.Linear(skip_rank, pred_len)
        else:
            self.linear_skip = nn.Linear(seq_len, pred_len)

    def forward(self, x):
        B, L, C = x.shape
        x_in = self.revin(x, 'norm') if self.use_revin else x
        x_ci = x_in.permute(0, 2, 1).reshape(B * C, L)
        
        # Nhánh xu hướng Low-Rank
        if self.skip_rank > 0:
            trend_out = self.skip_up(self.skip_down(x_ci))
            macs_skip = L * self.skip_rank + self.skip_rank * self.pred_len
        else:
            trend_out = self.linear_skip(x_ci)
            macs_skip = L * self.pred_len
            
        # Mã hóa đặc trưng
        if self.use_patching:
            patches = self.patch_embed(x_ci.unsqueeze(1)).flatten(1)
            feat = self.norm_in(F.gelu(self.encoder(patches)))
            macs_enc = L * (self.hidden_dim // 2) + patches.shape[1] * self.hidden_dim
        else:
            feat = self.norm_in(F.gelu(self.encoder(x_ci)))
            macs_enc = L * self.hidden_dim
            
        # Chuẩn hóa biên độ dòng điện theo T
        scale = (self.T ** 0.25) if self.use_ts_norm else 1.0
        cur_seq = feat.unsqueeze(0).repeat(self.T, 1, 1) / scale
        
        # Lan truyền SNN
        spk1 = self.lif1(self.fc1(cur_seq))
        spk2 = self.lif2(self.fc2(spk1))
        spk_out = spk1 + spk2
        
        # Tổng hợp trục thời gian
        if self.use_ts_norm:
            w_t = torch.softmax(self.time_weights, dim=0).view(self.T, 1, 1)
            agg_spk = (spk_out * w_t).sum(dim=0)
        else:
            agg_spk = spk_out.mean(dim=0)
            
        out = self.decoder(agg_spk) + trend_out
        out = out.reshape(B, C, self.pred_len).permute(0, 2, 1)
        if self.use_revin:
            out = self.revin(out, 'denorm')
            
        # Tính năng lượng (pJ -> nJ)
        fr1 = spk1.detach().mean().item()
        fr2 = spk2.detach().mean().item()
        # fc1 nhận đầu vào thực tại t=0 (hoặc lặp lại), fc2 nhận xung nhị phân spk1
        macs_fc1 = self.hidden_dim * self.hidden_dim
        sops_fc2 = fr1 * self.T * (self.hidden_dim * self.hidden_dim)
        macs_dec = self.hidden_dim * self.pred_len
        
        total_macs = macs_enc + macs_fc1 + macs_dec + macs_skip
        energy_nj = (total_macs * 4.6 + sops_fc2 * 0.9) / 1000.0
        
        return out, {"fr1": fr1, "fr2": fr2, "energy_nj": energy_nj}

def evaluate_model(model, loader, device):
    model.eval()
    mse_list, mae_list, fr_list, energy_list = [], [], [], []
    crit_mse, crit_mae = nn.MSELoss(), nn.L1Loss()
    
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            pred, stats = model(x)
            mse_list.append(crit_mse(pred, y).item())
            mae_list.append(crit_mae(pred, y).item())
            fr_list.append(stats["fr1"])
            energy_list.append(stats["energy_nj"])
            
    return {
        "mse": sum(mse_list) / len(mse_list),
        "mae": sum(mae_list) / len(mae_list),
        "fr1": sum(fr_list) / len(fr_list),
        "energy_nj": sum(energy_list) / len(energy_list)
    }

def run_ablation(pred_len=720):
    set_seed(2026)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    csv_path = download_etth1()
    train_loader, val_loader, test_loader = prepare_dataloaders(csv_path, seq_len=96, pred_len=pred_len, batch_size=32)
    
    # Định nghĩa các cấu hình bóc tách (Ablation Variants)
    variants = [
        {"name": "1. Full MS-PatchSNN (Low-Rank)", "revin": True,  "ms": True,  "patch": True,  "ts_norm": True,  "rank": 16},
        {"name": "2. w/o RevIN",                   "revin": False, "ms": True,  "patch": True,  "ts_norm": True,  "rank": 16},
        {"name": "3. w/o Multi-Scale PLIF",        "revin": True,  "ms": False, "patch": True,  "ts_norm": True,  "rank": 16},
        {"name": "4. w/o Temporal Patching",       "revin": True,  "ms": True,  "patch": False, "ts_norm": True,  "rank": 16},
        {"name": "5. w/o TS-Norm & Weighted Agg",  "revin": True,  "ms": True,  "patch": True,  "ts_norm": False, "rank": 16},
    ]
    
    T_test_points = [4, 32]
    all_records = []
    
    print(f"{'='*85}\nBẮT ĐẦU CHẠY ABLATION STUDY TRÊN ETTh1 (H = {pred_len}) | Device: {device}\n{'='*85}")
    
    for var in variants:
        row_record = {"Variant": var["name"]}
        for T in T_test_points:
            set_seed(2026)
            model = AblationSpikingForecaster(
                seq_len=96, pred_len=pred_len, num_channels=7, hidden_dim=128, patch_len=16, T=T,
                use_revin=var["revin"], use_multiscale=var["ms"], use_patching=var["patch"],
                use_ts_norm=var["ts_norm"], skip_rank=var["rank"]
            ).to(device)
            
            optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=15)
            criterion = nn.MSELoss()
            
            best_val = float("inf")
            patience, counter = 3, 0
            best_weights = None
            
            for epoch in range(15):
                model.train()
                for x, y in train_loader:
                    x, y = x.to(device), y.to(device)
                    optimizer.zero_grad()
                    pred, _ = model(x)
                    loss = criterion(pred, y)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                    optimizer.step()
                scheduler.step()
                
                val_res = evaluate_model(model, val_loader, device)
                if val_res["mse"] < best_val:
                    best_val = val_res["mse"]
                    best_weights = {k: v.cpu() for k, v in model.state_dict().items()}
                    counter = 0
                else:
                    counter += 1
                    if counter >= patience:
                        break
                        
            model.load_state_dict({k: v.to(device) for k, v in best_weights.items()})
            test_res = evaluate_model(model, test_loader, device)
            
            row_record[f"MSE_T{T}"] = round(test_res["mse"], 4)
            row_record[f"MAE_T{T}"] = round(test_res["mae"], 4)
            row_record[f"Energy_T{T}_nJ"] = round(test_res["energy_nj"], 2)
            
            print(f"{var['name']:<32} | T={T:2d} | MSE: {test_res['mse']:.4f} | MAE: {test_res['mae']:.4f} | Energy: {test_res['energy_nj']:.2f} nJ")
            
        # Tính độ trôi sai số (TSP Degradation Gap: MSE_T32 - MSE_T4)
        row_record["TSP_Gap (T32-T4)"] = round(row_record["MSE_T32"] - row_record["MSE_T4"], 4)
        all_records.append(row_record)
        print("-" * 85)
        
    df_ablation = pd.DataFrame(all_records)
    df_ablation.to_csv(f"ablation_study_H{pred_len}.csv", index=False)
    print("\nBẢNG TỔNG HỢP ABLATION STUDY:")
    print(df_ablation.to_string(index=False))

if __name__ == "__main__":
    run_ablation(pred_len=720)