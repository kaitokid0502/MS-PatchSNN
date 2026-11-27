import os
import time
import urllib.request
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
from model_snn import BaselineSpikingForecaster

# 1. Cố định Seed để đảm bảo tính tái lập (Reproducibility)
def set_seed(seed=2026):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

# 2. Tự động tải bộ dữ liệu chuẩn ETTh1 từ kho lưu trữ chính thức
def download_etth1(file_path="ETTh1.csv"):
    if not os.path.exists(file_path):
        url = "https://raw.githubusercontent.com/zhouhaoyi/ETDataset/main/ETT-small/ETTh1.csv"
        print(f"Đang tải bộ dữ liệu ETTh1 từ {url}...")
        urllib.request.urlretrieve(url, file_path)
        print("Tải hoàn tất!")
    return file_path

# 3. Dataset chuẩn theo quy ước chia 12/4/4 tháng của LTSF
class ETTDataset(Dataset):
    def __init__(self, data, seq_len=96, pred_len=720):
        self.data = data
        self.seq_len = seq_len
        self.pred_len = pred_len

    def __len__(self):
        return len(self.data) - self.seq_len - self.pred_len + 1

    def __getitem__(self, idx):
        x = self.data[idx : idx + self.seq_len]
        y = self.data[idx + self.seq_len : idx + self.seq_len + self.pred_len]
        return torch.tensor(x, dtype=torch.float32), torch.tensor(y, dtype=torch.float32)

def prepare_dataloaders(csv_path, seq_len=96, pred_len=720, batch_size=32):
    df = pd.read_csv(csv_path)
    # Bỏ cột 'date', giữ lại 7 biến cảm biến
    raw_data = df.iloc[:, 1:].values
    
    # Mốc chia chuẩn cho ETTh1 (1 giờ/mẫu):
    # 12 tháng = 12 * 30 * 24 = 8640; 4 tháng = 4 * 30 * 24 = 2880
    border1s = [0, 8640 - seq_len, 8640 + 2880 - seq_len]
    border2s = [8640, 8640 + 2880, 8640 + 2880 + 2880]
    
    # Fit Scaler CHỈ trên tập Train để tránh Data Leakage
    scaler = StandardScaler()
    train_raw = raw_data[border1s[0]:border2s[0]]
    scaler.fit(train_raw)
    scaled_data = scaler.transform(raw_data)
    
    train_ds = ETTDataset(scaled_data[border1s[0]:border2s[0]], seq_len, pred_len)
    val_ds   = ETTDataset(scaled_data[border1s[1]:border2s[1]], seq_len, pred_len)
    test_ds  = ETTDataset(scaled_data[border1s[2]:border2s[2]], seq_len, pred_len)
    
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=True)
    val_loader   = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
    test_loader  = DataLoader(test_ds, batch_size=batch_size, shuffle=False)
    return train_loader, val_loader, test_loader

def evaluate(model, loader, device):
    model.eval()
    mse_list, mae_list, fr1_list, fr2_list, energy_list = [], [], [], [], []
    criterion_mse = nn.MSELoss()
    criterion_mae = nn.L1Loss()
    
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            pred, stats = model(x)
            mse_list.append(criterion_mse(pred, y).item())
            mae_list.append(criterion_mae(pred, y).item())
            fr1_list.append(stats["fire_rate_1"])
            fr2_list.append(stats["fire_rate_2"])
            energy_list.append(stats["energy_pj"])
            
    return {
        "mse": np.mean(mse_list),
        "mae": np.mean(mae_list),
        "fr1": np.mean(fr1_list),
        "fr2": np.mean(fr2_list),
        "energy_nj": np.mean(energy_list) / 1000.0 # Đổi sang nanoJoules (nJ)
    }

def run_experiment(pred_len=720):
    set_seed(2026)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Thiết bị thực thi: {device} | Chân trời dự báo H = {pred_len}")
    
    csv_path = download_etth1()
    seq_len = 96
    train_loader, val_loader, test_loader = prepare_dataloaders(csv_path, seq_len, pred_len, batch_size=32)
    
    T_values = [1, 2, 4, 8, 16, 32]
    results = []
    
    for T in T_values:
        set_seed(2026) # Đặt lại seed trước mỗi cấu hình T để khởi tạo trọng số giống hệt nhau
        model = BaselineSpikingForecaster(seq_len=seq_len, pred_len=pred_len, hidden_dim=128, T=T).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=15)
        criterion = nn.MSELoss()
        
        best_val_mse = float("inf")
        patience, counter = 3, 0
        best_model_path = f"best_snn_T{T}_H{pred_len}.pt"
        
        t_start = time.perf_counter()
        for epoch in range(15):
            model.train()
            for x, y in train_loader:
                x, y = x.to(device), y.to(device)
                optimizer.zero_grad()
                pred, _ = model(x)
                loss = criterion(pred, y)
                loss.backward()
                optimizer.step()
            scheduler.step()
            
            val_metrics = evaluate(model, val_loader, device)
            if val_metrics["mse"] < best_val_mse:
                best_val_mse = val_metrics["mse"]
                torch.save(model.state_dict(), best_model_path)
                counter = 0
            else:
                counter += 1
                if counter >= patience:
                    break
                    
        train_time = time.perf_counter() - t_start
        model.load_state_dict(torch.load(best_model_path))
        test_metrics = evaluate(model, test_loader, device)
        test_metrics["T"] = T
        test_metrics["train_time_s"] = train_time
        results.append(test_metrics)
        
        print(f"[T={T:2d}] Test MSE: {test_metrics['mse']:.4f} | MAE: {test_metrics['mae']:.4f} | "
              f"FR1: {test_metrics['fr1']:.3f} | Energy: {test_metrics['energy_nj']:.2f} nJ | Time: {train_time:.1f}s")
              
    # Lưu kết quả ra CSV và vẽ biểu đồ Nghịch lý TSP
    df_res = pd.DataFrame(results)
    df_res.to_csv(f"tsp_results_2_H{pred_len}.csv", index=False)
    
    fig, ax1 = plt.subplots(figsize=(8, 5))
    ax1.set_xlabel("Số bước thời gian SNN (T)")
    ax1.set_ylabel("Test MSE (Thấp hơn = Tốt hơn)", color="tab:red")
    ax1.plot(df_res["T"].astype(str), df_res["mse"], marker="o", color="tab:red", linewidth=2, label="Test MSE")
    ax1.tick_params(axis="y", labelcolor="tab:red")
    
    ax2 = ax1.twinx()
    ax2.set_ylabel("Năng lượng suy luận (nJ)", color="tab:blue")
    ax2.plot(df_res["T"].astype(str), df_res["energy_nj"], marker="s", linestyle="--", color="tab:blue", linewidth=2, label="Energy (nJ)")
    ax2.tick_params(axis="y", labelcolor="tab:blue")
    
    plt.title(f"Tái lập Nghịch lý Mở rộng Bước thời gian (TSP) trên ETTh1 (H={pred_len})")
    fig.tight_layout()
    plt.savefig(f"tsp_paradox_2_H{pred_len}.png", dpi=300)
    print(f"Đã lưu biểu đồ tại tsp_paradox_2_H{pred_len}.png")

if __name__ == "__main__":
    # Chạy thử nghiệm ở chân trời dài hạn H = 720
    run_experiment(pred_len=720)