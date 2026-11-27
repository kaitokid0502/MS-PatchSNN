import os
import time
import urllib.request
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import StandardScaler

from model_snn import BaselineSpikingForecaster
from run_ablation_study import AblationSpikingForecaster

# 1. Cố định Seed
def set_seed(seed=2026):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

# 2. Tự động tải dữ liệu chuẩn (ETTh1 & Weather)
def download_dataset(name):
    urls = {
        "ETTh1": "https://raw.githubusercontent.com/zhouhaoyi/ETDataset/main/ETT-small/ETTh1.csv",
        "Weather": "https://raw.githubusercontent.com/thuml/Time-Series-Library/main/dataset/weather/weather.csv"
    }
    file_path = f"{name}.csv"
    if not os.path.exists(file_path):
        url = urls[name]
        print(f"Đang tải bộ dữ liệu {name} từ {url}...")
        try:
            urllib.request.urlretrieve(url, file_path)
            print(f"Tải hoàn tất {file_path}!")
        except Exception as e:
            # Link dự phòng cho Weather từ kho Autoformer/Informer
            if name == "Weather":
                backup_url = "https://huggingface.co/datasets/pkr7098/time-series-forecasting-datasets/resolve/main/weather.csv"
                print(f"Đang thử tải từ link dự phòng: {backup_url}...")
                urllib.request.urlretrieve(backup_url, file_path)
                print(f"Tải hoàn tất {file_path}!")
            else:
                raise e
    return file_path

# 3. Dataset & DataLoader hỗ trợ cả quy ước chia ETTh1 (12/4/4) và Weather (70/10/20)
class TimeSeriesDataset(Dataset):
    def __init__(self, data, seq_len=96, pred_len=96):
        self.data = data
        self.seq_len = seq_len
        self.pred_len = pred_len

    def __len__(self):
        return len(self.data) - self.seq_len - self.pred_len + 1

    def __getitem__(self, idx):
        x = self.data[idx : idx + self.seq_len]
        y = self.data[idx + self.seq_len : idx + self.seq_len + self.pred_len]
        return torch.tensor(x, dtype=torch.float32), torch.tensor(y, dtype=torch.float32)

def get_dataloaders(dataset_name, seq_len=96, pred_len=96, batch_size=32):
    csv_path = download_dataset(dataset_name)
    df = pd.read_csv(csv_path)
    raw_data = df.iloc[:, 1:].values # Bỏ cột timestamp đầu tiên
    num_channels = raw_data.shape[1]
    total_len = len(raw_data)

    if dataset_name == "ETTh1":
        border1s = [0, 8640 - seq_len, 8640 + 2880 - seq_len]
        border2s = [8640, 8640 + 2880, 8640 + 2880 + 2880]
    else:
        # Quy ước chuẩn 70% Train / 10% Val / 20% Test cho Weather
        num_train = int(total_len * 0.7)
        num_test = int(total_len * 0.2)
        num_val = total_len - num_train - num_test
        border1s = [0, num_train - seq_len, total_len - num_test - seq_len]
        border2s = [num_train, num_train + num_val, total_len]

    scaler = StandardScaler()
    scaler.fit(raw_data[border1s[0]:border2s[0]])
    scaled_data = scaler.transform(raw_data)

    train_ds = TimeSeriesDataset(scaled_data[border1s[0]:border2s[0]], seq_len, pred_len)
    val_ds   = TimeSeriesDataset(scaled_data[border1s[1]:border2s[1]], seq_len, pred_len)
    test_ds  = TimeSeriesDataset(scaled_data[border1s[2]:border2s[2]], seq_len, pred_len)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=True)
    val_loader   = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
    test_loader  = DataLoader(test_ds, batch_size=batch_size, shuffle=False)
    return train_loader, val_loader, test_loader, num_channels

# 4. Cài đặt chuẩn mô hình đối chiếu DLinear (Zeng et al., AAAI 2023)
class MovingAvg(nn.Module):
    def __init__(self, kernel_size, stride=1):
        super().__init__()
        self.kernel_size = kernel_size
        self.avg = nn.AvgPool1d(kernel_size=kernel_size, stride=stride, padding=0)

    def forward(self, x):
        # x: [Batch, Seq_Len, Channels]
        front = x[:, 0:1, :].repeat(1, (self.kernel_size - 1) // 2, 1)
        end = x[:, -1:, :].repeat(1, (self.kernel_size - 1) // 2, 1)
        x = torch.cat([front, x, end], dim=1)
        x = self.avg(x.permute(0, 2, 1)).permute(0, 2, 1)
        return x

class DLinear(nn.Module):
    def __init__(self, seq_len=96, pred_len=96, kernel_size=25):
        super().__init__()
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.moving_avg = MovingAvg(kernel_size, stride=1)
        self.linear_seasonal = nn.Linear(seq_len, pred_len)
        self.linear_trend = nn.Linear(seq_len, pred_len)

    def forward(self, x):
        # x: [B, L, C]
        trend_init = self.moving_avg(x)
        seasonal_init = x - trend_init
        
        seasonal_out = self.linear_seasonal(seasonal_init.permute(0, 2, 1)).permute(0, 2, 1)
        trend_out = self.linear_trend(trend_init.permute(0, 2, 1)).permute(0, 2, 1)
        out = seasonal_out + trend_out
        
        # Tính năng lượng ANN tiêu chuẩn (100% phép nhân MACs = 4.6 pJ)
        # MovingAvg (L * 25 cộng) + 2 lớp Linear (2 * L * H MACs)
        macs_per_channel = 2 * self.seq_len * self.pred_len
        energy_nj = (macs_per_channel * 4.6) / 1000.0
        return out, {"energy_nj": energy_nj, "fr1": 0.0}

# 5. Hàm đánh giá thống nhất
def evaluate(model, loader, device):
    model.eval()
    mse_list, mae_list, energy_list, fr_list = [], [], [], []
    crit_mse, crit_mae = nn.MSELoss(), nn.L1Loss()
    
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            pred, stats = model(x)
            mse_list.append(crit_mse(pred, y).item())
            mae_list.append(crit_mae(pred, y).item())
            # Chuẩn hóa tên key energy giữa BaselineSNN (energy_pj) và Proposed/DLinear (energy_nj)
            e_nj = stats["energy_nj"] if "energy_nj" in stats else (stats["energy_pj"] / 1000.0)
            fr = stats["fr1"] if "fr1" in stats else stats.get("fire_rate_1", 0.0)
            energy_list.append(e_nj)
            fr_list.append(fr)
            
    return {
        "mse": np.mean(mse_list),
        "mae": np.mean(mae_list),
        "energy_nj": np.mean(energy_list),
        "fr1": np.mean(fr_list)
    }

# 6. Vòng lặp thực nghiệm đa bộ dữ liệu & đa chân trời có lưu Checkpoint
def run_benchmark():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    datasets = ["ETTh1", "Weather"]
    horizons = [96, 192, 336, 720]
    models_list = ["Baseline-SNN (T=4)", "DLinear (ANN)", "MS-PatchSNN (T=4)"]
    
    out_csv = "exp5_multidataset_benchmark.csv"
    if os.path.exists(out_csv):
        df_existing = pd.read_csv(out_csv)
        completed_keys = set(zip(df_existing["Dataset"], df_existing["Horizon"], df_existing["Model"]))
        records = df_existing.to_dict("records")
        print(f"Đã tìm thấy {len(records)} kết quả cũ trong {out_csv}, sẽ tiếp tục chạy phần còn lại...")
    else:
        completed_keys = set()
        records = []

    seq_len = 96
    print(f"{'='*90}\nTHỰC NGHIỆM 5: ĐA BỘ DỮ LIỆU & ĐA CHÂN TRỜI | Device: {device}\n{'='*90}")

    for ds_name in datasets:
        for H in horizons:
            train_loader, val_loader, test_loader, num_channels = get_dataloaders(
                ds_name, seq_len=seq_len, pred_len=H, batch_size=32
            )
            
            for m_name in models_list:
                if (ds_name, H, m_name) in completed_keys:
                    continue
                    
                set_seed(2026)
                if m_name == "Baseline-SNN (T=4)":
                    model = BaselineSpikingForecaster(seq_len=seq_len, pred_len=H, hidden_dim=128, T=4).to(device)
                elif m_name == "DLinear (ANN)":
                    model = DLinear(seq_len=seq_len, pred_len=H, kernel_size=25).to(device)
                elif m_name == "MS-PatchSNN (T=4)":
                    model = AblationSpikingForecaster(
                        seq_len=seq_len, pred_len=H, num_channels=num_channels,
                        hidden_dim=128, patch_len=16, T=4,
                        use_revin=True, use_multiscale=True, use_patching=True, use_ts_norm=True, skip_rank=16
                    ).to(device)

                optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
                scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=15)
                criterion = nn.MSELoss()

                best_val = float("inf")
                patience, counter = 3, 0
                best_weights = None
                t_start = time.perf_counter()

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

                    val_res = evaluate(model, val_loader, device)
                    if val_res["mse"] < best_val:
                        best_val = val_res["mse"]
                        best_weights = {k: v.cpu() for k, v in model.state_dict().items()}
                        counter = 0
                    else:
                        counter += 1
                        if counter >= patience:
                            break

                train_time = time.perf_counter() - t_start
                model.load_state_dict({k: v.to(device) for k, v in best_weights.items()})
                test_res = evaluate(model, test_loader, device)

                row = {
                    "Dataset": ds_name,
                    "Horizon": H,
                    "Model": m_name,
                    "MSE": round(test_res["mse"], 4),
                    "MAE": round(test_res["mae"], 4),
                    "Energy_nJ": round(test_res["energy_nj"], 2),
                    "FR1": round(test_res["fr1"], 3),
                    "Train_Time_s": round(train_time, 1)
                }
                records.append(row)
                # Lưu ngay sau mỗi lần chạy để chống mất dữ liệu
                pd.DataFrame(records).to_csv(out_csv, index=False)

                print(f"[{ds_name:7s} | H={H:3d}] {m_name:<20} -> MSE: {row['MSE']:.4f} | MAE: {row['MAE']:.4f} | "
                      f"Energy: {row['Energy_nJ']:6.2f} nJ | Time: {row['Train_Time_s']:5.1f}s")
            print("-" * 90)

    # In bảng định dạng Pivot chuẩn bài báo khoa học
    df_final = pd.DataFrame(records)
    pivot_df = df_final.pivot(index=["Dataset", "Horizon"], columns="Model", values=["MSE", "MAE", "Energy_nJ"])
    print("\nBẢNG SO SÁNH CHUẨN BÀI BÁO (PIVOT TABLE):")
    print(pivot_df.to_string())

if __name__ == "__main__":
    run_benchmark()