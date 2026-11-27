import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
from model_snn import BaselineSpikingForecaster
from run_tsp_experiment import prepare_dataloaders, set_seed

def diagnose_models(pred_len=720):
    set_seed(2026)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_loader, _, test_loader = prepare_dataloaders("ETTh1.csv", seq_len=96, pred_len=pred_len, batch_size=32)
    
    T_values = [1, 2, 4, 8, 16, 32]
    grad_norms = []
    mem_variances = []
    temporal_redundancy = []
    
    criterion = nn.MSELoss()
    # Lấy cố định 1 batch từ tập train để đo gradient và 1 batch từ tập test để đo động lực học màng
    x_train, y_train = next(iter(train_loader))
    x_train, y_train = x_train.to(device), y_train.to(device)
    
    x_test, _ = next(iter(test_loader))
    x_test = x_test.to(device)

    for T in T_values:
        model = BaselineSpikingForecaster(seq_len=96, pred_len=pred_len, hidden_dim=128, T=T).to(device)
        model.load_state_dict(torch.load(f"best_snn_T{T}_H{pred_len}.pt", map_location=device))
        
        # 1. Đo độ lớn Gradient truyền ngược về lớp Encoder đầu tiên
        model.train()
        model.zero_grad()
        pred, _ = model(x_train)
        loss = criterion(pred, y_train)
        loss.backward()
        enc_grad_norm = model.encoder.weight.grad.norm(2).item()
        grad_norms.append(enc_grad_norm)
        
        # 2. Đo sự thay đổi thông tin xung giữa bước đầu và bước cuối (Temporal Redundancy)
        model.eval()
        with torch.no_grad():
            B, L, C = x_test.shape
            x_flat = x_test.permute(0, 2, 1).reshape(B * C, L)
            cur_in = model.encoder(x_flat)
            mem1 = model.lif1.init_leaky()
            mem2 = model.lif2.init_leaky()
            
            spk_steps = []
            for t in range(T):
                spk1, mem1 = model.lif1(model.fc1(cur_in), mem1)
                spk2, mem2 = model.lif2(model.fc2(spk1), mem2)
                spk_steps.append(spk2)
                
            spk_tensor = torch.stack(spk_steps, dim=0) # [T, B*C, D]
            # Phương sai qua trục thời gian T: đo mức độ đa dạng thông tin theo thời gian
            if T > 1:
                var_t = spk_tensor.var(dim=0).mean().item()
                # Độ tương đồng Cosine giữa xung tại t=0 và t=T-1
                cos_sim = torch.nn.functional.cosine_similarity(spk_tensor[0], spk_tensor[-1], dim=-1).mean().item()
            else:
                var_t = 0.0
                cos_sim = 1.0
                
            mem_variances.append(var_t)
            temporal_redundancy.append(cos_sim)
            
        print(f"[T={T:2d}] Encoder Grad Norm: {enc_grad_norm:.5f} | Temporal Var: {var_t:.5f} | Cosine(t=0, t=T-1): {cos_sim:.4f}")

    # Vẽ biểu đồ chẩn đoán 2 mặt
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))
    
    ax1.plot([str(t) for t in T_values], grad_norms, marker="o", color="purple", linewidth=2)
    ax1.set_title("Suy giảm Gradient về lớp Encoder theo T")
    ax1.set_xlabel("Số bước thời gian (T)")
    ax1.set_ylabel("L2 Norm của Gradient")
    ax1.grid(True, linestyle="--", alpha=0.5)
    
    ax2.plot([str(t) for t in T_values[1:]], temporal_redundancy[1:], marker="s", color="darkorange", linewidth=2)
    ax2.set_title("Độ dư thừa thông tin xung: Cosine(S[0], S[T-1])")
    ax2.set_xlabel("Số bước thời gian (T)")
    ax2.set_ylabel("Độ tương đồng Cosine (Càng gần 1 = Càng lặp lại)")
    ax2.grid(True, linestyle="--", alpha=0.5)
    
    plt.tight_layout()
    plt.savefig(f"tsp_diagnosis_H{pred_len}.png", dpi=300)
    print(f"Đã lưu biểu đồ chẩn đoán tại tsp_diagnosis_H{pred_len}.png")

if __name__ == "__main__":
    diagnose_models(pred_len=720)