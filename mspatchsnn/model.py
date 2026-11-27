import torch
import torch.nn as nn
import torch.nn.functional as F
from .layers import RevIN, MultiScalePLIF


class MS_PatchSNN(nn.Module):
    """
    Multi-Scale Patching Spiking Neural Network (MS-PatchSNN)
    Giải quyết Nghịch lý Mở rộng Bước thời gian (TSP) cho Dự đoán Chuỗi thời gian Dài hạn.
    """
    def __init__(
        self,
        seq_len: int = 96,
        pred_len: int = 720,
        num_channels: int = 7,
        hidden_dim: int = 128,
        patch_len: int = 16,
        T: int = 4,
        skip_rank: int = 16,
    ):
        super().__init__()
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.num_channels = num_channels
        self.hidden_dim = hidden_dim
        self.patch_len = patch_len
        self.T = T
        self.skip_rank = skip_rank

        self.revin = RevIN(num_channels)

        # 1. Temporal Patching & Feature Encoding
        self.patch_embed = nn.Conv1d(1, hidden_dim // 2, kernel_size=patch_len, stride=patch_len)
        num_patches = seq_len // patch_len
        self.encoder = nn.Linear((hidden_dim // 2) * num_patches, hidden_dim)
        self.norm_in = nn.LayerNorm(hidden_dim)

        # 2. Khối SNN Đa thang đo
        self.fc1 = nn.Linear(hidden_dim, hidden_dim)
        self.lif1 = MultiScalePLIF(hidden_dim, T=T)

        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.lif2 = MultiScalePLIF(hidden_dim, T=T)

        # 3. Trọng số tổng hợp theo thời gian & Chuẩn hóa bước thời gian
        self.time_weights = nn.Parameter(torch.ones(T) / T)
        self.register_buffer("ts_scale", torch.tensor(float(T) ** -0.25))
        self.register_buffer("cached_w_t", None)

        # 4. Đầu giải mã & Nhánh phụ Low-Rank Linear Skip
        self.decoder = nn.Linear(hidden_dim, pred_len)
        self.skip_down = nn.Linear(seq_len, skip_rank, bias=False)
        self.skip_up = nn.Linear(skip_rank, pred_len)

    def prepare_for_deployment(self):
        """Đóng băng các tham số động học trước khi xuất sang ONNX / Raspberry Pi 4."""
        self.eval()
        self.lif1.freeze_dynamics()
        self.lif2.freeze_dynamics()
        with torch.no_grad():
            self.cached_w_t = torch.softmax(self.time_weights, dim=0).view(self.T, 1, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [Batch, Seq_Len, Channels]
        B, L, C = x.shape
        x_norm, mean, stdev = self.revin.norm(x)

        # Channel-Independence: [B * C, L]
        x_ci = x_norm.permute(0, 2, 1).reshape(B * C, L)

        # Nhánh xu hướng hạng thấp (Low-Rank Linear Skip)
        trend_out = self.skip_up(self.skip_down(x_ci))

        # Trích xuất đặc trưng Patch
        patches = self.patch_embed(x_ci.unsqueeze(1)).flatten(1)
        feat = self.norm_in(F.gelu(self.encoder(patches)))

        # Tạo chuỗi dòng điện đầu vào đã chuẩn hóa biên độ theo T
        cur_seq = (feat * self.ts_scale).unsqueeze(0).repeat(self.T, 1, 1)

        # Lan truyền qua 2 khối SNN với kết nối tắt bảo toàn xung
        spk1 = self.lif1(self.fc1(cur_seq))
        spk2 = self.lif2(self.fc2(spk1))
        spk_out = spk1 + spk2

        # Tổng hợp xung có trọng số theo trục thời gian
        if not self.training and self.cached_w_t is not None:
            w_t = self.cached_w_t
        else:
            w_t = torch.softmax(self.time_weights, dim=0).view(self.T, 1, 1)

        agg_spk = (spk_out * w_t).sum(dim=0)

        # Giải mã và khôi phục phân phối gốc
        out = self.decoder(agg_spk) + trend_out
        out = out.reshape(B, C, self.pred_len).permute(0, 2, 1)
        out = self.revin.denorm(out, mean, stdev)
        return out