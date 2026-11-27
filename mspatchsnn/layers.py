import torch
import torch.nn as nn


class SurrogateHeaviside(torch.autograd.Function):
    """Hàm phát xung Heaviside với đạo hàm thay thế ArcTan thuần PyTorch."""
    @staticmethod
    def forward(ctx, x, alpha=2.0):
        ctx.save_for_backward(x)
        ctx.alpha = alpha
        return (x >= 0.0).to(x.dtype)

    @staticmethod
    def backward(ctx, grad_output):
        (x,) = ctx.saved_tensors
        alpha = ctx.alpha
        # Đạo hàm của (1/pi) * arctan(pi * alpha * x) + 0.5
        grad_x = grad_output / (1.0 + (torch.pi * alpha * x) ** 2)
        return grad_x, None


class RevIN(nn.Module):
    """Reversible Instance Normalization (Kim et al., ICLR 2022)."""
    def __init__(self, num_features: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.affine_weight = nn.Parameter(torch.ones(1, 1, num_features))
        self.affine_bias = nn.Parameter(torch.zeros(1, 1, num_features))

    def norm(self, x: torch.Tensor):
        mean = x.mean(dim=1, keepdim=True).detach()
        stdev = torch.sqrt(x.var(dim=1, keepdim=True, unbiased=False) + self.eps).detach()
        x_norm = (x - mean) / stdev
        return x_norm * self.affine_weight + self.affine_bias, mean, stdev

    def denorm(self, x: torch.Tensor, mean: torch.Tensor, stdev: torch.Tensor):
        x_unnorm = (x - self.affine_bias) / (self.affine_weight + self.eps)
        return x_unnorm * stdev + mean


class MultiScalePLIF(nn.Module):
    """
    Nơ-ron LIF đa thang đo thời gian với hằng số suy giảm học được theo từng kênh.
    Hỗ trợ đóng băng tham số beta thành hằng số tĩnh (freeze_beta) khi triển khai biên.
    """
    def __init__(self, hidden_dim: int, T: int, threshold: float = 1.0, alpha: float = 2.0):
        super().__init__()
        self.T = T
        self.threshold = threshold
        self.alpha = alpha
        
        init_betas = torch.linspace(0.5, 0.99, hidden_dim)
        init_w = torch.log(init_betas / (1.0 - init_betas))
        self.w_beta = nn.Parameter(init_w)
        self.register_buffer("cached_beta", None)

    def freeze_dynamics(self):
        """Tính trước hằng số suy giảm beta để loại bỏ phép tính Sigmoid lúc suy luận."""
        with torch.no_grad():
            self.cached_beta = torch.sigmoid(self.w_beta).unsqueeze(0)

    def forward(self, x_seq: torch.Tensor) -> torch.Tensor:
        # x_seq: [T, B*C, D]
        if not self.training and self.cached_beta is not None:
            beta = self.cached_beta
        else:
            beta = torch.sigmoid(self.w_beta).unsqueeze(0)

        mem = torch.zeros_like(x_seq[0])
        spk_list = []

        for t in range(self.T):
            mem = beta * mem + x_seq[t]
            if self.training:
                spk = SurrogateHeaviside.apply(mem - self.threshold, self.alpha)
            else:
                # Phép so sánh nhị phân thuần túy tương thích ONNX / ARM CPU
                spk = (mem >= self.threshold).to(x_seq.dtype)
            # Soft reset
            mem = mem - spk * self.threshold
            spk_list.append(spk)

        return torch.stack(spk_list, dim=0)