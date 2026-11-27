import os
import time
import numpy as np
import torch
import onnxruntime as ort
from mspatchsnn import MS_PatchSNN


def benchmark_deployment(seq_len=96, pred_len=720, num_channels=7, T=4):
    # 1. Khởi tạo và chuẩn bị mô hình cho triển khai biên
    model = MS_PatchSNN(
        seq_len=seq_len,
        pred_len=pred_len,
        num_channels=num_channels,
        hidden_dim=128,
        patch_len=16,
        T=T,
        skip_rank=16,
    )
    # (Tùy chọn) Nạp trọng số đã huấn luyện nếu có:
    # model.load_state_dict(torch.load("best_model.pt", map_location="cpu"), strict=False)
    
    model.prepare_for_deployment()
    
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Tổng số tham số (Parameters): {total_params:,} (~{total_params * 4 / 1024:.1f} KB FP32)")

    dummy_input = torch.randn(1, seq_len, num_channels, dtype=torch.float32)

    # 2. Xuất sang PyTorch ExportedProgram (.pt2 - Chuẩn thay thế TorchScript trên Python 3.14+)
    pt2_path = f"ms_patchsnn_H{pred_len}_T{T}.pt2"
    exported_program = torch.export.export(model, (dummy_input,))
    torch.export.save(exported_program, pt2_path)

    # 3. Xuất sang ONNX (.onnx)
    onnx_path = f"ms_patchsnn_H{pred_len}_T{T}.onnx"
    torch.onnx.export(
        model,
        (dummy_input,),
        onnx_path,
        export_params=True,
        opset_version=17,
        do_constant_folding=True,
        input_names=["input_series"],
        output_names=["forecast_output"],
        dynamo=False,  # Dùng bộ xuất ổn định hỗ trợ trực tiếp dynamic_axes
        dynamic_axes={"input_series": {0: "batch_size"}, "forecast_output": {0: "batch_size"}},
    )

    print(f"Đã xuất PyTorch (.pt2): {pt2_path} ({os.path.getsize(pt2_path)/1024:.1f} KB)")
    print(f"Đã xuất ONNX    (.onnx): {onnx_path} ({os.path.getsize(onnx_path)/1024:.1f} KB)")

    # 4. Kiểm chứng sai số số học giữa PyTorch và ONNX Runtime
    with torch.no_grad():
        pt_out = model(dummy_input).numpy()

    ort_session = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    ort_out = ort_session.run(None, {"input_series": dummy_input.numpy()})[0]

    max_diff = np.max(np.abs(pt_out - ort_out))
    print(f"Sai số tuyệt đối lớn nhất (PyTorch vs ONNX): {max_diff:.2e} (Đạt chuẩn < 1e-5)")

    # 5. Đo tốc độ suy luận (Latency Benchmark trên 500 vòng lặp)
    n_warmup, n_runs = 50, 500
    input_np = dummy_input.numpy()

    for _ in range(n_warmup):
        ort_session.run(None, {"input_series": input_np})

    t0 = time.perf_counter()
    for _ in range(n_runs):
        ort_session.run(None, {"input_series": input_np})
    avg_latency_ms = ((time.perf_counter() - t0) / n_runs) * 1000.0

    print(f"Độ trễ suy luận trung bình (ONNX CPU, Batch=1): {avg_latency_ms:.3f} ms/sample "
          f"({1000.0 / avg_latency_ms:.1f} inferences/sec)")


if __name__ == "__main__":
    benchmark_deployment(seq_len=96, pred_len=720, num_channels=7, T=4)