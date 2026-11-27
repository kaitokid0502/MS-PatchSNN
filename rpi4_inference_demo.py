import os
import time
import psutil
import numpy as np
import onnxruntime as ort


def run_rpi4_benchmark(onnx_model_path="ms_patchsnn_H720_T4.onnx", seq_len=96, num_channels=7, n_runs=500):
    process = psutil.Process(os.getpid())
    mem_before = process.memory_info().rss / (1024 * 1024)

    # Tối ưu số luồng cho 4 nhân ARM Cortex-A72 của Raspberry Pi 4
    sess_options = ort.SessionOptions()
    sess_options.intra_op_num_threads = 4
    sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

    session = ort.InferenceSession(onnx_model_path, sess_options, providers=["CPUExecutionProvider"])
    mem_after = process.memory_info().rss / (1024 * 1024)

    # Giả lập tín hiệu cảm biến thời gian thực [Batch=1, Seq_Len=96, Channels=7]
    sensor_window = np.random.randn(1, seq_len, num_channels).astype(np.float32)

    # Warmup CPU cache
    for _ in range(30):
        _ = session.run(None, {"input_series": sensor_window})

    # Đo độ trễ suy luận thực tế trên ARM Cortex-A72
    latencies = []
    for _ in range(n_runs):
        t0 = time.perf_counter()
        forecast = session.run(None, {"input_series": sensor_window})[0]
        latencies.append((time.perf_counter() - t0) * 1000.0)

    latencies = np.array(latencies)
    print(f"=== KẾT QUẢ THỰC NGHIỆM TRÊN RASPBERRY PI 4 ===")
    print(f"Kích thước file mô hình ONNX : {os.path.getsize(onnx_model_path) / 1024:.1f} KB")
    print(f"RAM tiêu thụ bởi mô hình     : {mem_after - mem_before:.2f} MB (Tổng RSS: {mem_after:.2f} MB)")
    print(f"Độ trễ trung bình (Mean)     : {np.mean(latencies):.3f} ms")
    print(f"Độ trễ phân vị 99% (P99)     : {np.percentile(latencies, 99):.3f} ms")
    print(f"Thông lượng (Throughput)     : {1000.0 / np.mean(latencies):.1f} mẫu/giây")
    print(f"Kích thước đầu ra dự báo     : {forecast.shape} (720 bước tương lai cho 7 kênh)")


if __name__ == "__main__":
    run_rpi4_benchmark()