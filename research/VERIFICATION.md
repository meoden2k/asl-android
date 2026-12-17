**Phạm vi kiểm tra mã cho lần cập nhật seminar**

Đã chạy kiểm thử hồi quy bằng dữ liệu/điểm mô hình tổng hợp trong môi trường tạm, Python 3.14.4, NumPy 2.5.5 và scikit-learn 1.10.0. Không cài hoặc dùng TensorFlow, LiteRT, Quantizer trong lần kiểm thử này.

Lệnh tái lập phần kiểm tra nhẹ sau khi cài `requirements-tests.txt`:

```bash
python3 -m unittest discover -s research -p test_evaluation.py -v
```

Chín kiểm thử hồi quy đã qua: ngưỡng không bị ảnh hưởng khi thêm mẫu no-hand; lượt mất landmark vẫn là thất bại của pipeline và thống kê theo người/bối cảnh; chuẩn hóa bất biến với tịnh tiến và tỷ lệ dương trên landmark tổng hợp; so output chỉ trên lượt có landmark; evaluate mặc định val, test cần chỉ định; calibration không được chạy trên test; so Keras/TFLite không chạy trên test; calibration cần có tư thế ngoài phạm vi; tổng hợp ba seed. Chưa kiểm thử tích hợp việc nạp model/calibration qua TensorFlow hoặc LiteRT.

Các bài kiểm tra này không chứng minh accuracy ASL, chất lượng nhãn, hiệu quả từ chối ký hiệu ngoài phạm vi, khả năng chuyển đổi TFLite hoặc hiệu năng Android. Các công đoạn đó vẫn phải thực nghiệm theo LO_TRINH.md. Python 3.12 là profile đề xuất cho stack đầy đủ, chưa phải môi trường đã được xác minh tại đây.
