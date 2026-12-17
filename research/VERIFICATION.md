**Phạm vi kiểm tra mã**

Đã chạy kiểm thử hồi quy bằng dữ liệu/điểm mô hình tổng hợp trong môi trường tạm, Python 3.14.4, NumPy 2.5.5 và scikit-learn 1.10.0. Không cài hoặc dùng TensorFlow, LiteRT, Quantizer trong lần kiểm thử này.

Lệnh tái lập phần kiểm tra nhẹ sau khi cài `requirements-tests.txt`:

```bash
python3 -m unittest discover -s research -p test_evaluation.py -v
```

Mười chín kiểm thử hồi quy được liệt kê trong `test_evaluation.py`, gồm:

- Ngưỡng không bị ảnh hưởng khi thêm no-hand; ngưỡng đồng điểm ưu tiên nhận đúng chữ hỗ trợ.
- Mất landmark hoặc vector suy biến vẫn là thất bại toàn hệ thống; tách tỷ lệ có điểm tay và tỷ lệ vector hợp lệ.
- Thống kê theo người/bối cảnh, cả nhóm chỉ chứa mẫu âm; ma trận 10×11 có cột từ chối.
- Chuẩn hóa trên landmark tổng hợp; kiểm tra kích thước ảnh, trường dữ liệu, split và điểm dự đoán không hợp lệ.
- Evaluate mặc định val; calibration và so Keras/TFLite không được chạy trên test.
- Tổng hợp ba seed, đánh dấu thiếu fold và không trộn các tập người khác nhau; nhận biết bộ ba fold đầy đủ.

Các kiểm thử đã chạy qua trong môi trường nhẹ nêu trên. Chưa kiểm thử tích hợp việc nạp model/calibration qua TensorFlow hoặc LiteRT.

Các bài kiểm tra này không chứng minh accuracy ASL, chất lượng nhãn, hiệu quả từ chối ký hiệu ngoài phạm vi, khả năng chuyển đổi TFLite hoặc hiệu năng Android. Các công đoạn đó vẫn phải thực nghiệm theo LO_TRINH.md. Python 3.12 là profile đề xuất cho stack đầy đủ, chưa phải môi trường đã được xác minh tại đây.
