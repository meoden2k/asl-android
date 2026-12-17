# asl-android

Tìm hiểu triển khai mô hình học máy trên Android bằng TensorFlow Lite/LiteRT, minh họa qua nhận diện một tập chữ cái ASL tĩnh.

Ngôn ngữ triển khai dự kiến: **Java và giao diện XML cho ứng dụng Android**; **Python cho dữ liệu, huấn luyện, chuyển đổi và đánh giá mô hình**.

## Trạng thái

Repository hiện gồm tài liệu seminar, lộ trình nghiên cứu và mã Python khởi đầu cho huấn luyện/đánh giá. Chưa có ứng dụng Android, dataset tự thu hoặc mô hình đã huấn luyện được xác minh. Các con số minh họa trong tài liệu không phải kết quả thực nghiệm.

## Hướng tiếp cận

```text
Camera → MediaPipe lấy điểm tay → Chuẩn hóa
       → Bộ phân loại chạy bằng LiteRT → Hiển thị chữ hoặc chờ
```

Phạm vi đề xuất: 10 chữ cái ASL tĩnh **A, B, C, D, F, I, L, O, V, Y**. Hệ thống minh họa không thực hiện dịch chuỗi ký hiệu thành câu.

## Tài liệu

- [Nội dung seminar 20 phút](research/SEMINAR_KIEN_THUC_20_PHUT.md): bố cục bốn phần, từ bài toán đến triển khai và đánh giá Android.
- [Lộ trình nghiên cứu](research/LO_TRINH.md): dữ liệu, baseline, các phép so sánh và hướng triển khai.
- [Kiến thức nền và phụ lục](research/SEMINAR_KIEN_THUC_MO_RONG.md).
- [Phạm vi kiểm tra mã](research/VERIFICATION.md).
- [Kết quả rà soát repository](research/REVIEW.md).

## Mã khởi đầu

| File | Công dụng |
|---|---|
| `research/train_landmarks.py` | Huấn luyện, xuất TFLite, chọn ngưỡng trên validation và đánh giá |
| `research/summarize_runs.py` | Tổng hợp thống kê theo cấu hình, nhóm người và seed |
| `research/splits.example.json` | Ví dụ chia train/validation/test theo người |
| `research/cv_splits/` | Ba fold trên tập người phát triển |
| `research/results.template.csv` | Mẫu ghi kết quả thực nghiệm |

Mỗi dòng dữ liệu JSONL tương ứng một lượt tạo tư thế độc lập. Schema và các lệnh huấn luyện nằm trong [lộ trình](research/LO_TRINH.md). Không đưa dữ liệu cá nhân, model tải ngoài hoặc dữ liệu chưa được phép chia sẻ vào repository.

Classifier có 10 nhãn chữ. `__unknown__` và `__no_hand__` là nhãn đánh giá/hiệu chỉnh, không phải hai lớp bổ sung trong mô hình. Mỗi lượt cần ghi rõ `condition` và trường `landmarks`; dùng `null` khi không tạo được điểm tay. Dùng calibration gắn đúng file `.tflite` khi đưa ngưỡng nhận diện sang Android.

## Chạy kiểm thử logic đánh giá

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r research/requirements-tests.txt
python3 -m unittest discover -s research -p test_evaluation.py -v
```

Các kiểm thử dùng dữ liệu/điểm mô hình tổng hợp; không đo độ chính xác ASL hoặc hiệu năng Android.

## Môi trường huấn luyện

Profile đề xuất là Python 3.12. Các dependency đầy đủ nằm trong `research/requirements-quantize.txt`; gói huấn luyện và đánh giá được tách trong các file requirements tương ứng. Chưa có lockfile cho stack đầy đủ đã xác minh; cần kiểm tra tương thích, chạy thử huấn luyện/chuyển đổi rồi mới khóa phiên bản. Xem [hướng dẫn môi trường](research/LO_TRINH.md).

Nguồn tài liệu và vị trí áp dụng được liệt kê trong tài liệu seminar và lộ trình.
