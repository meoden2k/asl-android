# asl-android

Tìm hiểu triển khai mô hình học máy trên Android bằng TensorFlow Lite/LiteRT, minh họa qua nhận diện một tập chữ cái ASL tĩnh. Hướng triển khai: **Java + XML cho Android**, **Python cho dữ liệu và mô hình**.

## Trạng thái và phạm vi

Repository hiện gồm tài liệu seminar, lộ trình nghiên cứu và mã Python khởi đầu. Chưa có ứng dụng Android, dataset tự thu hoặc mô hình đã huấn luyện được xác minh. Thư mục `android/` sẽ được tạo khi bắt đầu triển khai ứng dụng.

Phạm vi đề xuất: 10 chữ **A, B, C, D, F, I, L, O, V, Y**, chưa dịch chuỗi ký hiệu thành câu.

```text
Camera → MediaPipe lấy điểm tay → Chuẩn hóa
       → Bộ phân loại chạy bằng LiteRT → Hiển thị chữ hoặc chờ
```

## Tài liệu

- [Seminar 20 phút](docs/seminar.md): bố cục bốn phần, từ bài toán đến triển khai Android và đánh giá.
- [Lộ trình nghiên cứu](docs/roadmap.md): dữ liệu, giao thức thí nghiệm, hướng dẫn huấn luyện và tích hợp Java.

## Cấu trúc

```text
asl-android/
├── README.md
├── .gitignore
├── .python-version
├── docs/
│   ├── seminar.md
│   ├── roadmap.md
│   └── assets/
├── ml/
│   ├── __init__.py
│   ├── train_landmarks.py
│   ├── summarize_runs.py
│   ├── requirements*.txt
│   ├── results.template.csv
│   └── configs/
│       ├── splits.example.json
│       └── cv_splits/
└── tests/
    ├── __init__.py
    └── test_evaluation.py
```

`data/` chứa dữ liệu cục bộ; `runs/` chứa model và kết quả thí nghiệm. Hai thư mục này được Git bỏ qua. Không đưa dữ liệu cá nhân, thông tin đăng nhập hoặc model chưa được phép chia sẻ vào repository.

## Chạy kiểm thử

Chạy các lệnh từ **thư mục gốc repository**:

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r ml/requirements-tests.txt
python3 -m unittest discover -s tests -t . -v
```

Bộ kiểm thử dùng dữ liệu/điểm mô hình tổng hợp để kiểm tra chuẩn hóa, chia dữ liệu theo người, ngưỡng từ chối, thống kê đánh giá và tổng hợp fold/seed. Có 19 kiểm thử; chúng không đo accuracy ASL hoặc hiệu năng Android.

Phần kiểm thử nhẹ đã chạy trên Python 3.14.4, NumPy 2.5.5 và scikit-learn 1.10.0. Chưa xác minh tích hợp TensorFlow, LiteRT, Quantizer hoặc build ứng dụng Android trong môi trường này.

## Huấn luyện và đánh giá

Profile đề xuất cho stack ML đầy đủ là **Python 3.12**, được ghi tại `.python-version` ở thư mục gốc. Các nhóm dependency:

| File | Mục đích |
|---|---|
| `ml/requirements.txt` | Huấn luyện bằng TensorFlow |
| `ml/requirements-eval.txt` | Thêm runtime Python để đánh giá TFLite |
| `ml/requirements-quantize.txt` | Thêm công cụ lượng tử hóa |
| `ml/requirements-tests.txt` | Kiểm thử nhẹ, không cần TensorFlow |

Xem tùy chọn dòng lệnh sau khi cài các dependency cần thiết:

```bash
python3 -m ml.train_landmarks --help
python3 -m ml.summarize_runs --help
```

Schema JSONL và lệnh chạy từng bước nằm trong [lộ trình](docs/roadmap.md). Classifier có 10 nhãn chữ; `__unknown__` và `__no_hand__` dùng cho hiệu chỉnh/đánh giá, không phải hai lớp bổ sung. Mỗi trial cần `condition` và trường `landmarks` rõ ràng; dùng `null` khi không có điểm tay.

Các split mẫu nằm trong `ml/configs/`. Ghi kết quả theo `ml/results.template.csv`; giữ metadata đầu vào, thứ tự nhãn và calibration khớp model khi đưa lên Android.

Dependency huấn luyện/chuyển đổi chưa có lockfile cho một môi trường đầy đủ đã xác minh. Chỉ khóa phiên bản sau khi chạy thành công huấn luyện, chuyển đổi và đánh giá trên validation. Nguồn tài liệu và vị trí áp dụng được liệt kê trong tài liệu seminar và lộ trình.
