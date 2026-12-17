**Rà soát repository**

Phạm vi: README, lộ trình, seminar chính, mã Python, các split/config mẫu, CSV kết quả và SVG. Theo yêu cầu, giữ nguyên và không rà soát nội dung `SEMINAR_KIEN_THUC_MO_RONG.md` trong lần này.

**Các điểm đã sửa**

| Vấn đề | Điều chỉnh |
|---|---|
| Nhiều bản seminar gây khó xác định bản hiện hành | Xóa `SEMINAR_20_PHUT.md`; README dẫn tới bản seminar chính có bố cục bốn phần |
| Cách diễn đạt có thể làm hiểu đã có mã Java | Nêu rõ Java/XML là hướng triển khai; hiện chỉ có tài liệu và mã Python khởi đầu |
| Baseline sớm chưa có lịch lấy validation rõ ràng | Thu ít nhất phiên đầu P05/P06 trước baseline, không dùng người test để bù dữ liệu |
| Dữ liệu có thể bị chuẩn hóa hai lần hoặc thiếu metadata | JSONL lưu tọa độ ảnh MediaPipe; chuẩn hóa trong `feature()`; bắt buộc condition và kết quả landmark rõ ràng |
| Android có thể lấy nhầm ngưỡng Keras cho file TFLite đã tối ưu | Hướng dẫn đọc calibration khớp SHA256 của đúng model, giữ metadata đặc trưng/nhãn đi kèm |
| Gộp mẫu âm dưới tên dễ nhầm | Dùng `negative_false_accept_rate` cho tổng; giữ hai tỷ lệ riêng cho tư thế lạ và no-hand |
| Nhầm giữa có landmark và tạo được vector hợp lệ | Xuất `known_landmark_presence_rate` và `known_valid_feature_rate` riêng |
| Baseline raw và chuẩn hóa có thể nhận tập mẫu suy biến khác nhau | Cùng loại vector suy biến ở cả hai, vẫn giữ lượt thất bại trong thống kê toàn hệ thống |
| Báo cáo nhóm chỉ có mẫu âm bị lỗi | Trả chỉ số âm bình thường, chỉ số không có mẫu số là null |
| Confusion matrix có thêm một hàng không có nghĩa | Chuẩn hóa thành 10 hàng × 11 cột, ghi tên nhãn và cột từ chối |
| Ngưỡng đồng điểm có thể chọn từ chối toàn bộ | Ưu tiên tỷ lệ nhận đúng chữ hỗ trợ khi cùng điểm mục tiêu |
| Đầu ra sai shape hoặc NaN có thể làm hỏng thống kê | Kiểm tra đúng một hàng/10 điểm cho mỗi mẫu và giá trị điểm hợp lệ trước khi tính chỉ số |
| Tổng hợp run có thể trộn dữ liệu người khác nhau hoặc che thiếu fold | Kiểm tra split/tập người; trường complete yêu cầu đủ ba fold và ba seed theo giao thức |
| Freeze môi trường trước khi xác minh stack đầy đủ | Chuyển hướng dẫn lưu lockfile tới sau train/conversion/evaluate thành công |
| Bảng kết quả thiếu hàng baseline cuối để so lượng tử hóa | Bổ sung `FINAL_FP32` riêng với E3 |
| “Offline” chưa nêu điều kiện runtime | Phân biệt chạy khi tài nguyên đã sẵn có với cài mới, mở lần đầu không có mạng |

Macro-F1 vẫn tính cố định trên 10 lớp. Báo cáo thêm số mẫu từng lớp để tránh diễn giải sai các nhóm thiếu lớp. Schema chỉ số có thay đổi tên và kích thước ma trận như bảng trên; báo cáo cũ cần chạy lại trước khi so với báo cáo mới.

**Giới hạn còn lại**

- Chưa có dataset tự thu, classifier đã huấn luyện hoặc project Android Java để kiểm thử trên máy thật.
- Dependency huấn luyện/chuyển đổi chưa khóa bằng một môi trường đầy đủ đã xác minh. Không tạo lockfile hoặc số liệu accuracy/latency giả định như kết quả thật.
- CV dùng để chọn mô hình; hai người test chỉ hỗ trợ kết luận thử nghiệm quy mô nhỏ. Ngưỡng softmax không bảo đảm nhận biết mọi tư thế lạ.
- Công cụ tổng hợp kiểm tra tập người/split; người chạy vẫn phải giữ nguyên phiên bản dataset, cấu hình huấn luyện và mã giữa các phép so sánh. Chưa có công cụ quản lý phiên bản dataset tự động.

Bằng chứng kiểm thử và lệnh tái lập: [VERIFICATION.md](VERIFICATION.md). Lộ trình triển khai: [LO_TRINH.md](LO_TRINH.md).
