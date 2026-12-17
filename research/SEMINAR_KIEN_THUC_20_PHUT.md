**Triển khai mô hình học máy trên Android bằng TensorFlow Lite, minh họa qua nhận diện chữ cái ASL**

Bài nói đi theo một câu hỏi: **“Từ mô hình đã học, làm thế nào tạo ra ứng dụng Android nhận diện ký hiệu qua camera?”**

Bố cục gồm bốn phần theo nội dung, không phụ thuộc số người trình bày hay số slide. Các khái niệm chỉ được giải thích ở bước cần dùng. TensorFlow Lite hiện có tên LiteRT; dùng “LiteRT” cho runtime và “.tflite” cho file mô hình [1].

Hướng triển khai minh họa: ứng dụng Android viết bằng **Java**, giao diện XML; phần huấn luyện và chuyển đổi mô hình dùng **Python**.

| Phần | Thời lượng | Vai trò trong bài nói |
|---|---|---|
| 1. Bài toán và mục tiêu | 3 phút | Cho người nghe biết ứng dụng làm gì và vì sao chạy trên điện thoại |
| 2. Giải pháp tổng thể | 4 phút | Giải thích ứng dụng dùng mô hình nào và dữ liệu đi qua đâu |
| 3. Đưa mô hình lên Android | 8 phút | Trình bày hành trình chuyển đổi, tích hợp và vận hành |
| 4. Vấn đề thực tế và đánh giá | 3 phút | Chỉ ra điều kiện để ứng dụng hoạt động đúng và dùng được |

Tổng 18 phút nội dung, còn 2 phút dự phòng hoặc trao đổi ngắn. Đây là seminar tìm hiểu; các ví dụ chưa phải kết quả huấn luyện hoặc Android đã được xác minh.

Nếu tổng 20 phút phải gồm **5 phút hỏi đáp**, dùng lịch **3–3–6–3 phút** cho bốn phần. Rút phần 2 từ 4 xuống 3 phút bằng cách giữ sơ đồ và vai trò các thành phần; rút bước B từ 4 xuống 2 phút bằng cách dùng hai sơ đồ dưới đây, chỉ nêu một câu cho mỗi lỗi. Khi đó phần 3 gồm A/B/C = 2/2/2 phút. Câu hỏi chuẩn bị trước xem [phụ lục hỏi đáp](SEMINAR_KIEN_THUC_MO_RONG.md).

**1. Bài toán và mục tiêu — 3 phút**

Mở bằng tình huống: người dùng giơ ký hiệu B trước camera và muốn thấy chữ B trên màn hình. Một mô hình nhận đúng ảnh trên máy tính chưa tự tạo thành ứng dụng: vẫn cần camera, chuẩn bị dữ liệu, chạy dự đoán và giao diện.

Phạm vi minh họa là một tập chữ cái ASL tĩnh. Nhận diện từ có chuyển động hoặc dịch câu là những bài toán rộng hơn, không cần đi sâu trong buổi này.

Ứng dụng chọn xử lý trên điện thoại: khi model/runtime và tài nguyên đã có, phần suy luận có thể chạy không cần mạng và ảnh không phải gửi lên server trong thiết kế này. Đổi lại, phải cân nhắc bộ nhớ, pin và khả năng tính toán của máy.

Câu nối: “Để tạo ra trải nghiệm đó, trước hết cần nhìn toàn bộ hệ thống và xác định mô hình nằm ở đâu.”

**2. Giải pháp tổng thể — 4 phút**

```mermaid
flowchart LR
    A[Camera] --> B[MediaPipe lấy điểm tay]
    B --> C[Chuẩn hóa]
    C --> D[Bộ phân loại chạy bằng LiteRT]
    D --> E[Hiển thị chữ hoặc chờ]
```

Dùng ảnh B và hình 21 điểm bàn tay đặt cạnh nhau để giải thích phương án đã chọn:

- MediaPipe Hand Landmarker ước lượng điểm tay [4].
- Bộ phân loại học từ các mẫu có nhãn, nhận 63 tọa độ và trả điểm cho 10 chữ hỗ trợ.
- Ứng dụng chuẩn bị đầu vào, chạy bộ phân loại và sử dụng kết quả để cập nhật giao diện.

**63 số = 21 điểm × ba tọa độ (x, y, z).** Chuẩn hóa là lấy cổ tay làm gốc và chia tọa độ theo kích thước bàn tay để giảm ảnh hưởng của vị trí và khoảng cách; không bảo đảm loại bỏ mọi sai khác do góc nhìn hoặc điểm tay ước lượng sai.

Dữ liệu học phải đi qua cùng cách lấy điểm và chuẩn hóa dự kiến dùng trên điện thoại. Mô hình cần được kiểm tra với người chưa xuất hiện khi huấn luyện.

Khi chuyển sang Android, cần giữ ba thứ cùng nhau: **mô hình, quy tắc chuẩn bị đầu vào và cấu hình đầu ra (thứ tự nhãn, ngưỡng đã kiểm tra cho đúng model)**. Ví dụ, mô hình trả điểm thứ hai nhưng app đọc sai danh sách nhãn thì vẫn hiện sai chữ dù phép tính của mô hình đúng.

Chỉ nhắc ngắn rằng học trực tiếp từ ảnh bằng CNN là một phương án khác. Bài nói dùng landmark để đi xuyên suốt một giải pháp; không mở thêm phần khảo sát nhiều kiến trúc và dataset.

Câu nối: “Đã biết mô hình cần đầu vào và tạo đầu ra gì, chúng ta có thể đưa nó sang Android theo ba bước.”

**3. Đưa mô hình lên Android — 8 phút, phần trọng tâm**

**Bước A: Chuyển mô hình sang .tflite — khoảng 2 phút.**

```text
Mô hình TensorFlow/Keras → Converter → File .tflite
```

Converter chuyển biểu diễn mô hình để runtime thực thi [2]; đây không phải đổi đuôi file hoặc huấn luyện lại. Sau chuyển đổi, chạy cùng một mẫu đầu vào trên mô hình gốc và bản .tflite để so kết quả. Kiểm tra bước này trước khi nối camera giúp tách lỗi chuyển đổi khỏi lỗi ảnh đầu vào.

**Bước B: Kết nối mô hình với camera Android — khoảng 4 phút.**

Ứng dụng nạp các model và danh sách nhãn, chuẩn bị dữ liệu vào/ra rồi tái sử dụng cho các lượt nhận diện. CameraX cung cấp hình xem trước và frame cho phân tích [3]. Frame đi qua bước tìm điểm tay, sau đó mới tạo vector đưa vào classifier.

Điểm quan trọng là sự nhất quán: ảnh đúng chiều, tọa độ đúng quy ước và chuẩn hóa giống lúc huấn luyện. Nếu ảnh phản chiếu hoặc công thức khác, mô hình có thể nhận dữ liệu khác với điều đã học. Với tình huống “Python đúng nhưng Android sai”, hãy so cùng một mẫu ở hai nơi trước khi đổi mô hình.

**Minh họa 1 — Cùng mẫu, khác quy ước ảnh:**

```mermaid
flowchart LR
    A[Cùng một mẫu ảnh B] --> P[Python: ảnh đúng quy ước]
    A --> X[Android: ảnh xoay hoặc lật khác]
    P --> V[Vector tham chiếu]
    X --> W[Vector có thể khác]
    V -. Đối chiếu trước khi đổi model .-> W
```

Lời giải thích: “Cần đưa ảnh và cách xử lý về cùng quy ước, rồi so đầu vào. Nhận sai ở bước này chưa chứng minh mô hình học kém.”

**Minh họa 2 — Ưu tiên ảnh mới khi xử lý không kịp:**

```mermaid
flowchart LR
    A[F1 đang xử lý] --> B[F4 mới nhất: xử lý tiếp]
    C[F2 đang chờ] --> D[F3 thay F2]
    D --> E[F4 thay F3]
    E --> B
```

Giả sử F2, F3, F4 lần lượt tới khi F1 vẫn đang xử lý: chỉ giữ frame mới nhất trong vùng chờ, thay vì xếp hàng toàn bộ ảnh cũ [3]. Không hủy F1 đang chạy. Lời giải thích: “Kết quả cần bám động tác hiện tại; không nhất thiết phân tích mọi frame.” Không đọc API, dependency hoặc mã Java trên slide chính.

**Bước C: Chạy dự đoán và hiển thị kết quả — khoảng 2 phút.**

Classifier trả điểm theo thứ tự nhãn đã lưu. Ví dụ giả định: B có điểm 0,75, vượt ngưỡng minh họa 0,70 thì hiển thị B; chưa đạt thì có thể chờ thêm. Điểm cao không bảo đảm dự đoán đúng.

Khi tay rời khung hình, phải xóa nhãn cũ. Khi chuyển tư thế, có thể yêu cầu nhãn ổn định trong một khoảng ngắn để tránh nhấp nháy. Đây là xử lý giao diện, chưa phải học chuyển động hay dịch chuỗi ký hiệu.

Đặt hai hình cạnh nhau, dùng cùng ngưỡng minh họa 0,70:

| Hiển thị B: điểm cao nhất 0,75 | Chờ thêm: điểm cao nhất 0,45 |
|---|---|
| ![Điểm giả định vượt ngưỡng](assets/diem_vuot_nguong.svg) | ![Điểm giả định dưới ngưỡng](assets/diem_duoi_nguong.svg) |

Các điểm và ngưỡng đều giả định. Hình giải thích cách quyết định, không chứng minh mọi tư thế ngoài phạm vi đều bị từ chối.

Câu nối: “Khi các bước đã nối được với nhau, ta còn phải kiểm tra ứng dụng có nhận đúng và phản hồi đủ nhanh trong điều kiện sử dụng hay không.”

**4. Vấn đề thực tế và đánh giá — 3 phút**

| Hiện tượng | Hướng kiểm tra/cải thiện |
|---|---|
| Máy tính đúng, Android sai | Kiểm tra nhãn, chiều ảnh và cách chuẩn bị đầu vào |
| Kết quả chậm hơn động tác | Đo từng công đoạn, kiểm tra hàng đợi frame |
| Chữ nhảy hoặc giữ nhãn khi mất tay | Ổn định kết quả và reset đúng lúc |
| Đổi người hoặc ánh sáng là sai | Kiểm tra chất lượng điểm tay và mức đa dạng dữ liệu |

Đánh giá cần trả lời ba câu hỏi: **nhận đúng với người mới không, người dùng chờ bao lâu, và ứng dụng chiếm bao nhiêu tài nguyên?** Phải tính cả MediaPipe, classifier và xử lý ảnh/giao diện, không chỉ một phép chạy mô hình.

Nếu hiệu năng chưa phù hợp, dùng số đo để chọn hướng cải thiện: giảm công việc xử lý ảnh, dùng mô hình nhỏ hơn hoặc thử lượng tử hóa [5]. Kiểm tra lại chất lượng sau thay đổi; chưa có số đo thì chưa khẳng định công đoạn nào là nút thắt.

Khép lại bằng cùng ví dụ chữ B:

```text
Mô hình đã học → Chuyển đổi → Kết nối camera → Dự đoán → Hiển thị
```

Lời kết: “Đưa mô hình lên Android là nối đúng mô hình với dữ liệu và trải nghiệm sử dụng. Cần giữ đầu vào nhất quán, kiểm tra từng bước và đánh giá toàn bộ ứng dụng trên thiết bị thật.”

**Nguồn theo vị trí sử dụng**

| Nguồn | Dùng ở đâu |
|---|---|
| [1. LiteRT migration](https://developers.google.com/edge/litert/migration) | Tên gọi và runtime, phần 1–3 |
| [2. Convert TensorFlow models](https://developers.google.com/edge/litert/conversion/tensorflow/convert_tf) | Chuyển mô hình, phần 3 bước A |
| [3. CameraX image analysis](https://developer.android.com/media/camera/camerax/analyze) | Camera và xử lý frame, phần 3 bước B |
| [4. Hand Landmarker](https://developers.google.com/edge/mediapipe/solutions/vision/hand_landmarker) | Giải pháp lấy điểm tay, phần 2 |
| [5. Model optimization](https://developers.google.com/edge/litert/quantization/model_optimization) | Hướng tối ưu, phần 4 |

Chi tiết thực nghiệm: [LO_TRINH.md](LO_TRINH.md). Kiến thức nền: [bản khảo sát khái niệm](SEMINAR_KIEN_THUC_MO_RONG.md). Số người trình bày và số slide không quyết định bố cục nội dung này.
