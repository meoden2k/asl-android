**Bản hiện hành cho mục tiêu chia sẻ kiến thức:** [SEMINAR_KIEN_THUC_20_PHUT.md](SEMINAR_KIEN_THUC_20_PHUT.md). Bản đó trình bày việc đưa mô hình lên Android bằng TensorFlow Lite/LiteRT qua ứng dụng nhận diện ký hiệu; khái niệm được giải thích tại bước cần dùng. Nội dung bên dưới là dàn ý báo cáo tiến độ trước khi điều chỉnh, giữ để tham khảo khi cần báo cáo thực nghiệm.

**Seminar tiến độ tìm hiểu — khoảng 20 phút, bản tham khảo cũ**

Đề tài: “Tìm hiểu triển khai nhận diện một tập chữ cái ASL tĩnh trên Android bằng đặc trưng bàn tay và LiteRT”.

Mục tiêu buổi này: cho thấy nhóm đã xác định bài toán, đối chiếu các lựa chọn, hiểu luồng xử lý và thiết kế được cách kiểm chứng. Chưa có số liệu ASL hoặc demo Android đã được xác minh trong workspace. Nội dung dưới đây là dàn ý và ghi chú trình bày, chưa phải file PowerPoint.

**Thông điệp xuyên suốt**

“Nhóm đang tìm hiểu một pipeline nhận diện chữ cái ASL trên Android. Hướng đề xuất dùng điểm bàn tay và bộ phân loại nhỏ. Phần cần thực nghiệm tiếp theo là kiểm tra dữ liệu từ camera, khả năng dùng với người mới và chi phí của toàn pipeline.”

Trước khi nói “nhóm đã đọc/đã làm”, từng thành viên phải xác nhận đã thực sự đọc nguồn hoặc chạy công đoạn tương ứng. Tài liệu và mã được chuẩn bị không tự chứng minh nhóm đã hoàn thành triển khai.

**Lịch nội dung: 19 phút và 1 phút dự phòng**

| Slide | Thời gian | Nội dung chính | Hình/bảng nên đặt |
|---|---|---|---|
| 1 | 0:45 | Bài toán và mục tiêu buổi tiến độ | Một ví dụ tư thế → nhãn, ghi rõ minh họa |
| 2 | 1:15 | Phạm vi: 10 chữ tĩnh, một tay, Android | Tập nhãn và phần ngoài phạm vi |
| 3 | 2:00 | Khảo sát Sign MNIST, WLASL, How2Sign | Bảng dữ liệu/đầu vào/đầu ra/độ phù hợp |
| 4 | 2:00 | Các cách tiếp cận và lý do chọn landmark | Bảng CNN, landmark+tuyến tính/MLP, mô hình chuỗi |
| 5 | 2:00 | Luồng Android dự kiến | Sơ đồ CameraX → MediaPipe → classifier → UI |
| 6 | 1:30 | Đặc trưng và baseline | 21 điểm, vector 63 số, công thức chuẩn hóa |
| 7 | 1:45 | Kế hoạch dữ liệu và chia theo người | 8 người, dev/test, ba fold |
| 8 | 2:00 | E0–E3 và câu hỏi nghiên cứu | Mỗi thí nghiệm thay một yếu tố |
| 9 | 1:45 | Đánh giá classifier và toàn ứng dụng | Sơ đồ lỗi detector/classifier/UI; metric |
| 10 | 1:30 | Góp ý đã tiếp thu và giới hạn | Ba sửa đổi chính, điều còn chưa biết |
| 11 | 1:30 | Tiến độ có bằng chứng | Bảng đã chuẩn bị / đã kiểm thử / chưa thực hiện |
| 12 | 1:00 | Kế hoạch tiếp và tiêu chí hoàn thành | Ba việc tiếp theo, phân công |

Nếu 20 phút bao gồm hỏi đáp, rút slide 3–4, 7 và 10–11 để phần nói còn khoảng 15 phút, dành 5 phút trao đổi. Với ba người trình bày: A phụ trách slide 1–4, B phụ trách 5–8, C phụ trách 9–12; tập chuyển lời để tránh lặp lại phạm vi.

**Slide 1 — Giới thiệu đúng loại báo cáo**

Nội dung trên slide:

- Mục tiêu dự án: đưa mô hình nhận diện một tập chữ cái ASL lên Android.
- Mục tiêu hôm nay: báo cáo tìm hiểu và phương án triển khai.
- Chưa trình bày kết quả độ chính xác/tốc độ khi chưa đo.

Lời mở gợi ý:

“Ở giai đoạn này, nhóm tập trung làm rõ bài toán và các lựa chọn triển khai. Báo cáo hôm nay trình bày vì sao nhóm chọn biểu diễn bàn tay bằng landmark, cách dự kiến đưa bộ phân loại lên Android và giao thức thực nghiệm để kiểm chứng lựa chọn đó.”

Không mở đầu bằng một con số accuracy dự kiến rồi diễn đạt như đã đạt.

**Slide 2 — Phạm vi và tập 10 chữ**

Hiển thị A/B/C/D/F/I/L/O/V/Y; nguồn hình dùng bảng ASL [R1 trong LO_TRINH.md], ghi nguồn ngay dưới hình.

- Tập con phủ nhiều hình dạng ngón để kiểm chứng pipeline trong 21 ngày.
- Chưa đại diện toàn bộ bảng chữ cái; không xử lý J/Z có chuyển động.
- Bản đầu giới hạn tay phải và camera sau; không phải đặc tính bắt buộc của ASL.

Lời nói: “Nhóm chọn một tập nhỏ để kiểm chứng đường đi từ camera đến kết quả. Việc chọn này làm bài toán dễ hơn so với đầy đủ 24 chữ tĩnh; nhóm sẽ công bố giới hạn và dùng thêm tư thế ngoài tập hỗ trợ để kiểm tra nhận nhầm.”

Không nói “nhận diện ngôn ngữ ký hiệu hoàn chỉnh” hoặc “dịch ASL sang câu”.

**Slide 3 — Khảo sát dữ liệu**

| Dữ liệu | Đầu vào → đầu ra | Kết luận lựa chọn |
|---|---|---|
| Sign Language MNIST | Ảnh xám 28×28 → chữ cái | Hữu ích học CNN; khác môi trường camera mục tiêu |
| WLASL | Clip ASL → nhãn từ | Chuyển động và nhận diện từ, chưa cần cho tập chữ tĩnh |
| How2Sign | ASL liên tục, có dữ liệu gắn với câu | Bài toán và quy mô lớn hơn phạm vi hiện tại |
| Tự thu | Camera mục tiêu → chữ được yêu cầu | Kiểm soát được signer/session; phải kiểm tra nhãn và huy động người |

Trích nguồn R4–R6 của lộ trình trên slide hoặc trang tài liệu cuối. Đây là khảo sát tính phù hợp, không phải benchmark giữa dataset.

Lời nói: “Nhóm đề xuất tự thu dữ liệu để có metadata người và phiên quay. Chọn như vậy tạo thêm công việc thu/kiểm tra nhãn; nhóm không xem đây là cách tự động có dữ liệu tốt hơn mọi dataset công khai.”

**Slide 4 — So sánh phương pháp**

| Phương án | Lợi ích dự kiến | Rủi ro/công việc |
|---|---|---|
| CNN/MobileNet trên ảnh ROI | Giữ chi tiết ngoại hình ngón tay | Cần ảnh, crop nhất quán và thử khả năng dùng với nền/người mới |
| Landmark + tuyến tính/MLP | Input nhỏ; tách được chuẩn hóa và classifier; phù hợp thử LiteRT | Phụ thuộc detector/landmarker, có thể mất chi tiết khi ngón che nhau |
| Mô hình chuỗi/video | Phù hợp bài toán có chuyển động | Thu chuỗi, xử lý thời gian và phạm vi lớn hơn |

Lý do chọn tạm thời: phù hợp lượng dữ liệu, khả năng triển khai và câu hỏi thực nghiệm. Chưa có kết quả chứng minh landmark tốt hơn CNN.

Nguồn: MediaPipe Hands [R2], MobileNetV3 [R7]. Không diễn đạt “landmark bất biến với nền/ánh sáng”: tọa độ sau phát hiện giảm sử dụng trực tiếp texture nền, nhưng detector vẫn có thể thất bại vì điều kiện ảnh.

**Slide 5 — Luồng Android**

```mermaid
flowchart LR
    A[CameraX] --> B[Ảnh đúng chiều]
    B --> C[MediaPipe: 21 điểm tay]
    C --> D[Chuẩn hóa đặc trưng]
    D --> E[LiteRT classifier]
    E --> F[Ngưỡng và giữ nhãn]
    F --> G[Giao diện]
    C --> H[Không có tay / Không đủ dữ liệu]
    H --> G
```

Phân biệt vai trò: CameraX lấy ảnh; MediaPipe tạo landmark; mô hình nhóm huấn luyện tạo nhãn; LiteRT chạy classifier; UI hiển thị trạng thái.

Lời nói: “MediaPipe là thành phần pretrained, không phải phần nhóm tự huấn luyện. Khi đo hiệu năng, nhóm phải tính cả MediaPipe và xử lý ảnh, vì một classifier nhỏ chưa đồng nghĩa cả ứng dụng nhanh.”

Tên LiteRT và định dạng `.tflite` cần ghi theo tài liệu hiện hành [R9–R12]. Ứng dụng Android theo lựa chọn Java và giao diện XML trong lộ trình hiện hành; không mất thời gian đọc từng API Java trên slide.

**Slide 6 — Baseline và đặc trưng**

Hiển thị các điểm landmark 0 và 9 trên hình, rồi công thức ngắn:

```text
p' = [x, y × H/W, z]
q_i = (p'_i − p'_0) / ||p'_9 − p'_0||
21 × 3 → vector 63 số
```

- E0 giữ tọa độ chưa trừ tâm/chia tỷ lệ, có sửa aspect ratio.
- E1 dùng chuẩn hóa; E2 thêm MLP 63→64→32→10.
- Hướng bàn tay được giữ lại; scale gần 0 phải trả trạng thái thiếu dữ liệu.

Lời nói: “Trừ cổ tay nhằm giảm phụ thuộc vị trí; chia kích thước nhằm giảm phụ thuộc khoảng cách. Đây là mục đích thiết kế, hiệu quả thực tế sẽ được kiểm tra bằng E0/E1.”

Giả thuyết mở: z là ước lượng; nếu lỗi liên quan góc nghiêng/che khuất, xem xét xy so với xyz. Biến thể xy và augmentation chưa có trong CLI hiện tại; chỉ thêm khi có lý do và còn thời gian. Không hứa sẽ thử hết.

**Slide 7 — Dữ liệu và người chưa thấy**

- Mục tiêu 8 người × 10 chữ × 2 phiên × 5 lượt = 800 lượt có chữ; thêm 160 lượt âm.
- P01–P06: dữ liệu phát triển; P07/P08: test cuối.
- Chọn kiến trúc qua ba fold, mỗi fold giữ hai người; ba seed cho mỗi cấu hình.
- Mô hình cuối mặc định train P01–P04, calibration P05/P06; không tự refit sáu người rồi giữ threshold cũ.

Lời nói: “Một lượt là một lần tạo lại tư thế, không phải một frame bất kỳ. Nhóm giữ toàn bộ lượt không bắt được tay trong thống kê để số liệu toàn hệ thống phản ánh đúng thất bại.”

Khối lượng 960 lượt là mục tiêu thu, chưa phải dữ liệu sẵn có. Một phần công cụ thu và lịch người tham gia phải được chốt trước khi xác nhận tiến độ. CV có dùng validation để chọn cấu hình nên điểm dev chỉ phục vụ lựa chọn, không phải kết quả test độc lập [R8].

**Slide 8 — Bốn thí nghiệm có mục đích**

| So sánh | Giả thuyết cần kiểm chứng | Điều giữ nguyên |
|---|---|---|
| E0 → E1 | Chuẩn hóa giảm phụ thuộc vị trí/kích thước | Classifier, split, seed |
| E1 → E2 | Phi tuyến có thể cải thiện phân biệt tư thế | Đặc trưng, split, seed |
| Keras → TFLite FP32 | Chuyển đổi giữ gần tương đương đầu ra | Checkpoint và vector input |
| FP32 → E3 lượng tử hóa | Đánh đổi byte/độ trễ/chất lượng có chấp nhận được không? | Mô hình gốc, thiết bị, điều kiện đo |

Có thể gộp kiểm tra conversion vào phần E3 triển khai nhưng phải đo riêng ảnh hưởng conversion và quantization.

Không vẽ biểu đồ cột giả. Dùng bảng “chưa chạy”, chỉ đặt công thức và tiêu chí lựa chọn. Nếu mô hình đơn giản đủ tốt hoặc quantization không có lợi thì đó là kết luận hợp lệ.

**Slide 9 — Đo đúng những gì ứng dụng làm**

Nhóm chỉ số nên trình bày:

- Classifier: macro-F1 và lỗi từng chữ trên lượt có landmark.
- Pipeline: tỷ lệ bắt tay, tỷ lệ nhận đúng trên tất cả lượt chữ hỗ trợ.
- Từ chối: tỷ lệ nhận nhầm tư thế ngoài phạm vi; không có tay báo riêng; coverage đi kèm selective accuracy.
- Thiết bị: p50/p95 từng công đoạn và toàn pipeline; thời gian có nhãn ổn định; tổng model asset và APK.

Ví dụ minh họa **không phải số đo**: trong 100 lượt, nếu mất landmark 10 lượt và classifier đúng 81/90 lượt còn lại thì accuracy classifier là 90%, nhưng tỷ lệ nhận đúng trên toàn bộ lượt chỉ 81%. Ghi nhãn “ví dụ giả định” ngay trên slide.

Lời nói: “Ngưỡng cao có thể làm kết quả trên lượt được chấp nhận đẹp hơn nhưng từ chối nhiều hơn. Vì vậy nhóm phải báo coverage cùng độ chính xác và kiểm tra cả tư thế ngoài phạm vi.”

Confidence softmax không phải xác suất bảo đảm dự đoán đúng. Mục tiêu p95 ≤100 ms chỉ là đề xuất và phải gắn với tên điện thoại khi đo [R13].

**Slide 10 — Tiếp thu góp ý và điểm cần thận trọng**

Ba sửa đổi đã có trong mã:

1. Chọn threshold theo `__unknown__`, tách `__no_hand__` ra khỏi mục tiêu.
2. `evaluate` mặc định val; so Keras/TFLite trên val; calibration riêng cho file model.
3. Báo cáo theo người/condition và tổng hợp biến thiên seed/fold.

Hai việc ở phương pháp:

- Giảm phụ thuộc một người validation bằng kiểm tra theo nhóm người.
- Dời collector, cấu hình điện thoại và môi trường lên đầu tiến độ; chia việc thu thành nhiều đợt.

Lời nói: “Các sửa đổi này nâng tính đúng của công cụ đánh giá; chúng chưa chứng minh mô hình nhận diện tốt. Với dữ liệu ít và test chỉ hai người, nhóm vẫn giới hạn kết luận ở nghiên cứu thử nghiệm nhỏ.”

**Slide 11 — Tiến độ hiện có và bằng chứng**

| Hạng mục | Bằng chứng trong workspace | Trạng thái được phép nói |
|---|---|---|
| Khảo sát lựa chọn và lộ trình | LO_TRINH.md, bảng nguồn và vị trí áp dụng | Tài liệu đã được chuẩn bị; nhóm cần đọc và xác nhận hiểu |
| Mã huấn luyện/xuất/đánh giá | train_landmarks.py | Mã khởi đầu; chưa xác minh stack train/conversion đầy đủ |
| Logic ngưỡng, split, thống kê | test_evaluation.py | Có kiểm thử bằng dữ liệu/score tổng hợp, không phải mẫu ASL |
| Tổng hợp CV/seed | summarize_runs.py, cv_splits/ | Công cụ đã chuẩn bị; chưa có điểm CV thực tế |
| Dataset 8 người | Chưa có trong workspace | Kế hoạch, chưa thu |
| Android camera/model | Chưa có project Android trong workspace | Chưa có demo Android được xác minh |
| Accuracy, latency, kích thước toàn hệ thống | Chưa có log thực nghiệm | Chưa có kết quả để báo cáo |

Trước buổi seminar, cập nhật bảng này theo đúng việc nhóm đã làm sau thời điểm soạn. Không để trạng thái giả định trở thành báo cáo tiến độ chính thức.

Nếu không có demo, minh họa bằng sơ đồ và định dạng dữ liệu; nói rõ đó là thiết kế. Không cần vội làm demo chưa kiểm soát chỉ để đủ một slide.

**Slide 12 — Kế hoạch ngay sau seminar**

Ba việc cụ thể:

1. B: chốt điện thoại, camera sau và collector; xuất 20 trial để kiểm tra tọa độ và metadata.
2. A + C: kiểm tra tư thế pilot, đặt lịch người tham gia, chốt split và thu dữ liệu phát triển theo đợt.
3. A + B: chạy baseline đến TFLite FP32 trên điện thoại; C giữ nhật ký lỗi và giao thức đánh giá.

Tiêu chí kiểm tra tiến độ tiếp theo: có mẫu JSONL hợp lệ, có baseline chạy được, có đối chiếu cùng vector giữa Python và Android. Chưa đặt việc tăng accuracy lên trước các điều kiện này.

Lời kết gợi ý: “Nhóm đã có phương án và cách kiểm chứng cho từng quyết định. Mốc tiếp theo là chạy được luồng camera đến nhãn trên điện thoại, sau đó dùng dữ liệu người chưa thấy để đánh giá giới hạn thực tế.” Chỉ dùng vế “nhóm đã” sau khi các thành viên xác nhận tài liệu/phương án.

**Các câu hỏi phản biện cần chuẩn bị**

| Câu hỏi | Cách trả lời có căn cứ |
|---|---|
| Đây có phải dịch ngôn ngữ ký hiệu không? | Mới nhận diện một tập tư thế chữ cái riêng lẻ; chưa xử lý ngữ pháp, chuỗi ký hiệu hoặc dịch câu. |
| Tại sao đúng 10 chữ? | Tập nhỏ có đa dạng cấu hình để kiểm chứng pipeline trong thời gian hạn chế; công bố chưa đại diện đầy đủ bảng chữ cái. |
| Landmark chắc chắn tốt hơn CNN? | Chưa thể kết luận. Nhóm chọn vì thuận tiện tách đặc trưng/classifier và triển khai; CNN là phương án dự phòng nếu landmark thiếu thông tin. |
| Tại sao MLP, không SVM/RF/GCN? | Tuyến tính/MLP đủ tạo phép so sánh phi tuyến nhỏ và xuất cùng công cụ LiteRT. Không có bằng chứng để loại các mô hình khác; thêm benchmark nếu câu hỏi nghiên cứu yêu cầu và đủ thời gian. |
| MediaPipe làm hết rồi nhóm đóng góp gì? | MediaPipe cung cấp landmark; công việc nhóm là dữ liệu/nhãn, classifier, camera và preprocessing đồng nhất, từ chối, tích hợp Android và đánh giá có kiểm soát. Không tuyên bố tự xây detector. |
| Ngưỡng có nhận ra mọi chữ lạ không? | Không. Softmax có thể tự tin với mẫu ngoài phạm vi. Cần kiểm tra false accept, coverage và tư thế lạ chưa dùng chọn ngưỡng. |
| Không có tay khác unknown thế nào? | No-hand là trạng thái không có bàn tay mục tiêu; unknown là có tay nhưng tư thế ngoài 10 lớp. Detector còn có thể bắt nhầm nên phải đo riêng. |
| Tại sao không train lại trên sáu người? | Phải dành cách calibration phù hợp cho mô hình cuối. Refit làm thay đổi confidence nên không mặc nhiên dùng threshold cũ. |
| Ba seed có chứng minh tổng quát hóa không? | Không; seed mô tả biến thiên khi fit. Tổng quát hóa theo người cần split theo signer và test người chưa thấy. |
| GPU/INT8 chắc chắn nhanh hơn? | Chưa. Phải đo cùng thiết bị và input; overhead có thể khiến mô hình nhỏ không hưởng lợi. |
| Độ trễ chủ yếu nằm ở MediaPipe? | Đó là giả thuyết cần profile. Chưa có log thì không chỉ định nút thắt. |
| Dự án có ý nghĩa với cộng đồng người dùng ASL tới đâu? | Hiện là minh họa kỹ thuật, chưa được đánh giá với cộng đồng đủ rộng; cần người biết ASL rà soát nhãn và nghiên cứu người dùng trước khi khẳng định ứng dụng hỗ trợ thực tế. |

**Demo khi đã có ứng dụng**

Thời lượng khoảng 60–90 giây, lấy từ thời lượng slide 5/11:

1. Một chữ được hỗ trợ; hiển thị skeleton và nhãn.
2. Rút tay; nhãn cũ phải được xóa.
3. Một tư thế ngoài phạm vi; quan sát hành vi thật, không hứa hệ thống luôn từ chối.
4. Đổi vị trí/điều kiện trong phạm vi thử nghiệm; trình bày lỗi nếu có.

Hiển thị confidence dưới nhãn “điểm mô hình”, không “xác suất đúng”. Latency phải nêu rõ đo classifier hay pipeline. Có video dự phòng ghi rõ thiết bị/ngày/điều kiện; không giới thiệu video như live hoặc benchmark cuối. Nếu dùng demo chính thức của MediaPipe, ghi rõ đó là demo của thư viện, chưa phải app nhận diện ASL do nhóm hoàn thành.

**Chuẩn bị trước buổi nói**

- Mỗi slide chỉ nên có một kết luận chính; để công thức dài, schema và lệnh chạy trong phần phụ lục.
- Đặt nguồn ngay ở slide dùng dataset, hình ASL, MediaPipe và runtime; dùng các liên kết R1–R14 của LO_TRINH.md.
- Giữ nguồn nghiên cứu, lựa chọn thiết kế và kết quả thực nghiệm thành các loại bằng chứng khác nhau.
- Tập nói thử một lần, ghi thời gian; bỏ chi tiết API trước khi cắt phần phạm vi/đánh giá/tiến độ.
- Dùng bảng kết quả rỗng hoặc chữ “chưa thực nghiệm”; không dựng biểu đồ mô phỏng giống kết quả đo.
