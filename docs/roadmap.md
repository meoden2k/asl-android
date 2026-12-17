**Lộ trình nghiên cứu: nhận diện 10 chữ cái ASL tĩnh trên Android**

Thời lượng: 21 ngày, 3 thành viên. Đây là kế hoạch thực nghiệm và mã khởi đầu; chưa có kết quả huấn luyện, dữ liệu thu thực tế hoặc phép đo điện thoại. Các số lượng mẫu và mục tiêu bên dưới là đề xuất, không phải kết quả đã đạt.

Ngôn ngữ đã chọn: **Java cho ứng dụng Android, XML cho giao diện Views**; **Python cho xử lý dữ liệu, huấn luyện, chuyển đổi và đánh giá mô hình**. Khi triển khai, các ví dụ tích hợp CameraX, MediaPipe và LiteRT sẽ viết bằng Java; repository hiện chưa có ứng dụng Android.

Các lệnh trong tài liệu chạy từ **thư mục gốc repository**. Tài liệu ở `docs/`, mã và dependency ML ở `ml/`, split/config ở `ml/configs/`, kiểm thử ở `tests/`.

Buổi sắp tới có thời lượng khoảng 20 phút, **chia sẻ kiến thức triển khai mô hình học máy trên Android bằng TensorFlow Lite/LiteRT, minh họa qua nhận diện ký hiệu**. Dùng [seminar.md](seminar.md) để trình bày hành trình từ mô hình đã học, chuyển đổi và tích hợp đến camera, suy luận và giao diện. Khái niệm được giải thích tại bước cần dùng, không tách thành chuỗi định nghĩa nhập môn. Lộ trình bên dưới là tài liệu triển khai đọc thêm; không cần đưa fold/seed, mã chạy và lịch thu mẫu vào bài nói chính. Không dùng kế hoạch như bằng chứng đã hoàn thành Android hoặc đã đạt chỉ tiêu.

**1. Phạm vi và quyết định kỹ thuật**

Tên đề xuất: “Triển khai và đánh giá nhận diện chữ cái ASL tĩnh trên Android sử dụng đặc trưng bàn tay và LiteRT”. Đóng góp ở mức seminar: xây dựng pipeline có thể tái lập, so sánh có kiểm soát và đo trên điện thoại. Không tuyên bố thuật toán nhận diện mới.

Nhận diện riêng lẻ A, B, C, D, F, I, L, O, V, Y; một tay phải trong khung hình; trả một chữ cái hoặc trạng thái chưa nhận diện. Đây là tập con của bảng chữ cái ASL, không phải ngôn ngữ ký hiệu Việt Nam hay hệ thống dịch câu. J và Z cần chuyển động, nằm ngoài phạm vi ảnh tĩnh [R1]. Giới hạn một tay phải là giới hạn thử nghiệm ban đầu, không phải yêu cầu của ASL.

Chọn tập con này để phủ nhiều cấu hình trong thời gian ngắn: nắm tay A, bàn tay mở B, cong/khép C–O, vị trí ngón D–I, cấu hình L–V–Y và chạm đầu ngón F. Đây là thiết kế kiểm chứng pipeline; chưa đại diện đầy đủ 24 chữ tĩnh và không chứng minh hiệu quả ở các nhóm M/N/S/T. Dùng thêm các chữ ngoài phạm vi như S/E/U/W để tạo thử thách từ chối. Ghi loại tư thế âm; có nhóm tư thế âm test khác với nhóm dùng chọn ngưỡng. Mức khó từng cặp phải được xác nhận bằng dữ liệu, không coi nhận định ban đầu là kết quả.

Luồng: CameraX → ảnh đúng chiều → MediaPipe Hand Landmarker → 21 điểm bàn tay → vector 63 số → bộ phân loại → ngưỡng từ chối → ổn định theo thời gian → giao diện.

MediaPipe cung cấp đặc trưng, không tự mang ý nghĩa nhãn ASL của dự án. Nhóm phải thu nhãn và huấn luyện bộ phân loại. Thời gian và dung lượng của mô hình MediaPipe phải được tính vào toàn hệ thống [R2, R3].

| Lựa chọn | Vai trò và lý do |
|---|---|
| Dữ liệu tự thu nhiều người | Hướng chính: kiểm soát camera, người, phiên và điều kiện; đổi lại phải kiểm tra tư thế và nhãn |
| Sign Language MNIST | Bài thực hành CNN phụ nếu còn thời gian; ảnh xám 28×28, 24 lớp; không dùng kết quả này để chứng minh tổng quát hóa trên điện thoại [R4] |
| WLASL | Dành cho từ ASL từ video; không cần cho nhận diện 10 chữ cái; nguồn video có thể thiếu theo thời gian [R5] |
| How2Sign | Dành cho ASL liên tục và các tác vụ liên quan; quy mô và tác vụ không phù hợp kế hoạch ba tuần [R6] |
| CNN ảnh RGB / MobileNetV3-Small | Phương án dự phòng nếu landmark mất thông tin phân biệt; không triển khai thêm trừ khi pilot chứng minh cần thiết [R7] |

Không so sánh trực tiếp điểm CNN trên MNIST với MLP trên dữ liệu tự thu rồi kết luận kiến trúc nào tốt hơn. Muốn so sánh kiến trúc phải dùng cùng mẫu, nhãn, split và giao thức đánh giá.

**2. Câu hỏi nghiên cứu và bằng chứng cần có**

| Câu hỏi | Thực nghiệm | Bằng chứng |
|---|---|---|
| Chuẩn hóa tọa độ có ích không? | E0: tuyến tính trên tọa độ gốc; E1: tuyến tính sau chuẩn hóa | Chênh lệch macro-F1 trên cùng người validation; sau khi khóa cấu hình, báo cáo test |
| MLP có đáng dùng không? | E1 so với E2: MLP trên cùng đặc trưng chuẩn hóa | Macro-F1, lỗi từng lớp, kích thước, độ trễ; không chọn chỉ theo train accuracy |
| Chuyển đổi và lượng tử hóa thay đổi gì? | Mô hình Keras, TFLite FP32, TFLite lượng tử hóa từ cùng checkpoint | Tỷ lệ đồng ý nhãn, độ chính xác, byte, latency đo thật |
| Ứng dụng dùng được tới đâu? | Người chưa thấy; nền và ánh sáng đã định trước; ký hiệu ngoài phạm vi | Accuracy trên tất cả lượt thử, tỷ lệ không bắt được tay, nhận nhầm ký hiệu lạ, p50/p95 |

Mục tiêu kỹ thuật tham khảo: ≥10 kết quả xử lý/giây, p95 pipeline ≤100 ms trên điện thoại mục tiêu; p95 thời gian có nhãn ổn định ≤500 ms sau khi tay ổn định. Hai phép đo sau bao gồm các công đoạn khác nhau, không được nhập làm một. Mục tiêu chính xác tham khảo: ≥90% lượt chữ cái được nhận đúng trong điều kiện đã công bố; phải báo cáo cả kết quả thấp hơn mục tiêu.

Các mốc trên là tiêu chí dự án tự chọn. Không có tài liệu nào bảo đảm hệ thống này sẽ đạt chúng.

Ngay ngày 1 cần điền vào nhật ký: tên máy/SoC, Android, camera trước/sau, độ phân giải, chế độ chạy MediaPipe, runtime và phiên bản. Chưa có thiết bị xác định thì p95 ≤100 ms chỉ là mục tiêu tạm thời.

**3. Lịch 21 ngày và phân công**

| Ngày | Thành viên A: dữ liệu/ML | Thành viên B: Android | Thành viên C: đánh giá/tái lập | Đầu ra bắt buộc |
|---|---|---|---|---|
| 1–2 | Chốt nhãn; pilot 2 người; đặt lịch người tham gia | Chốt máy/camera; MediaPipe; collector tối thiểu | Chốt Python/dependency profile, trial, metadata, split | Bản thu thử có JSONL đúng; quyết định khả thi |
| 3–5 | Thu P01–P04 và ít nhất phiên đầu P05/P06, kiểm tra nhãn ngay trong ngày | Sửa collector qua pilot; đồng bộ camera/đặc trưng | Điều phối lịch; kiểm tra ID và dữ liệu xuất | Có train và validation cho baseline sớm, không chờ đủ 960 lượt |
| 6–7 | E0 và E1; thử MLP đầu tiên | Nạp một TFLite FP32 và hiện nhãn | Kiểm tra cùng một mẫu Python/Android | Baseline chạy từ camera đến nhãn trên máy thật |
| 8–10 | Hoàn tất dữ liệu phát triển P01–P06; E0–E2 qua 3 fold/3 seed | Tích hợp trạng thái không có tay và ngưỡng | Tổng hợp theo người/bối cảnh/fold/seed | Chọn kiến trúc bằng dữ liệu phát triển |
| 11–12 | Chạy lại thay đổi có lý do; khóa cấu hình | Sửa sai xoay/lật/toạ độ nếu còn; ổn định nhãn | Chốt threshold, thời gian ổn định, giao thức cuối | Mô hình và cấu hình cuối được khóa |
| 13–15 | Chuyển đổi và lượng tử hóa; kiểm tra tương đương | Đo CPU trước; chỉ thử tăng tốc nếu còn nút thắt | Đo nóng máy, latency, asset, APK | FP32 và bản tối ưu có số đo |
| 16–18 | Không dùng test để huấn luyện lại | Chạy giao thức test và điều kiện đã chốt | Đánh giá người P07/P08; tổng hợp bảng cuối | Kết quả test, confusion matrix, log điện thoại |
| 19–21 | Diễn giải kết quả và giới hạn | Hoàn thiện APK và demo | Báo cáo, biểu đồ, lệnh tái lập, soát kết luận | APK, mã nguồn, dữ liệu được phép chia sẻ, báo cáo, video |

Đây là phân công công việc cho nhóm ba thành viên, không quy định số người thuyết trình. Nếu cuối ngày 7 chưa chạy được TFLite trên điện thoại, tạm dừng mở rộng mô hình và hoàn thành luồng tối thiểu. Nếu chỉ huy động được ba người thu dữ liệu, dùng giao thức thăm dò train/val/test mỗi tập một người, sửa file split và bỏ vòng CV mẫu dành cho sáu người phát triển; không diễn giải như đánh giá rộng trên cộng đồng người dùng ASL.

Collector tối thiểu: hiện chữ yêu cầu theo thứ tự xáo trộn → hướng dẫn đưa tay vào vùng nhìn → đếm ngược → lấy mẫu đúng mốc → xác nhận đã ghi một trial và lý do không bắt được tay → yêu cầu hạ tay. Xuất JSONL và kiểm tra 20 trial trước khi thu hàng loạt. A và C tổ chức thu mẫu; B phụ trách công cụ, không gánh toàn bộ việc thu. Hoàn tất các phiên còn lại trong ngày 6–9; baseline sớm dùng dữ liệu phát triển hiện có, không được dùng P07/P08 để bù validation. P07/P08 được thu theo giao thức đã khóa, giữ kín kết quả đến ngày 16. Nếu thiếu thời gian, cắt augmentation/xy/GPU, giữ pipeline và đánh giá đúng.

**4. Pilot ngày 1–2: công đoạn phải làm trước khi chọn mô hình**

1. Dùng demo Android chính thức của Hand Landmarker [R3]. Bắt đầu một tay, CPU; ghi phiên bản thư viện, file model, thiết bị và Android.
2. Hai người thử đủ 10 tư thế trong nền đơn giản và nền nhiều vật thể; ghi ít nhất 5 lượt/chữ/người. Chưa gọi đây là test cuối.
3. Quan sát vị trí ngón cái, điểm đầu ngón, lỗi khi ngón che nhau. Ghi tỷ lệ bắt được tay, không loại những lượt thất bại khỏi thống kê.
4. Kiểm tra tư thế theo bảng ASL [R1]; tốt nhất nhờ người biết ASL rà soát. Nếu người tham gia chỉ học theo bảng, ghi rõ dữ liệu từ người mới học và giới hạn chất lượng nhãn.
5. Quy tắc quyết định đề xuất: nếu bắt tay ở điều kiện chuẩn <90%, trước hết kiểm tra ảnh xoay, ánh sáng, khoảng cách, kích thước tay và cấu hình. Nếu vẫn thất bại có hệ thống ở nhiều chữ, cân nhắc CNN trên ảnh ROI hoặc thu hẹp mục tiêu trước khi thu chính thức.

Không tự xóa lớp khó sau khi nhìn kết quả test. Nếu đổi tập nhãn ở pilot, ghi quyết định trước khi khóa dataset.

**5. Thu dữ liệu và chống rò rỉ**

Mục tiêu: 8 người, 10 chữ, 2 phiên, 5 lượt độc lập/chữ/phiên = 800 lượt có nhãn hỗ trợ. Mỗi phiên thêm 5 lượt không có tay và 5 lượt tư thế ngoài phạm vi = 160 lượt âm; tổng 960 lượt. Mỗi lượt giữ tư thế khoảng 2 giây; hạ tay và tạo lại tư thế trước lượt tiếp theo. Thứ tự chữ được xáo trộn.

Phiên 1: ánh sáng tương đối đều, nền đơn giản. Phiên 2: bối cảnh khác; ghi lại nền, ánh sáng, khoảng cách, camera. Việc đổi đồng thời nhiều điều kiện chỉ đánh giá bối cảnh tổng hợp; muốn kết luận riêng về ánh sáng thì chạy thêm phép thử chỉ đổi ánh sáng.

Chọn một mốc cố định, ví dụ sau tín hiệu giữ tay 1 giây, để lưu một mẫu landmark cho mỗi lượt. Không chọn khung hình đẹp nhất sau khi biết dự đoán. Nếu thời điểm đó không bắt được tay, vẫn lưu dòng với `landmarks: null`. Có thể lưu cả video nếu người tham gia đồng ý, nhưng không cần đưa video mặt vào dữ liệu công khai.

Mỗi dòng `landmarks.jsonl` cần có:

```json
{"trial_id":"P01_S01_A_01","signer_id":"P01","session_id":"S01","label":"A","width":640,"height":480,"landmarks":null,"condition":"plain_even","camera":"back","hand":"right"}
```

Trong mẫu thật, thay `null` bằng danh sách **21 bộ [x,y,z] chuẩn hóa từ MediaPipe**; width/height phải là kích thước của chính ảnh đúng chiều mà MediaPipe nhận. Dùng `__unknown__` cho tư thế ngoài 10 nhãn, `__no_hand__` khi không có tay. Ví dụ trên minh họa trường hợp không bắt được landmark, không phải dữ liệu có thể huấn luyện.

`landmarks` phải được ghi rõ, kể cả khi bằng `null`; thiếu trường này không được coi là lỗi phát hiện tay. `condition` bắt buộc có để tách kết quả theo bối cảnh. Kích thước ảnh phải hữu hạn và dương. Mã kiểm tra các điều kiện này trước khi chạy mô hình. Ghi tọa độ ảnh do MediaPipe trả về vào JSONL; phép chuẩn hóa theo cổ tay/kích thước được thực hiện trong `feature()`, không làm trước lần nữa ở file dữ liệu.

Quy ước một tay phải cho bản đầu, cùng chính sách xoay/lật ở train và Android. Preview có thể phản chiếu, nhưng ảnh vào mô hình và hệ tọa độ đặc trưng phải được kiểm chứng riêng. Không suy ra rằng trái/phải của preview chính là trái/phải của tensor.

Chia theo người từ trước [R8], dùng P01–P06 làm tập phát triển và giữ P07/P08 cho test cuối:

| Fold chọn kiến trúc | Train | Validation |
|---|---|---|
| 1 | P03–P06 | P01/P02 |
| 2 | P01/P02/P05/P06 | P03/P04 |
| 3 | P01–P04 | P05/P06 |

Các file trong `ml/configs/cv_splits/` chứa sẵn ba fold, tương ứng kiểm định theo nhóm người với hai người giữ lại mỗi fold. Chạy E0–E2 trên cùng fold và seed. Kết quả là thống kê chọn phương án trên dữ liệu phát triển, không phải ước lượng test độc lập; early stopping và chọn threshold đều dùng validation của fold. Nếu cần ước lượng CV không thiên lệch thì phải thêm lớp validation bên trong, vượt phạm vi tối thiểu hiện tại.

Sau chọn kiến trúc, cấu hình cuối mặc định dùng P01–P04 để train (400 lượt chữ + 80 lượt âm), P05/P06 để chọn ngưỡng của chính mô hình đó (200 + 40), P07/P08 để test (200 + 40). `ml/configs/splits.example.json` đã theo cấu hình 4/2/2 này. Chốt seed trước test; có thể chọn cố định seed 42 và chỉ dùng 43/44 để mô tả biến thiên.

Không mặc định train lại trên cả P01–P06 rồi giữ nguyên ngưỡng cũ: phân bố confidence có thể đổi. Nếu muốn tận dụng cả sáu người, phải định nghĩa lại cách calibration độc lập hoặc xây dựng giao thức ensemble/OOF và kiểm chứng nó; không thêm bước này chỉ để tăng số người train. Ba fold và hai người test vẫn là nghiên cứu quy mô nhỏ.

Mọi khung hình của cùng trial phải ở cùng split; một signer không xuất hiện ở nhiều split. Chỉ tăng cường dữ liệu trên train sau khi chia. Giữ nguyên các lượt không bắt được tay trong manifest. Không dùng mẫu test làm calibration lượng tử hóa.

Tư thế ngoài phạm vi nên đa dạng và không trùng hình dạng được hỗ trợ; lưu mô tả cụ thể. Có thêm nhóm tư thế lạ khác với loại đã dùng để chỉnh threshold để thăm dò giới hạn từ chối. Không gọi ngưỡng softmax là bảo đảm phát hiện mọi ký hiệu lạ.

**6. E0–E2: mô hình cơ bản, cải thiện và cách chạy**

E0: tuyến tính softmax trên 63 tọa độ chưa trừ tâm/chia tỷ lệ (có sửa tỷ lệ khung ảnh). E1: cùng mô hình, thêm trừ cổ tay và chia kích thước bàn tay. E2: cùng đặc trưng E1, MLP 63→64 ReLU→32 ReLU→10 softmax. Nhờ vậy E0/E1 tách tác dụng chuẩn hóa; E1/E2 tách tác dụng phi tuyến.

Mẫu không có landmark hoặc có khoảng cách 0→9 suy biến bị loại khỏi đầu vào classifier ở cả E0/E1/E2, đồng thời vẫn tính thất bại trong chỉ số toàn hệ thống. Không để các baseline khác nhau chỉ vì xử lý mẫu hỏng khác nhau.

Chuẩn hóa dùng điểm 0 làm gốc và khoảng cách 0→9 làm thước đo. Với landmark ảnh, y chuẩn hóa theo chiều cao nhưng x/z theo chiều rộng; cần đưa chúng về cùng tỷ lệ trước khi tính khoảng cách [R3].

```python
p = np.asarray(landmarks, np.float32)  # [21,3]
p *= np.array([1.0, height / width, 1.0], np.float32)
p -= p[0]
scale = np.linalg.norm(p[9])
if scale < 1e-6:
    # Trả trạng thái không đủ dữ liệu; không đưa NaN vào mô hình.
    pass
else:
    features = (p / scale).reshape(63)
```

Không xoay mọi bàn tay về một hướng một cách mặc định: hướng bàn tay có thể là thông tin phân biệt. Độ sâu z là ước lượng; nếu nghi ngờ nhiễu, so sánh đặc trưng xy với xyz trên validation trước khi kết luận.

Mã `train_landmarks.py` thực hiện train, early stopping theo val loss, xuất FP32 và chọn threshold từ validation. Threshold tối đa hóa trung bình của tỷ lệ nhận đúng chữ hỗ trợ và tỷ lệ từ chối **tư thế tay ngoài phạm vi `__unknown__`**, không gộp `__no_hand__` vào mục tiêu. Nếu nhiều ngưỡng có cùng điểm, ưu tiên tỷ lệ nhận đúng chữ hỗ trợ, sau đó lấy ngưỡng cao nhất còn cùng chất lượng; tránh chọn từ chối hết khi có phương án đồng điểm nhận đúng nhiều hơn. Mẫu không có tay được đánh giá riêng; có trường hợp detector bắt nhầm tay nên không mặc định mọi mẫu âm đều có landmark null. Hai loại mẫu âm không phải hai lớp đầu ra được huấn luyện: classifier vẫn có 10 lớp; dữ liệu âm dùng cho hiệu chỉnh/tính chỉ số. Đây là mục tiêu kỹ thuật tự chọn, không phải xác suất tin cậy đã hiệu chuẩn. Mã chưa thực hiện thu camera, lọc thời gian hay đo latency Android.

Chốt profile Python 3.12 ngay ngày 1; `.python-version` ở thư mục gốc chỉ ghi lựa chọn, không tự cài interpreter và không chứng minh dependency đã tương thích. Không suy ra Python 3.14 chắc chắn không dùng được từ bytecode: cần kiểm tra wheel của từng phiên bản TensorFlow/LiteRT/Quantizer và chạy smoke test [R14]. Môi trường hiện tại chỉ có Python 3.14; chưa xác minh đầy đủ stack huấn luyện/chuyển đổi. Trong Linux có Python 3.12:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r ml/requirements-quantize.txt
python3 -m pip check
python3 -c "import tensorflow, numpy, sklearn; from ai_edge_litert.interpreter import Interpreter; import litert_quantizer"
```

`ml/requirements.txt` chứa gói huấn luyện; `ml/requirements-eval.txt` thêm LiteRT; `ml/requirements-quantize.txt` thêm Quantizer. Các dependency chưa khóa phiên bản vì chưa có môi trường đầy đủ đã xác minh; không coi chúng là lockfile. Chỉ lưu lockfile sau khi cài **đủ gói**, kiểm tra import, chạy mô hình nhỏ và chuyển đổi/evaluate thành công; khi thay gói phải cập nhật lại. Nếu resolver báo xung đột, tách môi trường train và quantize, lưu hai lockfile và kiểm chứng file TFLite trao đổi giữa chúng.

Sao chép `ml/configs/splits.example.json` thành `ml/configs/splits.json`, đổi ID nếu cần trước khi huấn luyện. Các lệnh bên dưới chạy từ thư mục gốc repository sau khi có dữ liệu thật:

```bash
cp ml/configs/splits.example.json ml/configs/splits.json
python3 -m ml.train_landmarks train --data data/landmarks.jsonl --splits ml/configs/splits.json --out runs/E0_s42 --kind linear --features raw --seed 42
python3 -m ml.train_landmarks train --data data/landmarks.jsonl --splits ml/configs/splits.json --out runs/E1_s42 --kind linear --features normalized --seed 42
python3 -m ml.train_landmarks train --data data/landmarks.jsonl --splits ml/configs/splits.json --out runs/E2_s42 --kind mlp --features normalized --seed 42
```

Lặp với seed 43 và 44, dùng thư mục mới. So sánh trung bình và độ lệch chuẩn validation. Ba seed đo biến thiên khi train, không thay thế kiểm tra trên nhiều người. Chọn cấu hình trên validation, không thử tất cả mô hình lên test để chọn thắng cuộc.

Vòng chọn kiến trúc chính chạy các lệnh tương tự nhưng dùng `--splits ml/configs/cv_splits/fold1.json` và thư mục `runs/cv/E0_f1_s42`; lặp fold1–3 và seed42–44 cho E0/E1/E2. Có 27 lượt fit nhỏ. Sau đó:

```bash
python3 -m ml.summarize_runs runs/cv/* --out runs/cv_summary.json
```

Tool tổng hợp mean/std qua seed **trong từng fold**, rồi mô tả biến thiên qua trung bình fold; có cảnh báo thiếu seed. Không coi 9 điểm fold×seed là 9 người độc lập. File báo cáo riêng từng run đã có breakdown theo `signer_id` và `condition`. Ưu tiên cấu hình có macro-F1 ổn định qua người; khi chênh lệch nhỏ, dùng độ đơn giản và độ trễ đã đo làm tiêu chí phụ. Không chọn theo hàng đẹp nhất của một seed.

Công cụ từ chối trộn run khác tập người phát triển/test hoặc khác split trong cùng fold. Trường `complete` chỉ là `true` khi đủ ba fold bao phủ từng người phát triển một lần và đủ seed 42/43/44 trong mỗi fold. Chỉ so sánh cấu hình khi đã kiểm tra tình trạng đầy đủ; số trung bình của dữ liệu thiếu chỉ dùng để theo dõi tiến độ.

Đầu ra mỗi lần chạy: `model.keras`, `saved_model/`, `model_fp32.tflite`, `config.json`, `history.json`, `validation.json`. Bảng `LABELS` trong mã chính là thứ tự output; lưu nó cùng asset Android. Input chuẩn là float32 `[1,63]`; output float32 `[1,10]`. Các lớp có nhiều lượt không bắt được landmark cần báo cáo riêng.

Trước khi khóa mô hình, kiểm tra TFLite trên validation. `evaluate` mặc định `--split val`; mở test phải ghi rõ `--split test`. Ví dụ E2:

```bash
python3 -m ml.train_landmarks evaluate --data data/landmarks.jsonl --splits ml/configs/splits.json --out runs/E2_s42 --split val --tflite runs/E2_s42/model_fp32.tflite --compare-keras --report runs/E2_s42/val_fp32.json
python3 -m ml.train_landmarks calibrate --data data/landmarks.jsonl --splits ml/configs/splits.json --out runs/E2_s42 --tflite runs/E2_s42/model_fp32.tflite --report runs/E2_s42/calibration_fp32.json
```

Sau khi cài đủ gói và đã chạy thành công train/conversion/evaluate trên validation, mới lưu môi trường đã xác minh:

```bash
python3 -m pip freeze > ml/environment.lock.txt
```

`calibrate` chỉ chạy trên val, lưu threshold gắn SHA256 của đúng model. Với bản lượng tử hóa, lặp calibration cho file đó trước khi khóa; so output giữ cùng threshold để kiểm tra tương đương, rồi báo riêng chất lượng sau calibration. Sau ngày khóa cấu hình, ví dụ test:

```bash
python3 -m ml.train_landmarks evaluate --data data/landmarks.jsonl --splits ml/configs/splits.json --out runs/E2_s42 --split test --tflite runs/E2_s42/model_fp32.tflite --calibration runs/E2_s42/calibration_fp32.json --report runs/E2_s42/test_fp32.json
```

Lệnh evaluation xuất thống kê trên mẫu cố định từng lượt, không thay thế test live. Starter evaluator chỉ nhận mô hình có float32 I/O. Nếu chuyển I/O sang int8 phải bổ sung lượng tử hóa input và giải lượng tử output theo metadata tensor.

**7. Xác minh chuyển đổi và tối ưu**

Tài liệu triển khai hiện dùng tên LiteRT; `.tflite` tiếp tục là định dạng cần dùng [R9]. Trên Android, API `CompiledModel` là hướng hiện hành và có ví dụ gọi bằng Java; `Interpreter` vẫn phục vụ tương thích [R10]. Chốt API, phiên bản và cách cung cấp runtime (đóng gói cùng ứng dụng hoặc Google Play services), rồi xác minh với điện thoại. Với ví dụ dùng Play services, hoàn tất khởi tạo runtime trước khi chạy mô hình; không trộn cách khởi tạo của hai chế độ.

Thứ tự:

1. Chạy Keras và TFLite FP32 trên cùng 50–100 mẫu validation. So vector đầu ra, nhãn top-1 và các trường hợp sát ranh giới; đặt tolerance số phù hợp thay vì đòi bit giống nhau.
2. Đưa một vector float32 đã lưu vào Android; xác minh output tương đương Python. Bước này tách lỗi runtime khỏi lỗi camera.
3. So đặc trưng Android/Python trên cùng landmark gốc. Nếu khác, sửa thứ tự điểm, kích thước ảnh, xoay/lật, scale hoặc kiểu dữ liệu trước khi train lại.
4. Sau khi đúng FP32, chạy E3 lượng tử hóa từ cùng checkpoint. Thử dynamic INT8 weights là bước đơn giản; chỉ làm full static INT8 khi có lý do về dung lượng/tốc độ.

Tài liệu mới tách chuyển đổi FP32 và lượng tử hóa bằng LiteRT Quantizer [R11]. Ví dụ dynamic, giữ I/O float:

```bash
python3 -m pip install litert-quantizer
litert-quantizer --model_file=runs/E2_s42/model_fp32.tflite --recipe=dynamic_wi8_afp32 --output_dir=runs/E3_dynamic
```

Kiểm tra file thực tế được tạo trong thư mục output; không giả định tên. Đánh giá lại accuracy và đo thiết bị. Nếu dùng static INT8: calibration bằng vài trăm mẫu train đa dạng, bao phủ người/lớp/bối cảnh; theo đúng tên signature và tensor trong model; không giả định mọi model có cùng tên input.

Với I/O int8, dùng `q = clip(round(x / scale) + zero_point)` và `x = (q - zero_point) * scale`, với scale/zero_point đọc từ tensor tương ứng. Lượng tử hóa trọng số không có nghĩa I/O cũng là int8. Bản nhỏ hơn không mặc nhiên chạy nhanh hơn; MLP rất nhỏ có thể không hưởng lợi. Nếu giảm chính xác >1 điểm phần trăm hoặc latency không tốt hơn thì có thể giữ FP32; ghi cả kết quả thử thất bại.

**8. Android: trình tự triển khai cụ thể**

1. Tạo ứng dụng Android bằng **Java**, dùng giao diện XML với `PreviewView`, vùng hiển thị nhãn và trạng thái. Xin quyền camera, kết nối `Preview` và `ImageAnalysis` CameraX; tham khảo tab/ví dụ Java trong tài liệu [R12].
2. Bind lifecycle; dùng `ExecutorService` cho xử lý nền, cập nhật giao diện trên main thread. Đặt `STRATEGY_KEEP_ONLY_LATEST` để tránh hàng đợi ảnh cũ. Đóng `ImageProxy` sau khi consumer dùng xong; với xử lý đồng bộ đặt trong `finally`. Với xử lý async phải giữ dữ liệu/ownership hợp lệ tới callback hoặc copy trước [R12].
3. Lấy ảnh đúng chiều theo rotation metadata; đảm bảo image dimensions đúng sau xoay. Dùng ảnh này cho Hand Landmarker; vẽ điểm để kiểm tra bằng mắt.
   Chốt camera sau cho bản đầu. Kiểm tra metadata handedness bằng tay phải/trái đã biết và ảnh gốc/phản chiếu. Theo tài liệu hiện tại, phản chiếu ảnh đầu vào làm đảo nhãn handedness [R3]. Handedness vẫn có thể dự đoán sai; chỉ bật chặn tay trái khi đã kiểm chứng quy ước trên thiết bị. Không tự lật x theo nhãn mà chưa kiểm thử toàn pipeline; chuyển sang camera trước là một thay đổi cấu hình cần xác minh.
4. Ban đầu dùng chế độ xử lý đơn giản. Khi sang live stream phải dùng timestamp tăng đơn điệu, đồng bộ callback và bỏ kết quả lỗi thời; đo theo frame ID.
5. Chọn đúng một bàn tay theo phạm vi, tạo vector bằng cùng công thức Python. Không có tay hoặc vector lỗi: hiển thị chưa có tay/không đủ dữ liệu, xóa lịch sử cũ.
6. Đóng gói Hand Landmarker `.task`, classifier `.tflite` và metadata vào asset. Tích hợp `HandLandmarker` theo ví dụ Android Java [R3]. Khởi tạo runtime một lần; tái sử dụng buffer; chạy classifier trên worker thread. Đóng model/buffer và dừng executor khi không còn dùng.
7. Map `argmax` theo đúng `config.labels`, dùng đặc trưng theo `config.features`. Với bản Keras, `config.threshold` là ngưỡng gốc; với file `.tflite` đã calibration riêng, nạp thêm file `calibration_*.json` và dùng `threshold` trong file đó sau khi kiểm tra SHA256 khớp model. Không mặc định lấy ngưỡng Keras cho model lượng tử hóa. Dưới ngưỡng thì trả chưa nhận diện; ngưỡng phải chốt trên validation trước test.
8. Lọc thời gian bằng giữ nhãn nhất quán trong khoảng 150–300 ms, chọn trên validation. Dùng thời gian thay vì đúng N frame khi FPS thay đổi. Reset khi mất tay, nhãn không đạt ngưỡng hoặc session đổi.
9. Log thời gian bằng clock đơn điệu. Không đưa nhãn cũ lên giao diện sau khi tay đã rời khung hình. Test chuyển tư thế A→B và tay vào/ra khung hình.
10. Sau CPU baseline, chỉ thêm GPU/NPU nếu đo cho thấy cần; nếu runtime/delegate không hỗ trợ model hoặc chậm hơn, giữ CPU.

Để chạy thử bản FP32 bằng `CompiledModel`, dùng ví dụ **Java** trong tài liệu [R10]: khởi tạo runtime theo chế độ đã chọn, tạo model và input/output buffers, ghi 63 giá trị `float`, chạy suy luận rồi đọc 10 điểm đầu ra. Tái sử dụng các tài nguyên qua nhiều frame và giải phóng khi kết thúc. Ví dụ Java qua Play services cần hoàn tất `LiteRt.initialize(...)` trước khi tạo model; nếu dùng thao tác chờ thì chỉ chờ trên background thread. API và imports cần theo phiên bản đã khóa trong Gradle; đoạn mô tả này không thay thế một Android project đã build.

**9. Đánh giá đúng đơn vị và tránh kết luận quá mức**

Phân biệt:

- **Classifier macro-F1:** trung bình F1 cố định của 10 lớp, trên các trial có vector đặc trưng hợp lệ. Breakdown theo người/condition cũng dùng 10 lớp; khi một bối cảnh thiếu lớp thì F1 có thể thấp dù các mẫu còn lại nhận đúng. Đọc cùng `classifier_class_support_detected_only` và không so các bối cảnh có tập lớp khác nhau chỉ bằng F1. Kèm confusion matrix; không dùng chỉ số này làm độ chính xác toàn ứng dụng.
- **Tỷ lệ có điểm tay:** `known_landmark_presence_rate`, số trial chữ hỗ trợ có landmark / toàn bộ trial chữ hỗ trợ.
- **Tỷ lệ tạo được đầu vào hợp lệ:** `known_valid_feature_rate`, số trial chữ hỗ trợ có vector dùng được / toàn bộ trial chữ hỗ trợ. Có thể có landmark nhưng chuẩn hóa thất bại do kích thước tay suy biến. Tên cũ `known_detection_rate` đã được thay để không nhầm hai giai đoạn.
- **Tỷ lệ nhận đúng có từ chối:** số trial chữ hỗ trợ trả đúng / toàn bộ trial chữ hỗ trợ; lượt không có landmark và bị từ chối tính thất bại.
- **Coverage:** số trial chữ hỗ trợ được hệ thống chấp nhận / toàn bộ trial chữ hỗ trợ.
- **Selective accuracy:** số được nhận đúng / số trial chữ hỗ trợ được chấp nhận. Luôn báo cùng coverage để tránh đẹp số do từ chối gần hết.
- **False accept với lượt âm:** `negative_false_accept_rate` gộp mọi lượt âm. Hai chỉ số riêng là `unsupported_gesture_false_accept_rate` và `no_hand_false_accept_rate`; dùng chỉ số tư thế ngoài phạm vi khi chọn threshold. Tên cũ `unknown_false_accept_rate` đã bỏ vì dễ nhầm hai loại âm.
- **Trial live thành công:** sau tín hiệu giữ tư thế, app trả đúng nhãn ổn định trong giới hạn thời gian đã chốt, không lặp sai trong khoảng giữ. Định nghĩa trước ngày test, giữ mọi lượt thất bại.

Starter script tính các chỉ số theo một mẫu cố định/trial và xuất confusion matrix **10 hàng × 11 cột**: 10 nhãn dự đoán và cột cuối `__reject__`. Tên hàng/cột được ghi trong báo cáo. Nhóm chỉ có lượt âm vẫn xuất được các chỉ số âm; chỉ số không có mẫu số trả `null`. Test live phải thực hiện bằng app; không dùng kết quả script để tuyên bố ổn định giao diện.

Đo tốc độ: warm-up 30 lượt rồi ghi ít nhất 300 lượt xử lý; báo p50/p95. Đo riêng preprocessing, MediaPipe, classifier, hậu xử lý; đo tổng theo frame ID để bao gồm chờ callback/UI. Với live stream có xử lý chồng lấn, không lấy tổng trung bình từng công đoạn làm latency tổng. Dùng clock nhất quán; không trừ sensor timestamp với wall-clock tùy tiện.

Thời gian có nhãn ổn định bao gồm cửa sổ giữ nhãn; không phải thời gian inference. Chạy thêm 5–10 phút để quan sát suy giảm khi máy nóng. Ghi thiết bị/SoC, Android, runtime, accelerator, threads, độ phân giải, chế độ pin và điều kiện đo [R13].

Dung lượng: báo riêng classifier `.tflite`, Hand Landmarker `.task`, tổng model asset, APK và RAM nếu đo được. Không gọi kích thước MLP là dung lượng toàn giải pháp.

Test điều kiện: chuẩn, thiếu sáng, nền phức tạp. Muốn quy nguyên nhân thì cùng signer/tư thế/khoảng cách/camera, chỉ đổi một yếu tố; thứ tự điều kiện đổi ngẫu nhiên. Các phép thử ít mẫu là thăm dò. Báo theo từng signer và condition; không coi hàng nghìn frame liên tiếp là hàng nghìn mẫu độc lập. Với hai người test, không đưa khoảng tin cậy cấp frame để khẳng định tổng quát cho nhiều người.

**10. Cách chọn hướng sửa từ lỗi quan sát được**

| Quan sát trên validation | Kiểm tra trước | Hướng cải thiện có thể thử | Phép kiểm chứng |
|---|---|---|---|
| Python đúng, Android sai | labels, tensor dtype, xoay/lật, công thức đặc trưng | Sửa contract input/output | Cùng landmark và vector golden trên hai nền tảng |
| Đổi vị trí/khoảng cách là sai | Tâm cổ tay, scale, chiều rộng/cao | Chuẩn hóa E1 | E0/E1 cùng split |
| Train cao, người mới thấp | Rò rỉ theo frame/người, đa dạng người, chất lượng tư thế | Thêm người train; regularization; giới hạn MLP | Validation người chưa thấy; giữ test kín |
| Cặp chữ nhầm nhiều dù có điểm tay | Nhãn sai, ngón bị che, z nhiễu | Thêm dữ liệu đúng cặp lỗi; góc ngón/xy; rồi mới CNN ROI nếu cần | Confusion matrix và recall các cặp đó |
| Mất tay ở ánh sáng yếu | Phần MediaPipe và chất lượng ảnh | Hướng dẫn khoảng cách/ánh sáng; thử độ phân giải phù hợp | Detection rate và tổng latency, không chỉ F1 classifier |
| Ký hiệu lạ bị gán chữ | Ngưỡng và âm validation có đa dạng không | Chỉnh threshold; thêm dữ liệu âm hoặc mô hình lớp nền nếu đủ thời gian | False accept + coverage trên âm chưa dùng chỉnh ngưỡng |
| Nhãn nhảy liên tục | Điểm tay và confidence theo thời gian | Cửa sổ giữ nhãn/EMA có reset | Tỷ lệ đổi nhãn và trễ nhãn ổn định |
| MLP nhanh nhưng app chậm | Từng stage, queue, copy ảnh, nhiệt | Drop frame, tái dùng buffer, cấu hình MediaPipe | p50/p95 toàn pipeline và trial success |
| Lượng tử hóa nhỏ nhưng không nhanh | Kernel, overhead, accelerator | Giữ FP32 hoặc thử định dạng khác | Cùng điện thoại/cấu hình, cùng input |

Chỉ thay một yếu tố chính mỗi phép so sánh. Nếu thêm cả người, đổi feature và đổi model cùng lúc thì chỉ kết luận gói thay đổi có hiệu quả, không quy toàn bộ cải thiện cho MLP.

**11. Cách viết kết luận từ kết quả thực**

Mỗi kết luận phải đi kèm bảng hoặc log: chuẩn hóa giúp nếu E1 tốt hơn E0; MLP có ích nếu E2 cải thiện so với E1 trên cùng dữ liệu; chuyển đổi bảo toàn hành vi nếu FP32 gần tương đương Keras; lượng tử hóa đáng dùng nếu đánh đổi được chấp nhận khi đo thật.

Nếu không cải thiện, vẫn kết luận được rằng trong cấu hình và lượng dữ liệu đã thử, mô hình phức tạp hoặc lượng tử hóa chưa đem lại lợi ích. Không viết trước rằng MLP, GPU hay INT8 chắc chắn thắng.

Giới hạn bắt buộc: tập 10 chữ tĩnh; số người ít và trình độ ASL; chỉ tay/camera đã thử; các bối cảnh đã đo; pretrained MediaPipe; khả năng phân biệt ký hiệu lạ hữu hạn; không suy rộng sang dịch câu hay hỗ trợ cộng đồng chưa được kiểm chứng.

Sản phẩm nộp: APK suy luận offline khi model/runtime đã sẵn có, source Android + ML, dataset manifest/split và điều kiện sử dụng, model assets + label map/ngưỡng đúng phiên bản, file môi trường, bảng E0–E3, confusion matrix, biểu đồ latency, video có cả tình huống lỗi và hướng dẫn tái lập. Nếu yêu cầu cài mới rồi chạy ngay không có mạng, cần đóng gói runtime/model phù hợp và kiểm tra lần mở đầu ở chế độ máy bay; không mặc định runtime qua Play services luôn có sẵn.

**12. Tài liệu tham khảo và vị trí áp dụng**

| Mã | Tài liệu | Dùng cụ thể ở đâu |
|---|---|---|
| R1 | [Cleary School for the Deaf — ASL Finger Spelling Chart, bản lưu tại CDC](https://www.cdc.gov/hearing-loss-children-guide/media/pdfs/fingerspelling.pdf) | Chốt tập nhãn, hướng dẫn tư thế và xác định J/Z nằm ngoài ảnh tĩnh |
| R2 | [Zhang và cộng sự, 2020 — MediaPipe Hands: On-device Real-time Hand Tracking](https://arxiv.org/abs/2006.10214) | Cơ sở chọn cách biểu diễn bằng keypoint và hiểu pipeline palm/landmark |
| R3 | [Google AI Edge — Hand Landmarker](https://developers.google.com/edge/mediapipe/solutions/vision/hand_landmarker), [Android sample](https://github.com/google-ai-edge/mediapipe-samples/tree/main/examples/hand_landmarker/android) | Lấy 21 điểm, hiểu hệ tọa độ, chạy pilot và tích hợp Android |
| R4 | [DataMunge — Sign Language MNIST](https://www.kaggle.com/datasets/datamunge/sign-language-mnist), [mô tả định dạng được kiểm tra lại](https://galilai-group.github.io/stable-datasets/datasets/sign_language_mnist/) | Nhánh CNN phụ; giải thích vì sao dữ liệu ảnh nhỏ không tự chứng minh khả năng chạy camera |
| R5 | [Li và cộng sự, WACV 2020 — WLASL](https://openaccess.thecvf.com/content_WACV_2020/papers/Li_Word-level_Deep_Sign_Language_Recognition_from_Video_A_New_Large-scale_WACV_2020_paper.pdf), [repository](https://github.com/dxli94/WLASL) | Đối chiếu dataset trong đề xuất ban đầu; hướng mở rộng sang từ riêng lẻ, không dùng cho kết quả 10 chữ |
| R6 | [Duarte và cộng sự, CVPR 2021 — How2Sign](https://arxiv.org/abs/2008.08143) | Phân biệt ngôn ngữ ký hiệu liên tục với tư thế chữ cái; tài liệu mở rộng, không triển khai trong ba tuần |
| R7 | [Howard và cộng sự, ICCV 2019 — Searching for MobileNetV3](https://arxiv.org/abs/1905.02244) | Cơ sở chọn CNN nhẹ nếu pilot cho thấy landmark thiếu thông tin; chưa thể dùng để dự đoán accuracy của dự án |
| R8 | [scikit-learn — Cross-validation, mục dữ liệu có group](https://scikit-learn.org/stable/modules/cross_validation.html) | Chia theo signer/trial, tránh train và test chứa mẫu liên quan |
| R9 | [Google AI Edge — Convert TensorFlow models](https://developers.google.com/edge/litert/conversion/tensorflow/convert_tf) | Xuất SavedModel sang TFLite FP32 và kiểm tra conversion |
| R10 | [Google AI Edge — LiteRT for Android](https://developers.google.com/edge/litert/android), [CompiledModel Java qua Play services](https://developers.google.com/edge/litert/android/compiled_model_java), [Interpreter Java](https://developers.google.com/edge/litert/android/java) | Chọn runtime/API và tham khảo ví dụ Java; kiểm tra cách khởi tạo, dependency và tương thích điện thoại |
| R11 | [Google AI Edge — TFLite Quantizer to LiteRT Quantizer Migration Guide](https://developers.google.com/edge/litert/quantization/tflq_to_litertq_migration), [Model optimization](https://developers.google.com/edge/litert/quantization/model_optimization) | Thực nghiệm E3: dynamic/static/FP16, calibration và kiểu I/O |
| R12 | [Android Developers — CameraX image analysis](https://developer.android.com/media/camera/camerax/analyze) | Worker thread, rotation, backpressure và vòng đời ImageProxy |
| R13 | [LiteRT — Benchmark tools README](https://github.com/google-ai-edge/LiteRT/blob/main/litert/tools/README.md) | Warm-up và benchmark inference; bổ sung log ứng dụng để đo toàn pipeline |
| R14 | [TensorFlow pip installation](https://www.tensorflow.org/install/pip), [TensorFlow package metadata](https://pypi.org/pypi/tensorflow/json), [LiteRT Python](https://pypi.org/project/ai-edge-litert/), [Quantizer package](https://pypi.org/project/litert-quantizer/) | Kiểm tra Python, wheel và dependency ngày 1; không kết luận khả năng tương thích chỉ từ tên interpreter |

Ngày đối chiếu tài liệu: 17/12/2026. Tính khả thi trên thiết bị và các kết luận nghiên cứu vẫn phải được xác nhận bằng thực nghiệm của nhóm.
