**Từ hình ảnh bàn tay đến mô hình AI trên điện thoại — seminar chia sẻ kiến thức, 20 phút**

Đối tượng: sinh viên có kiến thức lập trình cơ bản, chưa cần học sâu về machine learning. Bài nói dùng dự án nhận diện chữ cái ASL làm ví dụ để giải thích Computer Vision và AI trên thiết bị. Đây là tài liệu nội dung và lời dẫn, chưa phải file trình chiếu.

**Mục tiêu học tập**

Sau buổi nói, người nghe có thể:

1. Phân biệt nhận diện chữ cái, nhận diện từ từ video và dịch ngôn ngữ ký hiệu liên tục.
2. Giải thích sự khác nhau giữa học mô hình và dùng mô hình để dự đoán.
3. So sánh hai đầu vào: ảnh pixel và tọa độ điểm bàn tay.
4. Nêu vai trò của MediaPipe, bộ phân loại và LiteRT trong một ứng dụng.
5. Hiểu vì sao nhận đúng vài ảnh demo chưa chứng minh ứng dụng hoạt động tốt với người mới.

Mức độ cụ thể tập trung vào cơ chế, ví dụ và đánh đổi. Các chi tiết Gradle, callback CameraX, công thức calibration, fold/seed, mã chạy và lịch 21 ngày để trong tài liệu triển khai [LO_TRINH.md](LO_TRINH.md), không chiếm phần nói chính.

Nguyên tắc làm slide: mỗi slide có một hình hoặc một ví dụ chính và tối đa ba ý ngắn. Phần giải thích dài trong tài liệu này là ghi chú để người trình bày lựa chọn, không phải nội dung để chép hết lên màn hình hoặc đọc nguyên văn. Chỉ giới thiệu thuật ngữ khi cần cho câu chuyện đang kể.

**Câu chuyện xuyên suốt**

“Khi một người đưa bàn tay ra trước camera, điện thoại chỉ nhận được các con số mô tả ảnh. Ta cần biến các con số đó thành thông tin về tư thế, học mối liên hệ giữa tư thế và nhãn, rồi đưa mô hình đã học lên thiết bị. Mỗi bước đều có lựa chọn và có thể phát sinh lỗi.”

Ví dụ xuyên suốt là một tư thế chữ B tham khảo từ bảng ASL [S1]. Dùng cùng tư thế ở các slide ảnh, landmark và phân loại. Chỉ dùng hình/video có nguồn và quyền sử dụng phù hợp; ghi nguồn dưới hình. Hình ví dụ không thay cho nhãn đã được người biết ASL kiểm tra.

**Bố cục 18 phút, dành 2 phút cho chuyển người, chờ phản hồi và dự phòng**

| Slide | Thời gian | Câu hỏi dẫn dắt | Kiến thức chính |
|---|---|---|---|
| 1 | 1:15 | Điện thoại “nhìn thấy” điều gì? | Ảnh là dữ liệu số; câu hỏi if–else |
| 2 | 1:00 | Nhận diện ký hiệu có những mức nào? | Ảnh/tư thế, từ/video, chuỗi và ngôn ngữ |
| 3 | 1:00 | Dataset quyết định bài toán ra sao? | Một mẫu và nhãn tương ứng; tên dataset ở chú thích |
| 4 | 2:00 | Mô hình học từ ví dụ như thế nào? | Học có giám sát; train và inference |
| 5 | 1:30 | Có thể nhận diện trực tiếp từ ảnh không? | CNN và đặc trưng học từ pixel |
| 6 | 2:00 | Có thể mô tả bàn tay bằng các điểm không? | Landmark và MediaPipe |
| 7 | 2:00 | Từ tọa độ làm sao ra chữ? | Chuẩn hóa, phân loại và một biểu đồ điểm có ngưỡng |
| 8 | 1:00 | Khi bàn tay chuyển động thì khác gì? | Thông tin thời gian; giới hạn ảnh tĩnh |
| 9 | 1:30 | Chạy AI trên điện thoại để làm gì? | Server và on-device, lợi ích và giới hạn |
| 10 | 1:30 | LiteRT và lượng tử hóa giải quyết gì? | Tên gọi, file mô hình và một ví dụ dung lượng |
| 11 | 2:00 | Vì sao demo đúng mà sử dụng vẫn sai? | Lệch phân bố dữ liệu, người mới, các loại lỗi |
| 12 | 1:15 | Qua chữ B, chúng ta rút ra điều gì? | Khép lại ví dụ và ba điều có thể áp dụng |

Hoạt động minh họa 30 giây, nếu dùng, nằm trong 2 phút của slide 6; không cộng thêm vào tổng. Hai phút dự phòng không nên được lên kế hoạch lấp đầy bằng kiến thức mới.

Nếu tổng thời gian có cả 5 phút hỏi đáp: phần nội dung rút còn 15 phút bằng cách gộp slide 2–3 và tiết kiệm 30 giây, bỏ hoạt động minh họa tiết kiệm 30 giây, giảm slide 8 còn 30 giây, rút slide 5/7/10 mỗi slide 30 giây. Nếu không dùng hoạt động minh họa ở bản 18 phút, tiết kiệm 30 giây tương ứng ở phần giải thích landmark. Ba người chia slide 1–4, 5–8, 9–12, theo ba mạch: bài toán và cách học; biểu diễn hình ảnh; AI trên thiết bị và đánh giá.

**Slide 1 — Điện thoại chỉ nhận được các con số**

Trên slide:

- Bên trái: ảnh bàn tay tạo chữ B.
- Ở giữa: phóng một vùng ảnh thành lưới pixel.
- Bên phải: ô “B?” để đặt câu hỏi cho người nghe.

Giải thích bằng lời:

“Chúng ta nhìn ảnh và nhận ra hình dạng bàn tay. Máy tính nhận các giá trị pixel: ảnh xám có một giá trị độ sáng ở mỗi vị trí, ảnh RGB có ba kênh màu. Với ảnh xám 28×28, đầu vào có 784 giá trị. Những giá trị này chưa tự mang ý nghĩa ‘chữ B’.”

“Nhiệm vụ của hệ thống là tìm mối liên hệ giữa hình ảnh và nhãn mà ta muốn nhận diện. Nhãn đó phải được định nghĩa và cung cấp trong dữ liệu học.”

Câu hỏi mở cho sinh viên lập trình, chờ phản hồi khoảng 5 giây: **“Nếu đầu vào là mảng ảnh 640×480×3, bạn sẽ viết if–else thế nào để nhận ra chữ B khi tay dịch sang trái, nghiêng đi hoặc ánh sáng thay đổi?”**

Lời nối: “Ta có thể viết luật cho một số trường hợp đơn giản, nhưng liệt kê hết các biến thể rất khó. Học máy cho phép học cách phân biệt từ ví dụ; chúng ta vẫn phải chọn dữ liệu và kiểm tra điều mô hình đã học.”

Điểm cần nhớ: camera cung cấp dữ liệu; mô hình thực hiện một nhiệm vụ đã được xác định. Không diễn giải mô hình phân loại như đã hiểu đầy đủ ngôn ngữ hoặc ý định của người dùng.

**Slide 2 — Một tên gọi, nhiều bài toán khác nhau**

| Mức bài toán | Đầu vào | Đầu ra | Khó thêm ở đâu? |
|---|---|---|---|
| Chữ cái/tư thế riêng lẻ | Một ảnh hoặc tư thế giữ ổn định | Một nhãn chữ | Phân biệt hình dạng và hướng tay |
| Từ riêng lẻ | Một clip thực hiện một ký hiệu | Một nhãn từ | Học cả chuyển động và thứ tự thời gian |
| Chuỗi ký hiệu/phiên dịch | Video liên tục | Chuỗi ký hiệu hoặc bản dịch, tùy nhiệm vụ | Ranh giới ký hiệu, ngữ cảnh, cấu trúc ngôn ngữ |

Nói rõ nhận diện chuỗi ký hiệu và dịch sang ngôn ngữ viết là các nhiệm vụ có đầu ra khác nhau. Ghép các nhãn chữ riêng lẻ chưa giải quyết được ngữ pháp và dịch câu.

ASL là một ngôn ngữ tự nhiên có cấu trúc riêng; ngôn ngữ ký hiệu không đồng nhất trên toàn thế giới [S2]. Ví dụ của nhóm là ASL, không mặc nhiên áp dụng sang ngôn ngữ ký hiệu Việt Nam.

Lời chuyển: “Trước khi chọn AI, ta phải biết mình muốn nhận diện thứ gì. Quyết định này sẽ ảnh hưởng ngay đến dataset.”

**Slide 3 — Dataset không chỉ là một thư mục ảnh**

Định nghĩa dễ hiểu: dataset gồm các mẫu và thông tin đi kèm; trong học có giám sát, mỗi mẫu cần nhãn tương ứng với bài toán.

| Một mẫu dữ liệu | Nhãn hoặc thông tin đi kèm | Bài toán tương ứng |
|---|---|---|
| Một ảnh tĩnh | Một chữ, chẳng hạn B | Phân loại ảnh/tư thế |
| Một clip thực hiện một ký hiệu | Một nhãn từ | Nhận diện từ riêng lẻ |
| Video liên tục hoặc đoạn theo câu | Bản dịch/căn chỉnh tương ứng, tùy dataset | Nghiên cứu chuỗi ký hiệu và dịch |

Chú thích nhỏ dưới hình: “Ví dụ dữ liệu: Sign Language MNIST [S3], WLASL [S4], How2Sign [S5].” Không đọc tên và thông số cả ba dataset trong lời nói chính; người nghe cần nhớ **mẫu là gì và đáp án đi kèm là gì**. Chi tiết 28×28, 24 lớp và các giới hạn dữ liệu để người quan tâm đọc nguồn.

Ví dụ: “Một ảnh bàn tay gắn nhãn B khác với một clip gắn nhãn một từ. Dùng mô hình phân loại ảnh cho video không tự làm nó học được chuyển động.”

Với dự án, dữ liệu tự thu có thể giúp quan sát người và điều kiện quay, nhưng phải có nhãn đúng. Không cần dành thời gian slide để đọc số lượng file hay tên file JSONL.

**Slide 4 — Học có giám sát: học và dự đoán là hai giai đoạn**

```mermaid
flowchart LR
    A[Ví dụ có nhãn] --> B[Huấn luyện]
    B --> C[Mô hình đã học]
    D[Ảnh hoặc đặc trưng mới] --> E[Dự đoán]
    C --> E
    E --> F[Nhãn dự đoán]
```

Giải thích lần lượt:

1. Ta đưa nhiều mẫu A/B/C… có nhãn đúng vào giai đoạn huấn luyện.
2. Mô hình tạo dự đoán cho các mẫu đó.
3. Hàm mất mát đo mức sai khác với nhãn đúng.
4. Thuật toán tối ưu điều chỉnh các tham số để giảm sai khác.
5. Sau huấn luyện, dùng tham số đã học để dự đoán mẫu mới.

Lời nói: “Mô hình không học chỉ vì nhìn thấy camera. Việc học cần dữ liệu, nhãn và quá trình điều chỉnh tham số. Ở thiết kế đang tìm hiểu, nhóm huấn luyện trên máy tính và dùng điện thoại để suy luận, tức chạy dự đoán.”

Ví dụ: cho mô hình nhiều tư thế chữ B từ các người khác nhau. Nếu toàn bộ B chỉ xuất hiện trên nền trắng còn A chỉ trên nền đen, mô hình có thể học dấu hiệu nền thay vì hình dạng mong muốn. Vì vậy dữ liệu và cách thu quan trọng như kiến trúc.

Không cần trình bày đạo hàm, công thức cross-entropy hay backpropagation trong phần nói chính. Nếu được hỏi: tối ưu thường dùng gradient để biết cách điều chỉnh tham số; đó là chủ đề có thể học sâu ở môn học máy.

Câu chuyển người 1 → người 2: **“Chúng ta đã thấy mô hình học từ ví dụ có nhãn. Tiếp theo, [tên người 2] sẽ giải thích hai cách đưa thông tin bàn tay vào mô hình: giữ ảnh pixel hoặc chuyển thành các điểm mốc.”** Không nhắc lại phần giới thiệu khi nhận lời.

**Slide 5 — Cách 1: học trực tiếp từ pixel bằng CNN**

Hình nên chiếu: ảnh bàn tay → các ô lọc nhỏ trên ảnh → biểu diễn đặc trưng → nhãn.

Giải thích: CNN dùng các phép tích chập để xử lý vùng lân cận của ảnh. Các bộ lọc được học trong huấn luyện; biểu diễn qua nhiều lớp phục vụ phân biệt đầu ra. Người lập trình không phải tự viết đầy đủ quy tắc hình dạng cho từng chữ [S6].

Ví dụ trực quan: phóng một vùng ngón tay để minh họa bộ lọc quét qua ảnh; có thể dùng cạnh/ngón tay làm cách hình dung. Không khẳng định mọi kênh ở mỗi lớp đều tương ứng đúng một bộ phận mà con người đặt tên.

Các ý so sánh do người trình bày phân tích:

- Có thể sử dụng chi tiết ngoại hình còn trong ảnh.
- Cần kiểm tra khả năng học nhầm nền hoặc điều kiện quay.
- Kích thước ảnh và kiến trúc ảnh hưởng chi phí tính toán.

Ghi cạnh ảnh đầu vào: **224×224×3 = 150.528 giá trị kênh màu**. Dùng cùng kích thước này trong đối chiếu ở slide 6 để tránh đổi con số giữa chừng.

Lời chuyển: “Một lựa chọn khác là chuyển ảnh thành thông tin hình học trước khi phân loại.”

**Slide 6 — Cách 2: mô tả bàn tay bằng landmark**

Hình nên chiếu: cùng một ảnh bàn tay, đặt bên cạnh hình 21 điểm và các cạnh nối. Dùng hình chính thức hoặc kết quả từ demo Hand Landmarker và ghi nguồn [S7].

Định nghĩa: landmark là các điểm mốc đại diện cho vị trí đặc trưng của bàn tay, như cổ tay và các khớp/đầu ngón. Hand Landmarker của MediaPipe trả 21 điểm cùng thông tin liên quan [S7].

Đặt hai con số lớn cạnh nhau:

```text
Ảnh RGB 224×224: 150.528 giá trị kênh màu
Điểm bàn tay:        63 tọa độ (21 × 3)
```

Đây là đối chiếu **số lượng giá trị của hai cách biểu diễn**, không phải tỷ lệ giảm dung lượng file hay tăng tốc. Pixel có thể là byte, landmark thường là số thực; landmark đã loại bỏ nhiều thông tin ảnh và không khôi phục được ảnh gốc. Bộ phân loại nhận ít giá trị hơn, nhưng toàn hệ thống vẫn phải xử lý ảnh để tạo landmark. Không coi 224×224 là kích thước bắt buộc của mọi CNN hoặc của Hand Landmarker.

Lời nói: “Bước đầu ước lượng các điểm bàn tay. Bước sau học cách phân biệt chữ từ cấu hình các điểm đó. MediaPipe hỗ trợ bước đầu; nó không tự biến mọi tư thế thành nhãn ASL của dự án.”

Nhắc ngắn: tọa độ z là ước lượng từ mô hình, không phải phép đo chính xác của cảm biến độ sâu. Khi ngón bị che, điểm mốc có thể sai.

Không gọi phương pháp này bất biến với nền/ánh sáng. So sánh của nhóm là: giảm đưa trực tiếp texture ảnh vào classifier, đổi lại phụ thuộc chất lượng landmark. Ít số đầu vào không bảo đảm ứng dụng nhanh hơn CNN nếu chưa đo tổng pipeline.

**Slide 7 — Tọa độ được biến thành một chữ như thế nào?**

Hình nên chiếu: hai bàn tay cùng tư thế ở gần/xa camera → biểu diễn đặt tương đối theo cổ tay → bộ phân loại → điểm các nhãn.

Giải thích chuẩn hóa bằng ví dụ: “Hai người cùng làm chữ B nhưng một bàn tay nằm giữa ảnh, một bàn tay lệch sang phải. Ta có thể mô tả các điểm tương đối với cổ tay để giảm phụ thuộc vị trí. Tương tự, chia theo kích thước tay giúp giảm phụ thuộc khoảng cách.”

Giải thích bộ phân loại bằng hình B/D theo nguồn [S1]: “Ta cần xét cấu hình nhiều ngón cùng lúc: các ngón còn duỗi hay gập, các điểm đầu ngón nằm ở đâu tương đối với nhau. Bộ phân loại học cách kết hợp các đặc trưng đó để cho điểm các nhãn.”

Trên slide chính chỉ gọi là **bộ phân loại**. So sánh mô hình tuyến tính và MLP chuyển sang phụ lục; chưa cần giới thiệu thêm hai loại kiến trúc trong cùng 2 phút. Không dùng ví dụ ngón thẳng VÀ ngón gập làm bằng chứng rằng chỉ MLP mới kết hợp được điều kiện.

Ví dụ đầu ra giả định, ghi rõ “minh họa”; dùng [biểu đồ điểm vượt ngưỡng](assets/diem_vuot_nguong.svg) hoặc vẽ lại trên slide:

![Điểm mô hình giả định, nhãn B vượt ngưỡng 0,70](assets/diem_vuot_nguong.svg)

```text
B: 0,75    D: 0,15    Các nhãn còn lại: tổng 0,10
Ngưỡng minh họa: 0,70 → chấp nhận nhãn B
```

Thanh B và D đặt trên cùng thang 0–1, có đường dọc tại 0,70. Thanh “các nhãn còn lại” là **tổng gộp để minh họa**, không phải một lớp. Dùng cùng vạch 0,70 ở slide 11 và 12. Đây là ngưỡng giả định để giải thích quyết định, không phải ngưỡng đã được chọn cho dự án.

Nhãn có điểm cao nhất là ứng viên dự đoán. Nếu điểm cao nhất chưa đạt ngưỡng, hệ thống có thể hiển thị “chưa nhận diện”. Điểm mô hình không phải bảo đảm “75% khả năng đúng trong mọi tình huống”. Khi đầu vào khác dữ liệu học, mô hình vẫn có thể tự tin nhưng sai.

**Slide 8 — Một frame không cho biết bàn tay vừa di chuyển thế nào**

Hình nên chiếu: ba frame t1/t2/t3 của một chuyển động có mũi tên thứ tự, ghi rõ minh họa. Nếu dùng chữ J/Z, tham khảo nguồn ASL [S1].

Câu hỏi tương tác: “Nếu đổi ngược thứ tự các frame, một mô hình chỉ nhìn từng ảnh độc lập có biết chuyển động đã đổi không?”

Giải thích: với bài toán động, mô hình phải sử dụng nhiều thời điểm và quan hệ giữa chúng. Có thể dùng chuỗi landmark hoặc đặc trưng ảnh theo thời gian, rồi **mô hình đọc chuỗi theo thời gian**. Tên kiến trúc để trong phần hỏi đáp, không đọc thành danh sách trong bài nói chính.

Nhấn mạnh hai việc khác nhau:

- Giữ một nhãn ổn định qua vài frame để giao diện bớt nhảy.
- Học chuyển động để nhận diện ký hiệu động.

Việc thứ nhất không thay thế việc thứ hai. Nhóm chọn chữ tĩnh để tìm hiểu một hệ thống nhỏ trước khi mở rộng sang video.

Câu chuyển người 2 → người 3: **“Đến đây chúng ta đã biết cách biến ảnh bàn tay thành thông tin để dự đoán. [Tên người 3] sẽ tiếp tục câu hỏi: chạy mô hình đó trên điện thoại như thế nào, và làm sao biết kết quả dùng được ngoài ví dụ demo?”**

**Slide 9 — Mô hình có thể chạy ở đâu?**

| Cách chạy | Luồng dữ liệu | Lợi ích có thể có | Giới hạn cần cân nhắc |
|---|---|---|---|
| Trên server | Điện thoại gửi dữ liệu, server dự đoán và trả kết quả | Tài nguyên máy chủ, thuận tiện quản lý mô hình tập trung | Đường truyền, độ trễ gửi/nhận, chính sách xử lý dữ liệu |
| Trên điện thoại | Điện thoại xử lý dữ liệu và dự đoán tại chỗ | Có thể suy luận không cần mạng khi đủ tài nguyên/mô hình; tránh gửi ảnh ra ngoài trong thiết kế xử lý cục bộ | RAM, pin, nhiệt, hiệu năng và khác biệt thiết bị |

Đây là so sánh thiết kế hệ thống; không kết luận mọi tác vụ on-device đều nhanh hơn hoặc an toàn hơn mọi server. Dự án dùng xử lý cục bộ để tìm hiểu AI trên thiết bị, một hướng LiteRT hỗ trợ [S8].

Lời nói: “Huấn luyện trên máy tính và dự đoán trên điện thoại là hai lựa chọn có thể kết hợp. Ta không cần chuyển toàn bộ quá trình huấn luyện lên điện thoại để gọi ứng dụng là on-device AI.”

**Slide 10 — LiteRT và lượng tử hóa: làm mô hình phù hợp thiết bị**

Hình chính:

```mermaid
flowchart LR
    A[Huấn luyện hoặc lấy mô hình có sẵn] --> B[Chuyển đổi và tối ưu nếu cần]
    B --> C[File mô hình .tflite]
    C --> D[Ứng dụng với LiteRT]
    D --> E[Dự đoán trên điện thoại]
```

Phân biệt ba khái niệm:

- **Mô hình:** cấu trúc tính toán và các tham số đã học.
- **File `.tflite`:** một định dạng lưu mô hình để triển khai.
- **Runtime LiteRT:** phần mềm thực thi mô hình trên thiết bị. **LiteRT là tên gọi hiện nay của TensorFlow Lite trong Google AI Edge; định dạng `.tflite` tiếp tục được hỗ trợ** [S8]. Dùng “LiteRT” khi nói về runtime, “file `.tflite`” khi nói về mô hình, và chỉ nhắc “TensorFlow Lite/TFLite” để giải thích tên cũ.

Chuyển đổi định dạng không đồng nghĩa huấn luyện lại hoặc tự động đổi CNN thành mạng nhỏ hơn. Sau chuyển đổi vẫn cần kiểm tra đầu ra.

Giải thích lượng tử hóa: dùng cách biểu diễn số ít bit hơn cho một phần hoặc toàn bộ các giá trị mô hình. Cách hình dung là thay thang đo nhiều mức bằng thang đo ít mức hơn. Lợi ích có thể gồm giảm dung lượng và cải thiện thực thi; độ chính xác và tốc độ cần đánh giá lại [S9].

Chỉ giữ một ví dụ số trên slide chính, **chỉ tính trọng số**:

```text
1 triệu trọng số: 32 bit/số → khoảng 4 MB
                 8 bit/số → khoảng 1 MB
```

Ghi nhỏ “Ví dụ tính toán dung lượng, chưa tính các thành phần khác”. Không suy ra toàn APK giảm bốn lần hoặc tốc độ tăng bốn lần. Ví dụ sai số làm tròn chuyển hẳn sang phụ lục.

**Slide 11 — Vì sao demo đúng mà dùng thực tế vẫn sai?**

Dùng ba tình huống minh họa xuyên suốt:

| Tình huống | Điều người nghe nên hiểu | Hướng xử lý ở mức nguyên lý |
|---|---|---|
| Đổi nền/người/khoảng cách, dự đoán thay đổi | Dữ liệu sử dụng có thể khác dữ liệu học | Thu dữ liệu đa dạng; kiểm tra người chưa học; chuẩn hóa phù hợp |
| Ngón bị che, không thấy tay hoặc đang chuyển tư thế | Không phải mọi frame đều đủ thông tin | Phát hiện thiếu dữ liệu; trả trạng thái chờ; xóa nhãn cũ |
| Người dùng làm tư thế ngoài các lớp hỗ trợ | Classifier vẫn có thể ép chọn một nhãn đã biết | Cơ chế từ chối và thử mẫu ngoài phạm vi; ngưỡng không bảo đảm bắt mọi mẫu lạ |

Quay lại biểu đồ slide 7 và đổi sang [ví dụ điểm dưới ngưỡng](assets/diem_duoi_nguong.svg): B = 0,45; D = 0,35; các nhãn còn lại tổng 0,20. Vạch vẫn ở 0,70; điểm lớn nhất 0,45 chưa đạt nên hiển thị “chưa nhận diện”. Các số là giả định. Cách này giải thích cơ chế từ chối; không chứng minh tư thế ngoài phạm vi luôn có điểm thấp. Trường hợp mẫu lạ vẫn vượt ngưỡng là một lỗi cần kiểm tra.

![Điểm mô hình giả định, mọi nhãn đều dưới ngưỡng 0,70](assets/diem_duoi_nguong.svg)

Giải thích đánh giá bằng câu hỏi đời thường:

- Nhận đúng bao nhiêu lượt?
- Có nhận đúng với người mới không?
- Mất bao lâu từ ảnh đầu vào tới kết quả?
- Khi không đủ thông tin, hệ thống có biết dừng đoán không?

Ví dụ **giả định**: 100 lượt, mất landmark 10 lượt, classifier đúng 81 trong 90 lượt có landmark. Classifier đúng 90%, nhưng hệ thống chỉ nhận đúng 81% tổng lượt. Một con số đẹp ở một công đoạn không đại diện toàn ứng dụng.

Thêm một câu: “Nếu train và test đều chứa nhiều frame gần giống của cùng người/cùng lượt, ta có thể đánh giá quá lạc quan. Kiểm tra người mới giúp trả lời sát hơn tình huống sử dụng” [S10]. Không cần trình bày GroupKFold và ba seed trên slide chính.

**Slide 12 — Khép lại cùng một chữ B và ba điều mang về**

```text
Ảnh chữ B → 21 điểm tay → 63 tọa độ đã chuẩn hóa
          → Điểm B = 0,75 vượt vạch 0,70 → Hiện chữ B
```

Đặt cùng ảnh B của slide 1, hình landmark của slide 6, biểu đồ slide 7 và ô giao diện “B” thành một chuỗi. Ghi rõ đây là sơ đồ ví dụ giả định, chưa phải kết quả app đã chạy.

Ba điều sinh viên có thể áp dụng khi làm một mini-project Computer Vision:

1. **Hiểu dữ liệu trước khi chọn mô hình:** mẫu đầu vào, nhãn và phạm vi cần nhận diện là gì?
2. **Đo toàn bộ luồng xử lý:** bắt được tay, nhận đúng nhãn và phản hồi giao diện đều góp phần vào kết quả.
3. **Thử trên người và bối cảnh mới:** một demo thuận lợi chưa đại diện điều kiện sử dụng.

Lời kết gợi ý: “Từ ảnh chữ B ban đầu, ta đã đi qua dữ liệu, cách biểu diễn, bộ phân loại và môi trường chạy trên điện thoại. Nếu tự làm một dự án tương tự, hãy bắt đầu từ dữ liệu, đo toàn bộ luồng và thử những tình huống khác với ví dụ đã học.”

Chỉ dành một câu cập nhật trạng thái: nhóm đang ở giai đoạn tìm hiểu và chuẩn bị công cụ; chưa có số liệu ASL/Android đã được xác minh trong workspace. Nếu nhóm có thêm kết quả thật trước seminar, thay bằng đúng trạng thái hiện tại. Không cần chiếu bảng tiến độ công việc hoặc số test phần mềm trong phần chia sẻ kiến thức.

**Hoạt động minh họa có thể làm mà không cần app hoàn chỉnh**

- Mời người nghe quan sát cùng một tư thế ở hai khoảng cách và dự đoán pixel/tọa độ nào thay đổi. Đây là hoạt động quan sát, không coi là kết quả ML.
- Dùng demo chính thức Hand Landmarker [S7] để thấy điểm tay, sau đó che một phần tay và quan sát đầu ra. Nói rõ đây là demo thư viện, chưa phải ứng dụng ASL của nhóm. Nếu demo cần mạng, chuẩn bị hình/video dự phòng có nguồn.
- Dùng ba ảnh có thứ tự để minh họa vai trò thời gian; không cần huấn luyện LSTM để giải thích bài toán.

Chọn tối đa một hoạt động 30 giây và đặt trong thời lượng đã phân bổ, ưu tiên slide 6. Không cộng thêm hoạt động vào 18 phút đã lên lịch. Nếu chạy thử demo dễ làm gián đoạn, dùng hình hoặc video ngắn đã chuẩn bị.

**Phần phụ lục/hỏi đáp**

| Câu hỏi thường gặp | Trả lời ngắn |
|---|---|
| AI, machine learning, deep learning liên quan thế nào? | Trong cách phân loại thông dụng, machine learning là một nhánh của AI, deep learning là một nhóm phương pháp machine learning dùng mạng nơ-ron nhiều lớp. CNN là một kiến trúc thường dùng trong deep learning cho ảnh. |
| MediaPipe đã nhận diện được chữ chưa? | Hand Landmarker tạo điểm bàn tay. Muốn có nhãn chữ ASL của dự án còn cần dữ liệu/nhãn và bộ phân loại tương ứng. |
| Tại sao không viết luật nếu–thì? | Có thể dùng luật cho vài tư thế đơn giản. Khi góc nhìn và các ngón thay đổi, số trường hợp tăng; ML học cách phân biệt từ ví dụ nhưng vẫn phụ thuộc dữ liệu. |
| Ít dữ liệu thì chọn MLP hay CNN? | Chưa có lựa chọn đúng cho mọi trường hợp. Landmark+MLP là hướng để thử trong dự án; mô hình pretrained và transfer learning cũng có thể giúp nhánh CNN. Phải so trên dữ liệu tương ứng. |
| Có thể nhận mọi ngôn ngữ ký hiệu không? | Không tự động. Phải định nghĩa ngôn ngữ, lớp nhãn và phạm vi; cấu trúc ngôn ngữ và dữ liệu có thể khác. |
| Chạy trên điện thoại nghĩa là không cần Internet? | Phần suy luận cục bộ có thể chạy khi không có mạng nếu đã có model/runtime và các tài nguyên cần thiết. Các chức năng khác của app vẫn tùy thiết kế. |
| LiteRT có làm mô hình chính xác hơn không? | Runtime phục vụ thực thi, chuyển đổi và tối ưu phục vụ triển khai; không tự bảo đảm tăng accuracy. Cần kiểm tra lại sau thay đổi. |
| Tại sao điểm 0,99 vẫn sai? | Điểm mô hình phản ánh cách mô hình phân bố đầu ra, không bảo đảm đúng trên dữ liệu mới hoặc ngoài các lớp hỗ trợ. |
| Độ trễ và FPS có giống nhau không? | Độ trễ là thời gian một đầu vào đi tới kết quả; FPS là số frame xử lý/hiển thị mỗi giây. Khi các công đoạn chạy chồng lấn hoặc bỏ frame, không suy đơn giản từ một số ra số còn lại. |
| Mô hình nào dùng cho chuyển động? | Có nhiều hướng, chẳng hạn RNN/LSTM, tích chập theo thời gian và Transformer. Điểm chung cần hiểu trước là mô hình phải khai thác quan hệ giữa nhiều thời điểm. |
| MLP khác tuyến tính ở đâu? | Tuyến tính tính điểm bằng tổng có trọng số của đầu vào; MLP thêm các lớp có hàm phi tuyến, nhờ đó có thể học ranh giới phức tạp hơn trên cùng đặc trưng. Không có bảo đảm MLP tốt hơn trên dataset này [S11]. |

Ghi chú cho người trình bày về ví dụ B/D: dùng để giải thích việc xét nhiều ngón, không chứng minh cần mô hình phi tuyến. Một số quan hệ AND đã biểu diễn được bằng ngưỡng trên tổng có trọng số; không nói “tuyến tính chỉ xét từng tọa độ độc lập nên không thể kết hợp điều kiện”. Nếu muốn giảng kỹ khác biệt hình học, cần ví dụ ranh giới không phân tách tuyến tính và thêm thời gian; không mở rộng ở bài 20 phút.

Ví dụ lượng tử hóa dành riêng cho phụ lục: với bước thang 0,01 và không có độ lệch, 0,504 được làm tròn thành mức 50 rồi biểu diễn lại là 0,50, sai số 0,004. Đây là minh họa nguyên lý làm tròn; không phải cấu hình model của nhóm và không cần đọc trong slide 10.

**Từ vựng nên giải thích ngay khi dùng**

| Thuật ngữ | Diễn giải ngắn |
|---|---|
| Dataset / label | Bộ dữ liệu / nhãn mục tiêu của mẫu |
| Feature | Đặc trưng, tức cách biểu diễn thông tin cho mô hình |
| Training / inference | Học tham số / dùng tham số đã học để dự đoán |
| Loss | Hàm mất mát, đo sai khác giữa đầu ra dự đoán và mục tiêu để hỗ trợ quá trình học |
| CNN | Mạng nơ-ron tích chập, thường dùng xử lý ảnh |
| Landmark | Điểm mốc mô tả vị trí đặc trưng |
| Classifier | Bộ phân loại, cho điểm hoặc nhãn trong tập lớp đã xác định |
| Pipeline | Luồng các công đoạn xử lý nối tiếp từ đầu vào tới kết quả |
| Threshold | Ngưỡng quyết định, chẳng hạn vạch điểm tối thiểu để chấp nhận dự đoán |
| Runtime / LiteRT | Phần mềm thực thi mô hình / runtime được giới thiệu trong bài |
| Quantization | Lượng tử hóa, biểu diễn các giá trị bằng ít mức/bit hơn |

Thuật ngữ đọc thêm ở phụ lục: MLP là mạng nơ-ron truyền thẳng có các lớp kết nối đầy đủ; generalization là khả năng hoạt động trên dữ liệu chưa thấy. Không cần đưa thêm từ tiếng Anh lên slide nếu chỉ dùng diễn giải tiếng Việt trong phần nói chính.

**Tài liệu tham khảo và cách ứng dụng trong bài nói**

| Mã | Nguồn | Dùng ở đâu |
|---|---|---|
| S1 | [Cleary School for the Deaf — ASL Finger Spelling Chart, lưu tại CDC](https://www.cdc.gov/hearing-loss-children-guide/media/pdfs/fingerspelling.pdf) | Hình tư thế chữ, phạm vi ảnh tĩnh/chuyển động ở slide 1–2, 8 |
| S2 | [NIDCD — American Sign Language](https://www.nidcd.nih.gov/health/american-sign-language) | Giải thích ASL là ngôn ngữ có cấu trúc riêng và có nhiều ngôn ngữ ký hiệu, slide 2 |
| S3 | [DataMunge — Sign Language MNIST](https://www.kaggle.com/datasets/datamunge/sign-language-mnist), [mô tả định dạng được kiểm tra lại](https://galilai-group.github.io/stable-datasets/datasets/sign_language_mnist/) | Ảnh/nhãn, dataset và bài toán, slide 3 |
| S4 | [Li và cộng sự — WLASL, WACV 2020](https://dxli94.github.io/WLASL/) | Ví dụ dataset nhận diện từ từ video, slide 3 |
| S5 | [Duarte và cộng sự — How2Sign, CVPR 2021](https://how2sign.github.io/) | Ví dụ ASL liên tục và dữ liệu nhiều phương thức, slide 3 |
| S6 | [TensorFlow — Convolutional Neural Network tutorial](https://www.tensorflow.org/tutorials/images/cnn) | Khái niệm CNN và tài liệu thực hành đọc thêm sau slide 5 |
| S7 | [Google AI Edge — Hand Landmarker](https://developers.google.com/edge/mediapipe/solutions/vision/hand_landmarker), [Zhang và cộng sự — MediaPipe Hands, 2020](https://arxiv.org/abs/2006.10214) | Hình landmark, đầu ra và vai trò pipeline, slide 6–7; demo thư viện |
| S8 | [Google AI Edge — Getting started with LiteRT](https://developers.google.com/edge/litert/overview), [Migrate to LiteRT from TensorFlow Lite](https://developers.google.com/edge/litert/migration) | AI trên thiết bị, tên gọi cũ/mới, runtime và luồng triển khai, slide 9–10 |
| S9 | [Google AI Edge — Model optimization](https://developers.google.com/edge/litert/quantization/model_optimization) | Lượng tử hóa và đánh đổi triển khai, slide 10 |
| S10 | [scikit-learn — Cross-validation](https://scikit-learn.org/stable/modules/cross_validation.html) | Vì sao phải đánh giá dữ liệu chưa thấy và tránh mẫu liên quan giữa train/test, slide 11 |
| S11 | [scikit-learn — Linear models](https://scikit-learn.org/stable/modules/linear_model.html), [Neural network models](https://scikit-learn.org/stable/modules/neural_networks_supervised.html) | Phụ lục so sánh tuyến tính/MLP và kiểm tra cách diễn giải ví dụ |

Nguồn giúp giải thích nguyên lý và lựa chọn; các ví dụ điểm số/dung lượng minh họa không phải kết quả thực nghiệm của dự án. Đối chiếu nguồn ngày 17/12/2026.
