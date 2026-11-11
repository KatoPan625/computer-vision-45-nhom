# Báo cáo bàn giao R2.5–R2.6 — Harris–Laplace so với Harris

Ngày kiểm tra: **11/11/2026**. Nhánh làm việc: **`r2-harris-laplace-pr`**. Phạm vi: hoàn thiện thí nghiệm A1 và phần giải thích R2

Nguồn yêu cầu đã đọc:

- [`Computer_Vision_45.pdf`](../Computer_Vision_45.pdf): §2 (trang 2), §3.1–3.3 (trang 3–4), §3.6–3.7 (trang 4–5), §5.1 (trang 8), §5.3 (trang 9). Nội dung PDF có thể truy cập đầy đủ.
- [Google Sheet phân công](https://docs.google.com/spreadsheets/d/1w0tXueJih9bj2Y4FVIm9LA5Rup-QInfa-uMyPQLAzf8/edit): đã đọc hai tab `Chi tiết công việc` (`A1:H80`) và `Phân công` (`A1:L40`) ngày 11/11/2026; xác nhận R2 do **Khôi** phụ trách (`Phân công!A8:G8`). Không cập nhật trạng thái trong Sheet.
- Yêu cầu chi tiết R2.5–R2.6 do người dùng cung cấp trong phiên làm việc này, gồm trục quét `n_levels=3..25`, giữ nguyên phần của các role khác và 11 mục báo cáo.

PDF §2.1 hiện cho phép dùng AI toàn bộ và không bắt buộc nộp prompt. Sheet `Phân công!B25` vẫn ghi “Phần cài đặt phải tự viết, kể cả sửa lỗi. Cell thí nghiệm dùng AI phải có Markdown ngay phía trên ghi nguyên văn prompt.” R2.1–R2.3 không bị sửa; phần thí nghiệm mới khai báo nguyên văn yêu cầu tại Markdown ngay trên code để đáp ứng yêu cầu khai báo của Sheet và yêu cầu người dùng. Cần sinh viên đọc, kiểm tra và chịu trách nhiệm với nhận xét bàn giao.

## 1. Bảng đối chiếu R2.5–R2.6 theo PDF và Sheet

| Mã / nội dung | Yêu cầu chính xác và nguồn | Sản phẩm phải có | Bằng chứng đã đáp ứng | Phần còn thiếu / phụ thuộc |
| --- | --- | --- | --- | --- |
| R2.5 — phạm vi | `Chi tiết công việc!C18`: “Tự chọn dữ liệu, đại lượng đo và trục quét cho cặp Harris–Laplace/Harris. Tổ chức chạy thí nghiệm theo ý tưởng của sinh viên.” | Dữ liệu được giải thích; một phép so sánh có kiểm soát; cấu hình tái lập | Tái sử dụng đúng ảnh A/B và phép phóng 3× của R2.4; runner `a1_experiment.py`; notebook `bf7872f4`, `r2-a1-experiment` | Không thiếu đầu vào R1; sinh viên cần kiểm tra lựa chọn và diễn giải trước bàn giao |
| R2.5 — bằng chứng khác biệt | `Chi tiết công việc!D18`: “Có bằng chứng khác biệt kèm số đo và đường cong/điểm chuyển pha từ phép quét có ý nghĩa; lưu tham số và kết quả.” PDF §5.1.1: dữ liệu tự chọn, ít nhất một đại lượng đo được; không chỉ hình | Số điểm A/B, hợp lệ, khớp và repeatability hai phương pháp; hình có nhãn | CSV/JSON/NPZ và các biểu đồ trong `results/a1/`; bảng và output thật trong notebook | Repeatability là chẩn đoán tạm, **chờ đối chiếu R3.1** |
| R2.5 — phép quét | PDF §5.1.2: phép quét tạo đường cong hoặc điểm chuyển pha và liên hệ cơ chế; gợi ý A1 gồm số tầng, tỉ số ξ, tỉ số σD/σI hoặc `log_thresh` | Quét đầy đủ 23 cấu hình `n_levels=3..25`; đối chứng Harris cố định; tham số và kết quả lưu lại | Runner gọi hàm phát hiện đã có; biểu đồ repeatability và số điểm theo số tầng; không giả định repeatability tăng đơn điệu | Không dùng chữ “chuyển pha” theo nghĩa toán học cho một vài bước nhảy rời rạc; chưa khảo sát trục bổ sung |
| R2.6 — phạm vi | `Chi tiết công việc!C19`: “Tự phân tích kết quả A1, nối thay đổi quan sát với đại lượng và bước chọn tỉ lệ đã thay đổi. Hoàn thiện phần notebook để bàn giao.” | Phân tích gắn với kết quả thực, công thức và bước tính toán | Notebook `r2-a1-analysis` và mục 7 báo cáo này | Cần R1 tiếp nhận và ghép sau kiểm tra; không sửa phần R1/R3/R4/R5 |
| R2.6 — sản phẩm | `Chi tiết công việc!D19`: “Có giải thích cơ chế cụ thể, ảnh, bảng/biểu đồ, output; khai báo nguyên văn prompt tại cell được phép dùng AI.” | Mục tiêu, ảnh, bảng tham số/kết quả, đường cong, cơ chế, kết luận có giới hạn; prompt ngay trên code | Bốn cell trong khu vực `Cặp 1 — Harris–Laplace (A1) vs Harris (R2)`; output đã lưu | Các số đo chính thức vẫn chờ R3.1; các phần khác của bài không thuộc bàn giao này |
| R2.6 — giải thích thay đổi | PDF §5.1.3: nối hiện tượng với bước tính toán, trả lời đại lượng nào đổi, ở bước nào và vì sao; không chấp nhận chỉ nói “bất biến tỉ lệ” | Giải thích `R=det(M)-k(tr M)²`, LoG chuẩn hóa và hai bất đẳng thức chọn tỉ lệ; phân biệt quan sát/cơ chế/giả thuyết | Mục 7 và Markdown phân tích trong notebook; chẩn đoán từng tầng và LoG minh họa | Chưa chứng minh ưu thế mọi ảnh, bất biến tỉ lệ hoàn hảo hoặc khả năng ghép đặc trưng theo σ |
| Tiền đề R2.1–R2.3 | `Chi tiết công việc!C14:D16`; PDF §3.3, §3.6: tháp hình học, `σ²|Lxx+Lyy|`, Harris theo tầng rồi cực đại LoG; `(N,4)` | Dùng lại ba hàm hiện có, không tạo bản cài đặt mới | `harris_laplace.py`; ba hàm sẵn có trong cell `r2-implementation` | Không có thay đổi thuật toán trong lượt này; xung đột tài liệu ngưỡng được ghi ở mục 2 |
| Tiền đề R2.4 / A3 | `Chi tiết công việc!C17:D17`; PDF §3.7.3: cùng hình ở hai tỉ lệ 3×, báo cáo cả hai repeatability | Ảnh, tham số, ánh xạ và số đo để đối chiếu | `scale_verification.py`, `scale_results.md`, `results/r24/`, các ảnh `anh/r2_a3_*`; cấu hình `n_levels=18` của phép quét đối chiếu A3 | R2.4 có sản phẩm trong repo dù Sheet vẫn ghi “Chưa bắt đầu”; số đo vẫn tạm do thiếu R3.1 |
| Phụ thuộc R1 | `Chi tiết công việc!F18`: “R1 hỗ trợ Harris; R3 hỗ trợ hàm đo.” `Phân công!D8:E8`: bàn giao cell/ảnh/bảng/nhận xét, dùng Harris R1 và repeatability R3 | Tái sử dụng Harris nền R1 đúng giao diện | `r1/r1_harris.py` và các hàm đã có trong notebook; đối chứng cố định | R1 tiếp nhận, kiểm tra tên nhóm và ghép toàn bài; hạn R2.5/R2.6 17/11, bàn giao R1 trước mốc 18/11 |
| Phụ thuộc R3.1 | `Chi tiết công việc!C20:D20`: ánh xạ `(row,col)`, chỉ tính điểm chiếu còn trong B, đánh giá theo `eps`, kết quả `[0,1]`; PDF §3.6 `repeatability` | Hàm chính thức và đối chiếu cùng chiều/phạm vi/dung sai | Dùng nguyên phép đo chẩn đoán R2.4 để tiếp tục thí nghiệm; lưu đủ điểm và khoảng cách cho R3 | Repo chưa có `r3/` hoặc cài đặt `repeatability` R3.1; mọi trường số đo chính thức là `null` |
| Hình thức nộp | PDF §2.3: một notebook `bt1_<Nhom>.ipynb`, Restart & Run All và lưu output; ảnh dùng trong `anh/`. PDF §5.3: notebook không chạy đầu-cuối hoặc thiếu output là trường hợp 0 điểm | Notebook nộp tự chạy được, ảnh đầu vào đi kèm, kết quả thật | `bt1_TEN_NHOM.ipynb`, ảnh đầu vào đã có trong `anh/`; kết quả bổ trợ ở `r2/results/a1/` theo yêu cầu người dùng | Tên nhóm và toàn bộ bài còn chờ R1/R3/R4/R5; notebook hiện chạy với các placeholder không đồng nghĩa bài nộp đã đầy đủ |

## 2. Các file đã đọc và tái sử dụng

| File / khu vực | Trạng thái trước lượt sửa | Cách sử dụng trong R2.5–R2.6 |
| --- | --- | --- |
| `README.md`, `docs/INTERFACE.md`, `R1_BLOCKERS.md` | Tài liệu chung; còn một số trạng thái cũ | Đọc quy ước xám `float64 [0,1]`, `(row,col)`, chữ ký và ranh giới role; không sửa |
| `r1/r1_harris.py`, `r1/test_r1_harris.py` | Năm hàm Harris đã có, kiểm thử có sẵn; thuộc R1 | Dùng `harris_classic`, `harris_response`, `nms_2d`; không viết lại hoặc sửa hàm R1 |
| `r2/harris_laplace.py`, `r2/test_harris_laplace.py` | R2.1–R2.3 hoàn tất, có kiểm thử | Tái sử dụng `scale_pyramid`, `log_normalized`, `harris_laplace`; không thay nội dung |
| `r2/scale_verification.py` | A3 đã có dữ liệu và metric tạm | Dùng ảnh chính xác, tham số/ánh xạ và `_diagnostic_matches`; không chạy lại vào thư mục R2.4 |
| `r2/test_scale_verification.py` | Kiểm tra phép đo, ảnh/điểm đã lưu và hàm notebook | Giữ kiểm tra A3; chỉ điều chỉnh giả định tổng số code cell để cho phép bổ sung R2.5–R2.6 |
| `r2/scale_results.md`, `r2/implementation_review.md` | Bằng chứng và kết luận cũ của R2.1–R2.4 | Đọc dữ liệu, giới hạn metric và quy ước triển khai; không viết đè báo cáo hoặc số liệu gốc |
| `r2/results/r24/r24_results.json`, `r24_points.npz`, `r24_scale_comparison.png` | Tài sản R2.4 đã lưu | Tái sử dụng mảng ảnh `float64` trong NPZ, kiểm tra mốc 18 tầng; giữ nguyên bytes |
| `anh/r2_a3_original.png`, `anh/r2_a3_scaled_3x.png`, `anh/r2_a3_scale_comparison.png` | Ảnh đầu vào A/B và hình A3 đã có | Dùng đúng nguồn A/B; giữ ảnh PNG 16 bit, không dùng hình so sánh làm đầu vào bộ phát hiện |
| `bt1_TEN_NHOM.ipynb` | 61 cell, 9 code cell đã chạy (`execution_count=1..9`); A1 thí nghiệm là placeholder | Giữ nguyên 60 cell còn lại, gồm source, metadata, execution count và output; chỉ điền khu vực R2.5–R2.6 |
| `r3/` | **Chưa tồn tại**; cell ANMS/đo đạc còn placeholder | Không tạo hàm thay R3; metric tạm ghi nhãn rõ |
| `r5/`, kiểm thử R5 | Có phần công cụ R5 nhưng thiếu module R4 phụ thuộc; ngoài phạm vi | Chỉ ghi nhận kết quả kiểm thử toàn repo; không sửa phần R4/R5 |

**Xung đột đã phát hiện:** `docs/INTERFACE.md` quyết định A1 mục 5 và `R1_BLOCKERS.md` ghi ngưỡng Harris dùng cực đại toàn tháp. Trong khi đó, module R2.3, test `test_harris_laplace_applies_per_level_strict_threshold_and_spatial_nms`, notebook và báo cáo R2.4 hiện thống nhất **ngưỡng từng tầng** `R_n > thresh_rel * max(R_n)`. PDF §3.3 mô tả Harris/NMS/ngưỡng ở mỗi tầng nhưng không chốt rõ quy tắc cực đại toàn tháp. Lượt này giữ nguyên triển khai đã có để không đổi R2.1–R2.4; mọi kết luận A1 đều theo ngưỡng từng tầng. R1/R2 cần thống nhất và cập nhật tài liệu sau khi kiểm tra, không coi xung đột đã được giải quyết chỉ vì test chạy qua.

Các dòng README “R2.5–R2.6 chưa được hoàn thiện” và REVIEW cũ ghi 178 test là thông tin lịch sử, không phải kết quả kiểm tra của lượt bàn giao này. Xem mục 8 cho kiểm thử thực tế hiện tại.

## 3. Các file và cell đã sửa

Các file mới của lượt R2.5–R2.6:

- `r2/a1_experiment.py`: chạy phép quét, lưu dữ liệu/nguồn/biểu đồ và hỗ trợ đối chiếu R3.1.
- `r2/test_a1_experiment.py`: kiểm tra dữ liệu và tính nhất quán của bàn giao A1.
- `r2/a1_experiment_report.md`: báo cáo này.
- `r2/results/a1/`: CSV, JSON, NPZ và hình kết quả thực.

Các file có sửa:

- `bt1_TEN_NHOM.ipynb`: chỉ thay placeholder R2 có ID `bf7872f4` ở chỉ số 52 ban đầu và thêm ba cell sát bên trong mục Cặp 1.
- `r2/test_scale_verification.py`: thay kiểm tra “toàn notebook chỉ có 9 code cell” bằng xác nhận 9 code cell gốc giữ đúng count `1..9`; giữ các kiểm tra thuật toán và output A3.

| Cell ID | Loại | Nội dung bàn giao |
| --- | --- | --- |
| `bf7872f4` | Markdown | Giữ ID placeholder; điền mục tiêu, giả thuyết, dữ liệu, tham số và định nghĩa phép đo |
| `r2-a1-ai-prompt` | Markdown | Prompt nguyên văn; đặt ngay trước code |
| `r2-a1-experiment` | Code | Gọi hàm đã có để chạy 23 cấu hình, bảng số đo và biểu đồ với output thật |
| `r2-a1-analysis` | Markdown | Quan sát, cơ chế chọn tỉ lệ, kết luận có giới hạn và phụ thuộc R3.1 |

Không định nghĩa lại `scale_pyramid`, `log_normalized`, `harris_laplace` hoặc các hàm R1 trong phần A1 mới. Notebook dùng trực tiếp các hàm đã có trong kernel, không yêu cầu import các thư mục `r1/`, `r2/` khi nộp riêng notebook cùng `anh/`. Các output cũ của R1/R2.4 và placeholder R3/R4/R5 được bảo toàn; code A1 mới có `execution_count=10`.

## 4. Thiết kế thí nghiệm thực tế

**Câu hỏi:** mở rộng số tầng của cùng tháp hình học có giúp các cấu trúc sau phóng 3× được phát hiện ở tỉ lệ thích hợp, và có vùng mà số đo không còn cải thiện hay không?

**Giả thuyết trước khi xem kết quả:** dải sigma ngắn có thể không chứa cực trị LoG của các cấu trúc ở B; tăng `n_levels` có thể bổ sung tỉ lệ cần thiết. Repeatability có thể tăng, đứng yên hoặc giảm vì số điểm nguồn và số điểm khớp cùng thay đổi. Đếm thêm điểm không tự động chứng minh tốt hơn.

Tái sử dụng ảnh chính xác của R2.4: A gồm bốn hình chữ nhật trên nền 0.1, làm mờ Gaussian σ=1; B lấy `cv2.resize(A, fx=3, fy=3, interpolation=cv2.INTER_LINEAR)`. Bộ phát hiện tính trên mảng `float64` trong NPZ để không thêm sai số lượng tử hóa PNG. Notebook dùng mảng float64 gốc do cell A3 tạo ra và đối chiếu lại điểm HL ở 18 tầng. Runner và kiểm thử kiểm tra ảnh PNG đầu vào trong `anh/` đúng lượng tử hóa của mảng; không dùng hình trực quan đã có dấu keypoint làm ảnh phát hiện.

Mỗi cấu hình dùng cùng tháp `σ_n=1.2×1.2^n`, `n=0..n_levels−1`, cho **cả A và B**; không nhân riêng sigma B lên 3 để cấp trước đáp án tỉ lệ. 23 lần gọi bộ phát hiện dùng các tiền tố của cùng dãy. Tầng đầu/cuối bị loại vì thiếu láng giềng để kiểm tra cực đại LoG; một tầng cuối cũ chỉ được xét khi thêm tầng phía trên.

Harris cổ điển là đối chứng cố định trên hai ảnh, được tính một lần rồi dùng lại trong toàn phép quét. Không thay sigma hay ngưỡng Harris để tối ưu riêng từng điểm của đường cong.

**Phép đo tạm A→B:** chiếu tâm pixel `(row,col)` thành `(3*row+1, 3*col+1)`, lọc điểm chiếu vào `0..H_B−1`, `0..W_B−1`. Điểm A hợp lệ được tính khớp nếu có ít nhất một điểm B cách Euclid `≤3 px` trong B. Repeatability = số điểm nguồn khớp / số điểm nguồn hợp lệ. Cho phép nhiều điểm nguồn cùng khớp một đích; không bắt cặp một-một, không dùng sigma hay response để xác định khớp. Các bản ghi ở hai sigma nhưng cùng tọa độ vẫn là hai điểm nguồn riêng; số vị trí duy nhất được lưu để nhận ra ảnh hưởng này. Nếu không có điểm nguồn hợp lệ, trả 0 và giữ mẫu số 0 để không diễn giải nhầm là thành công.

## 5. Bảng tham số và kết quả số học

| Tham số | Giá trị / quy ước |
| --- | --- |
| Ảnh A / B | `(128,160)` / `(384,480)`, xám `float64 [0,1]`; B phóng A đúng 3× |
| Biên Gaussian / đạo hàm | `reflect`; `np.gradient`, cùng triển khai đang có |
| Trục quét | `n_levels = 3,4,…,25` (23 cấu hình) |
| Tháp | `sigma0=1.2`, `xi=1.2`; sigma lớn nhất toàn tháp `1.728` khi 3 tầng, khoảng `95.396216644` khi 25 tầng |
| Harris–Laplace | `sigma_i=σ_n`, `sigma_d=0.7σ_n`, `k=0.04`, `thresh_rel=0.01` **theo từng tầng**, `log_thresh=0.0` |
| Harris đối chứng | `sigma_i=2.0`, `sigma_d=1.4`, `k=0.04`, `thresh_rel=0.01`, cố định trên A/B |
| Ánh xạ / dung sai | `(3*row+1, 3*col+1)`; Euclid `eps=3.0 px` trong ảnh B |
| Chọn tỉ lệ | `LoG_n > LoG_(n−1)` và `LoG_n > LoG_(n+1)` và `LoG_n > 0`; không xét hai tầng biên |
| Trạng thái metric | `PROVISIONAL_AWAITING_R3_1`; số đo chính thức chưa có |

Harris đối chứng không đổi trong cả 23 cấu hình: **16 điểm A, 16 điểm B; 16 nguồn hợp lệ, 12 khớp; repeatability chẩn đoán 0.750000**. Mọi điểm HL đã phát hiện ở A trong lần chạy này đều chiếu còn trong B. Bảng dưới lấy trực tiếp từ [`a1_results.csv`](results/a1/a1_results.csv); số thập phân hiển thị làm tròn 6 chữ số, CSV/JSON giữ độ chính xác gốc.

| `n_levels` | σ lớn nhất được xét chọn | HL điểm A | HL điểm B | HL nguồn hợp lệ | HL khớp | HL repeatability tạm | Harris repeatability tạm |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 3 | 1.440000 | 0 | 0 | 0 | 0 | — (lưu 0*) | 0.750000 |
| 4 | 1.728000 | 0 | 0 | 0 | 0 | — (lưu 0*) | 0.750000 |
| 5 | 2.073600 | 12 | 0 | 12 | 0 | 0.000000 | 0.750000 |
| 6 | 2.488320 | 24 | 0 | 24 | 0 | 0.000000 | 0.750000 |
| 7 | 2.985984 | 25 | 0 | 25 | 0 | 0.000000 | 0.750000 |
| 8 | 3.583181 | 25 | 0 | 25 | 0 | 0.000000 | 0.750000 |
| 9 | 4.299817 | 25 | 0 | 25 | 0 | 0.000000 | 0.750000 |
| 10 | 5.159780 | 26 | 12 | 26 | 12 | 0.461538 | 0.750000 |
| 11 | 6.191736 | 30 | 24 | 30 | 24 | 0.800000 | 0.750000 |
| 12 | 7.430084 | 30 | 24 | 30 | 24 | 0.800000 | 0.750000 |
| 13 | 8.916100 | 32 | 25 | 32 | 25 | 0.781250 | 0.750000 |
| 14 | 10.699321 | 33 | 25 | 33 | 25 | 0.757576 | 0.750000 |
| 15 | 12.839185 | 33 | 25 | 33 | 25 | 0.757576 | 0.750000 |
| 16 | 15.407022 | 33 | 26 | 33 | 26 | 0.787879 | 0.750000 |
| 17 | 18.488426 | 33 | 26 | 33 | 26 | 0.787879 | 0.750000 |
| 18 | 22.186111 | 33 | 26 | 33 | 26 | 0.787879 | 0.750000 |
| 19 | 26.623333 | 33 | 28 | 33 | 28 | 0.848485 | 0.750000 |
| 20 | 31.948000 | 33 | 29 | 33 | 29 | 0.878788 | 0.750000 |
| 21 | 38.337600 | 33 | 29 | 33 | 29 | 0.878788 | 0.750000 |
| 22 | 46.005120 | 33 | 29 | 33 | 29 | 0.878788 | 0.750000 |
| 23 | 55.206144 | 33 | 29 | 33 | 29 | 0.878788 | 0.750000 |
| 24 | 66.247373 | 33 | 29 | 33 | 29 | 0.878788 | 0.750000 |
| 25 | 79.496847 | 33 | 29 | 33 | 29 | 0.878788 | 0.750000 |

\* Với 3–4 tầng không có điểm nguồn HL: `0/0` không xác định. File máy đọc lưu `0.0` theo quy ước interface; biểu đồ dùng dấu rỗng riêng và ngắt đường đo ở hai cấu hình đó. Không tính đây là repeatability quan sát bằng 0. Với 5–9 tầng có nguồn hợp lệ nhưng không có điểm B, repeatability bằng 0 là kết quả có mẫu số thực.

Tại **18 tầng**, toàn bộ mảng điểm Harris A/B và HL A/B **khớp chính xác** dữ liệu lưu của R2.4 (`provenance.r24_reference_check` có bốn giá trị `true`); số đo HL `26/33=0.787879`, Harris `12/16=0.750000`. Tại **20–25 tầng**, HL giữ `29/33=0.878788`, hơn đối chứng **12.8788 điểm phần trăm** trên cặp ảnh này. Không chọn mốc 18 vì nó cho kết quả tốt nhất; đó là cấu hình tham chiếu đã có của R2.4.

Tái lập từ thư mục gốc, giữ nguyên kết quả đang bàn giao và ghi lần chạy đối chiếu ra thư mục riêng:

```bash
.venv/bin/python -m r2.a1_experiment --output-dir /tmp/cv45-a1-reproduce
```

Bỏ tùy chọn `--output-dir` để xuất lại `r2/results/a1/`. Runner đọc đúng hai mảng ảnh từ NPZ R2.4, kiểm tra ảnh nguồn/resize/PNG, lưu toàn bộ điểm và khoảng cách, hash SHA-256 đầu vào/implementation cùng phiên bản môi trường; không sửa ảnh hoặc kết quả A3. Lần chạy lưu metadata Python `3.15.0`, NumPy `2.5.4`, SciPy `1.18.1`, OpenCV `5.0.0`, Matplotlib `3.11.2` trong JSON. Các phiên bản này mô tả môi trường đã chạy, không phải yêu cầu cứng cho máy người nhận.

## 6. Danh sách biểu đồ và ảnh đã tạo

| File trong `r2/results/a1/` | Nội dung |
| --- | --- |
| [`a1_repeatability.png`](results/a1/a1_repeatability.png) | Đường HL theo 23 số tầng và đường Harris cố định; trục, chú thích và trạng thái tạm; tách hai mẫu số rỗng |
| [`a1_keypoints.png`](results/a1/a1_keypoints.png) | Số điểm HL A/B theo số tầng; các đường Harris cố định để so sánh |
| [`a1_comparison_n18.png`](results/a1/a1_comparison_n18.png) | 2×2: Harris/HL trên A/B, mốc R2.4 18 tầng; dấu vị trí và vòng `√2σ` để minh họa tỉ lệ |
| [`a1_log_profiles.png`](results/a1/a1_log_profiles.png) | LoG chuẩn hóa tại hai ứng viên Harris thật, một giữ và một loại; chỉ rõ sigma đang được kiểm tra |
| [`a1_results.csv`](results/a1/a1_results.csv) | 23 dòng cấu hình, số điểm/hợp lệ/khớp, số vị trí duy nhất, repeatability tạm và trường chính thức rỗng |
| [`a1_results.json`](results/a1/a1_results.json) | Toàn bộ bảng, định nghĩa phép đo, tham số, nguồn, SHA-256, môi trường, ví dụ LoG và giới hạn |
| [`a1_points.npz`](results/a1/a1_points.npz) | A/B float64, điểm Harris, điểm HL và sigma từng cấu hình; khoảng cách gần nhất, mặt nạ nguồn hợp lệ |
| [`a1_scale_selection.csv`](results/a1/a1_scale_selection.csv) | 32 dòng chẩn đoán (16 tầng nội bộ × 2 ảnh) tại 18 tầng: ứng viên Harris, điểm giữ/loại sau LoG |

Notebook có **6 PNG output** (ảnh đầu vào, repeatability, số keypoint, so sánh tại 18 tầng, ứng viên/điểm giữ theo tầng và profile LoG), cùng bảng HTML 23 dòng và stream số liệu trong **12 output** của code cell mới. Dữ liệu trực quan hóa đều tính từ kết quả thực, không đọc lại một đường cong được dựng sẵn.

Ảnh đầu vào tiếp tục nằm tại `anh/r2_a3_original.png`, `anh/r2_a3_scaled_3x.png`. Mọi ảnh kết quả A1 mới nằm trong `r2/results/a1/`; không dồn ảnh kết quả vào `anh/`. NPZ giữ mảng float64 và điểm phát hiện để đối chiếu, không suy ngược điểm từ hình raster.

## 7. Phân tích cơ chế dựa trên kết quả

### 7.1. Hiện tượng thực sự đo được

- **3–4 tầng:** HL không có điểm ở A lẫn B; metric không có mẫu số. **5–9 tầng:** A đã có 12–25 điểm nhưng B vẫn rỗng, nên số đo có mẫu số thực bằng 0.
- **9→10→11 tầng:** điểm B tăng `0→12→24`, điểm A `25→26→30`; repeatability `0→12/26=0.461538→24/30=0.800000`. Đây là vùng thay đổi mạnh khi mở dải sigma, thể hiện khác biệt rõ so với Harris cố định 0.75.
- **11–15 tầng:** repeatability không đơn điệu: `0.8` ở 11–12, giảm `25/32=0.781250` ở 13 rồi `25/33=0.757576` ở 14–15. Thêm nguồn A không đi cùng số khớp tăng tương ứng: từ 12→13 tầng mẫu số tăng 30→32, tử số chỉ 24→25; từ 13→14 mẫu số tăng 32→33, tử số giữ 25. Vì vậy nhiều điểm hơn vẫn có thể làm tỉ lệ giảm.
- **16–18 tầng:** cùng `33/26` điểm A/B, khớp `26/33=0.787879`; **19** tầng được `28/33=0.848485`; **20–25** cùng `33/29` điểm và `29/33=0.878788`. Đó là vùng ổn định quan sát được trong phạm vi quét, chưa chứng minh bão hòa vĩnh viễn khi tiếp tục tăng số tầng.
- Trong toàn bộ bảng này, số vị trí duy nhất bằng số keypoint A/B; không có lặp tọa độ giữa các sigma được giữ. Metric vẫn cho phép đếm riêng các tọa độ lặp nếu một ảnh khác sinh ra chúng.

Số điểm HL của A và B tăng không giảm trong phép quét này. Điều đó phù hợp với việc nối thêm tiền tố tháp và giữ ngưỡng từng tầng: một điểm ở tầng nội bộ cũ có cùng Harris/LoG và cùng hai láng giềng, nên không đổi điều kiện giữ; thêm tầng trên chỉ cho phép xét thêm tầng cuối cũ. Tính chất đó không kéo theo repeatability tăng đơn điệu vì cả mẫu số và tập đích cùng đổi. Nó cũng không được mặc nhiên áp dụng nếu thay ngưỡng thành cực đại toàn tháp.

### 7.2. Đại lượng nào đổi và ở bước nào?

Harris cổ điển tính tensor cấu trúc đã chuẩn hóa `M=σD² G(σI)∗[[Lx²,LxLy],[LxLy,Ly²]]`, rồi `R=det(M)−k(tr M)²`, NMS không gian và ngưỡng. Với sigma cố định, sau phóng 3× cấu trúc có kích thước tương đối khác so với cửa sổ đạo hàm/tích hợp; tọa độ cực đại đáp ứng có thể dịch. Đối chứng không có bước tìm sigma đặc trưng.

HL dùng lại đúng Harris đó ở mỗi `σ_n`, với `σI=σ_n`, `σD=0.7σ_n`. Điểm chỉ đi tiếp khi vừa là cực đại không gian, vừa vượt `0.01 max(R_n)` của tầng. Sau đó tính `Q_n(x)=σ_n²|Lxx(x;σ_n)+Lyy(x;σ_n)|`. Hệ số `σ_n²` bù sự suy giảm biên độ của đạo hàm bậc hai theo độ mờ, để việc so cực trị theo sigma có ý nghĩa; nó không tạo ra cực trị cho mọi cấu trúc và không đảm bảo mọi ứng viên Harris được giữ.

Bộ lọc cuối giữ ứng viên tại **cùng pixel** khi `Q_n>Q_(n−1)` và `Q_n>Q_(n+1)` đồng thời `Q_n>log_thresh`. Không lấy tầng có `R` lớn nhất thay cho điều kiện LoG, không so LoG ở một pixel đã dịch theo tầng và không giữ hai đầu tháp. Ở đây `log_thresh=0`, nên các ứng viên có LoG dương vẫn có thể bị loại vì không phải đỉnh chặt theo sigma.

Khi tăng `n_levels`, `sigma0`, `xi`, `k`, hai ngưỡng và công thức đo đều giữ nguyên. Đại lượng thực sự thay đổi là **phạm vi sigma có mặt và phạm vi tầng có đủ hai láng giềng để xét**. Ví dụ 9 tầng chỉ xét đến sigma `4.299817`; 10 tầng cho phép xét thêm `5.159780` và có 12 điểm B đầu tiên; 11 tầng cho phép xét `6.191736` và có thêm 12 điểm B. Các điểm được bổ sung này giải thích trực tiếp vùng tăng mạnh 9→11 tầng. Tại n=18, CSV theo tầng xác nhận B giữ 12 điểm ở sigma `5.159780` và 12 ở `6.191736`, trong khi A đã giữ 12 ở `2.073600` và 12 ở `2.488320`. B cần dải lớn hơn trên dữ liệu phóng 3×; các sigma lấy mẫu không được kết luận phải đúng tỉ lệ 3 cho từng cặp điểm nếu chưa ghép theo sigma.

### 7.3. Vì sao ứng viên Harris bị loại? Bằng chứng cụ thể

Tại mốc 18 tầng, chẩn đoán trên **16 tầng nội bộ** có:

| Ảnh | Tổng ứng viên Harris theo tầng | HL giữ | Loại qua bộ lọc LoG | Tỉ lệ loại |
| --- | ---: | ---: | ---: | ---: |
| A | 149 | 33 | 116 | 77.8523% |
| B | 227 | 26 | 201 | 88.5463% |

Các tổng 149/227 đếm các bản ghi `(row,col,sigma)` trước lọc tỉ lệ, có thể trùng pixel qua tầng. Không so chúng như cùng một tập 16 điểm của Harris cố định. Cả `nms_2d` và ngưỡng Harris đã áp dụng trước khi đếm ứng viên; chênh lệch giữ/loại ở đây là tác động của điều kiện LoG, không phải thay đổi NMS.

Hai ví dụ tự động lấy từ ứng viên thật của A ở `σ=8.916100448`:

| Trường hợp | `(row,col)` | Harris R | LoG tầng trước | LoG hiện tại | LoG tầng sau | Quyết định |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| Giữ | `(36,96)` | 0.000334234410 | 0.385154499 | 0.393077187 | 0.380989471 | Lớn hơn cả hai láng giềng, LoG dương |
| Loại | `(95,26)` | 0.000070478789 | 0.273003134 | 0.327318163 | 0.340170888 | LoG vẫn tăng sang tầng sau, không phải cực đại tại sigma đang xét |

Điểm bị loại vẫn có đáp ứng Harris dương, là ứng viên không gian hợp lệ ở tầng này và vượt ngưỡng; chỉ “có góc Harris” chưa đủ để trở thành keypoint HL. Hình `a1_log_profiles.png` minh họa toàn bộ profile LoG của hai pixel; một pixel có thể có đỉnh LoG ở tầng khác nhưng vẫn cần đồng thời là ứng viên Harris ở đúng tầng đó mới được giữ.

### 7.4. Kết luận trong phạm vi khảo sát

Với cặp ảnh bốn hình chữ nhật, phép phóng 3× và metric vị trí A→B tạm này, HL ở 20–25 tầng có tỉ lệ `0.878788`, cao hơn Harris cố định `0.75` khoảng **12.88 điểm phần trăm**. Ở 10 tầng HL còn thấp hơn Harris (`0.461538`); ở 11–12 cao hơn nhưng sau đó giảm trước khi tăng lại. Bằng chứng ủng hộ vai trò của dải sigma đủ rộng và bước chọn cực trị LoG, không ủng hộ phát biểu “HL luôn tốt hơn” hoặc “cứ tăng tầng là repeatability tăng”.

**Cơ chế có kiểm tra:** thêm tầng làm một số sigma trước đây ở biên trở thành tầng nội bộ; điểm B và số khớp tăng đúng các mốc quan sát; bộ lọc LoG loại nhiều ứng viên Harris không có đỉnh theo tỉ lệ. **Giả thuyết chưa kiểm chứng:** dải sau 25 tầng tiếp tục không thêm thông tin, ưu thế trên ảnh tự nhiên/nhiễu hoặc sigma ghép tương ứng đúng 3×. Phép quét hiện đã tạo đường cong có vùng tăng, giảm và ổn định; chưa cần tự đổi thiết kế sang một trục khác để tạo khác biệt. Các khảo sát bổ sung có thể là ξ, `log_thresh`, nhiều ảnh và nhiều hệ số resize khi nhóm muốn kiểm tra tính khái quát.

Giới hạn: một cặp tổng hợp ít cấu trúc, một hệ số phóng, không nhiễu/biến đổi chiếu sáng; dãy sigma rời rạc và ảnh hữu hạn với biên `reflect`; sigma lớn có thể đáp ứng toàn vật thể hoặc biên ảnh; ngưỡng tương đối từng tầng cho tập ứng viên khác với chính sách toàn tháp. Metric có hướng, dung sai 3 px trong B (tương đương 1 px ở A theo hệ số phóng), ghép nhiều-đối-một, không xét sigma, không kiểm tra descriptor hoặc danh tính góc vật lý. Vì vậy số đo cao không chứng minh toàn bộ đặc trưng bảo toàn tỉ lệ, và cần đối chiếu R3.1 trước nghiệm thu chính thức.

## 8. Kết quả kiểm thử

Kiểm thử R2 được chạy trước; sau đó kiểm tra R1/R2 và toàn dự án:

| Lệnh / kiểm tra | Kết quả thực tế |
| --- | --- |
| `.venv/bin/python -m pytest r2 -q` | **170 passed**, 8.81 s; gồm 158 test R2 sẵn có và 12 test bàn giao A1 mới |
| `.venv/bin/python -m pytest r1 r2 -q` | **190 passed**, 9.15 s; toàn bộ kiểm tra R1 và R2 thành công |
| `.venv/bin/python -m pytest -q` | **1 lỗi khi thu thập test**, 0.67 s, exit code 2; lỗi ngoài R2, mô tả bên dưới |
| `.venv/bin/python -m r2.a1_experiment --output-dir /tmp/cv45-a1-reproduction` | Chạy lại thật đủ 23 cấu hình; **7 file CSV/JSON/PNG giống từng byte**, **121 mảng NPZ bằng nhau chính xác** với bản bàn giao |
| `nbformat.validate` | Notebook chính hợp lệ; cell R2 mới không có output lỗi |
| Kernel mới, thực thi theo thứ tự notebook trên bản sao chỉ có notebook + `anh/` | **Thành công**, 10 code cell có count liên tục 1–10, không lỗi; không có module `r1/` hoặc `r2/` để import |
| So sánh baseline và `git diff --check` | **Đạt**; chỉ hai file đã theo dõi bị sửa, 60 cell được bảo vệ và metadata notebook giữ nguyên |

**Lỗi toàn dự án:** khi thu thập `r5/test_r5.py`, `r5/srg_tools.py:28` import module R4 gây `ModuleNotFoundError: No module named 'r4'`; nhánh fallback tại dòng 38 tiếp tục lỗi `ModuleNotFoundError: No module named 'region_growing'`. Repo chưa có module R4 phụ thuộc. Không sửa file hoặc hàm của R4/R5, không bỏ qua lỗi này để báo toàn repo thành công. Bộ test R1/R2 nêu trên vẫn chạy độc lập và đạt.

**Bằng chứng số học:** test đối chiếu toàn bộ CSV với JSON, phân tích bảng HTML 23 dòng trong output notebook và so từng giá trị với JSON; dùng vòng lặp tọa độ độc lập để tính lại miền hợp lệ, khoảng cách và tử/mẫu số; chạy lại bộ phát hiện thật ở các mốc 3/10/18/25 tầng; kiểm tra ứng viên, số điểm giữ/loại và profile LoG. Hash ghi trong JSON khớp file hiện tại. Test giao diện nhận một callable đo cung cấp riêng chỉ xác minh adapter, không phải thử nghiệm implementation R3.1 chính thức.

**Bằng chứng notebook:** bản sao `/tmp/r25-final-solo/bt1_TEN_NHOM.ipynb`, chỉ đi kèm `anh/`, đã chạy Restart & Run All theo đúng thứ tự cell bằng kernel mới:

```bash
MPLCONFIGDIR=/tmp/cv45-r25-notebook-mpl \
IPYTHONDIR=/tmp/cv45-r25-ipython \
JUPYTER_CONFIG_DIR=/tmp/cv45-r25-jupyter \
.venv/bin/python -m jupyter nbconvert --to notebook --execute --inplace \
  --ExecutePreprocessor.timeout=300 \
  /tmp/r25-final-solo/bt1_TEN_NHOM.ipynb
```

Notebook chính lưu output R2 từ một lượt thực thi kernel mới với 9 code cell gốc rồi code R2 mới; chỉ chuyển output/count của cell R2 được phép sửa về file chính. Vì yêu cầu bảo toàn output của role khác, 9 count gốc `1..9` và output cũ giữ nguyên; cell A1 mới có count `10`, không đánh số lại toàn file chính theo thứ tự vật lý. Dòng “Tổng thời gian chạy notebook: 2.36 s” ở footer cũ cũng giữ nguyên, **không phải thời gian chạy phép quét mới**. Bản sao Run All nói trên kiểm tra lại thứ tự thực thi thực tế; thành công này vẫn chưa chứng minh các placeholder R3/R4/R5 đã đủ nội dung nộp bài.

Đã trực tiếp xem **4 PNG lưu trong artifacts** và **6 PNG output mới trong notebook**: hình đúng nguồn, đầy đủ tiêu đề/trục/chú thích, không cắt nhãn; đường cong và các số chú thích khớp số liệu. Prompt nguyên văn người dùng nằm ngay phía trên code cell mới và đã được kiểm tra bằng so sánh chuỗi.

## 9. Vấn đề còn phụ thuộc R3.1

Repo chưa có thư mục `r3/` và chưa có hàm `repeatability` chính thức. Không gọi phép đo tạm là “kết quả R3” và không thay placeholder đo đạc của R3 bằng một hàm do R2 viết. JSON để `hl_repeatability_official=null`, `harris_repeatability_official=null` ở từng cấu hình và `baseline.official_r3_repeatability=null`; bảng/biểu đồ/notebook ghi rõ chưa đối chiếu.

Khi nhận R3.1, dùng tùy chọn `--repeatability-module <module_cua_R3>` của runner để gọi giao diện chính thức với các cột `(row,col,response)`, giữ nguyên điểm phát hiện `(row,col,sigma,response)` trong dữ liệu. Chạy vào thư mục đối chiếu riêng để giữ bản chẩn đoán ban đầu:

```bash
.venv/bin/python -m r2.a1_experiment \
  --output-dir /tmp/cv45-a1-r3-crosscheck \
  --repeatability-module <module_cua_R3>
```

Cần kiểm tra chiều A→B, `img_shape` là ảnh B, quy ước tâm pixel, miền xét, biên `≤eps`, xử lý rỗng, ghép nhiều-đối-một và việc bỏ qua sigma. Nếu định nghĩa R3 khác, phải báo hai số đo theo đúng định nghĩa; không ép chúng bằng nhau hoặc sửa số liệu gốc. Sau đối chiếu, R1/R2 cập nhật notebook và trạng thái nghiệm thu. Giới hạn chỉ so vị trí vẫn tồn tại ngay cả khi số đo hai implementation khớp.

## 10. Đánh giá từng tiêu chí

| Tiêu chí | Đánh giá | Lý do / giới hạn |
| --- | --- | --- |
| Đọc PDF, hai tab Sheet và tài liệu repo; truy vết yêu cầu | **Đạt** | Đã đọc nguồn và ghi ô/mục cụ thể; không suy đoán nội dung nguồn chưa truy cập |
| Giữ phạm vi R2.5–R2.6 và tái sử dụng R1/R2 | **Đạt** | Không đổi bộ phát hiện, R2.4 hay cell của role khác |
| Quét số tầng có kiểm soát, lưu tham số và kết quả thật | **Đạt** | 23 cấu hình, Harris cố định; CSV/JSON/NPZ và output notebook |
| Có bằng chứng khác biệt, số đo và đường cong | **Đạt** với metric chẩn đoán | Phân tích dựa vào kết quả thực trong phạm vi dữ liệu; không khái quát ưu thế |
| Giải thích đại lượng/bước tính/cơ chế và giới hạn | **Đạt** | Công thức Harris, LoG chuẩn hóa và điều kiện cực đại; phân biệt quan sát với giả thuyết |
| Notebook A1 đủ mục tiêu, ảnh, tham số, code, bảng, biểu đồ, phân tích và output | **Đạt** | Cell R2 mới đã chạy và lưu output; prompt ngay phía trên |
| R2.1–R2.4 và cell/output của role khác không bị đổi | **Đạt** | So sánh baseline, hash và kiểm thử bàn giao; xem mục 8 |
| Repeatability theo hàm chính thức R3.1 | **Chờ đối chiếu** | Chưa có R3.1; không thể nghiệm thu metric chính thức |
| Thống nhất tài liệu ngưỡng Harris toàn tháp / từng tầng | **Chờ đối chiếu** | Tài liệu chung và triển khai hiện có còn mâu thuẫn; không thay thuật toán trong lượt này |
| Tất cả kiểm thử toàn dự án chạy thành công | **Chưa đạt** | Phần R5 còn phụ thuộc module R4 chưa bàn giao; xem lỗi thực tế mục 8 |
| Toàn bộ notebook đủ nội dung nộp bài và tên nhóm cuối cùng | **Chưa đạt** | Còn placeholder R3/R4/R5; `TEN_NHOM` chưa xác nhận, thuộc tích hợp toàn nhóm |

## 11. Danh sách thay đổi Git và nội dung cần kiểm tra thủ công

Trước sửa, working tree sạch trên nhánh `r2-harris-laplace-pr`. Chỉ các file liệt kê ở mục 3 và tài sản `r2/results/a1/` thuộc lượt sửa này. Không commit, push hoặc merge.

| Trạng thái Git | File |
| --- | --- |
| `M` | `bt1_TEN_NHOM.ipynb` |
| `M` | `r2/test_scale_verification.py` |
| Mới | `r2/a1_experiment.py`, `r2/test_a1_experiment.py`, `r2/a1_experiment_report.md` |
| Mới — dữ liệu | `r2/results/a1/a1_results.csv`, `a1_results.json`, `a1_points.npz`, `a1_scale_selection.csv` |
| Mới — hình | `r2/results/a1/a1_repeatability.png`, `a1_keypoints.png`, `a1_comparison_n18.png`, `a1_log_profiles.png` |

Tổng cộng **2 file đã có được sửa và 11 file mới**. Các file thuật toán R1/R2.1–R2.3, `scale_verification.py`, toàn bộ `results/r24/`, `anh/`, tài liệu cũ và phần R3/R4/R5 không thuộc diff. Đối chiếu SHA-256 của toàn bộ file đã theo dõi với baseline và `git diff --check` xác nhận phạm vi trên, không lỗi khoảng trắng. So sánh cấu trúc notebook với bản chụp trước sửa xác nhận 60 cell được bảo vệ và metadata cấp notebook giữ nguyên hoàn toàn; 3 cell mới nằm sát cell R2 được phép sửa. Không có nội dung của role khác trong placeholder Cặp 1 ban đầu nên không có xung đột quyền sở hữu cell.

Người nhận bàn giao cần kiểm tra thủ công:

1. Mở đúng mục **Cặp 1 — Harris–Laplace (A1) vs Harris (R2)** trong notebook, xem bảng đầy đủ, nhãn/chú thích đồ thị và output thực đã lưu; không nhầm kiểm chứng A1 bàn cờ của R1 với thí nghiệm A1 Harris–Laplace.
2. Đọc và xác nhận lựa chọn ảnh, giả thuyết, phép quét, nhận xét và prompt theo trách nhiệm sinh viên; kết luận chỉ áp dụng dữ liệu/cấu hình đang khảo sát.
3. Thống nhất với R1 về ngưỡng Harris từng tầng hay toàn tháp trước khi dùng chung tài liệu; nếu đổi chính sách sau này phải chạy lại thí nghiệm và kiểm chứng liên quan.
4. Nhận R3.1, đối chiếu metric từ điểm đã lưu và cập nhật trạng thái; không dùng số đo tạm như chứng nhận chính thức.
5. R1 kiểm tra tên notebook, nhận phần R3/R4/R5 còn thiếu và thực hiện Restart & Run All cuối cùng cho bài nộp hoàn chỉnh. Việc notebook hiện thực thi qua placeholder không chứng nhận đã đủ 15 hàm/10 kiểm chứng/3 cặp thí nghiệm.
