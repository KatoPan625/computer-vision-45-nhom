# Rà soát R2.1-R2.4 trước khi push

Ngày kiểm tra: 11/11/2026. Nguồn yêu cầu: `Computer_Vision_45.pdf`, đã đọc chữ và xem trực tiếp trang 3-5; đối chiếu thêm quy định thư viện/nộp bài ở trang 2 và mục 5.3 ở trang 9.

## Kết luận theo từng việc

| Việc | Yêu cầu PDF | Bằng chứng trong repo | Kết luận |
| --- | --- | --- | --- |
| R2.1 `scale_pyramid` | Mục 3.3, 3.6: dãy sigma hình học, đúng chữ ký/mặc định, mảng 1D | `harris_laplace.py`; kiểm thử chữ ký, công thức, số tầng, tăng nghiêm ngặt, kiểu dữ liệu và giới hạn float64 | Đạt phần cài đặt/kiểm thử |
| R2.2 `log_normalized` | Công thức (3), mục 3.6: `sigma**2 * abs(Lxx + Lyy)` | Gaussian chỉ làm mờ, sai phân hai lần theo từng trục; kiểm tra ảnh hằng, ảnh bậc hai, triệt tiêu hai đạo hàm trái dấu, biên reflect và bộ tham chiếu độc lập | Đạt phần cài đặt/kiểm thử |
| R2.3 `harris_laplace` | Mục 3.3, 3.6: Harris/NMS/ngưỡng ở mỗi tầng, sau đó cực đại LoG theo trục tỉ lệ; đầu ra `(N,4)` | Kế thừa tensor R1 đã nhân `sigma_d**2`, `sigma_d=0.7*sigma_i`; kiểm tra LoG chọn tầng khác argmax Harris, không có cực trị thì loại, so sánh nghiêm ngặt, ngưỡng, tầng biên, nhiều cực trị và bộ tham chiếu tổng hợp độc lập | Đạt phần cài đặt/kiểm thử |
| R2.4 / A3 | Mục 3.7, kiểm chứng 3: cùng hình phóng 3 lần, hai số repeatability | Script tái lập, ảnh trong `anh/`, dữ liệu điểm/ảnh NPZ, báo cáo JSON, cell notebook có output và nhận xét | Đã có bằng chứng và hai số đo độc lập; **chờ R3.1 để nghiệm thu số đo chính thức** |

`n_levels` là số lượng phần tử trả về (n từ 0 đến `n_levels-1`). Ngưỡng Harris-Laplace được lấy riêng từng tầng, LoG so sánh tại cùng pixel ở hai tầng kề. Tầng đầu/cuối không được chọn; dãy 1-2 tầng hợp lệ trả `(0,4)`. Các quy ước đã được ghi tại A.1 notebook và `docs/INTERFACE.md`.

## R2.4: kết quả đã chạy lại

| Phương pháp | Điểm A | Điểm B phóng 3 lần | Nguồn hợp lệ | Khớp | Số đo độc lập |
| --- | ---: | ---: | ---: | ---: | ---: |
| Harris | 16 | 16 | 16 | 12 | 0.750000 |
| Harris-Laplace | 33 | 26 | 33 | 26 | 0.787879 |

Ánh xạ tâm pixel của `cv2.INTER_LINEAR`: `(row, col) -> (3*row+1, 3*col+1)`. Mẫu số là số điểm nguồn có ảnh chiếu nằm trong miền tâm pixel B. Dung sai Euclid `<= 3 px` đo trong B; ghép có hướng A sang B, cho phép nhiều điểm nguồn khớp một điểm đích, chỉ so vị trí. Hai ảnh dùng cùng một dãy 18 sigma, không cấp trước sigma đã nhân 3 cho B.

Chênh lệch khoảng 3.79 điểm phần trăm trên một ảnh tổng hợp chưa chứng minh ưu thế tổng quát. Dữ liệu đã lưu toàn bộ điểm, khoảng cách gần nhất, mặt nạ hợp lệ và SHA-256 của hai module cài đặt để kiểm tra lại. `official_r3_repeatability` hiện vẫn `null`.

## Kiểm tra đã hoàn tất

- `.venv/bin/python -m pytest -q`: **178 passed** (20 R1, 145 R2.1-R2.3, 13 kiểm tra phép đo/dữ liệu bàn giao/notebook).
- `.venv/bin/python -m r2.scale_verification`: tái lập đúng hai số đo trên, xuất đủ ảnh và dữ liệu.
- `.venv/bin/python -m jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=180 bt1_TEN_NHOM.ipynb`: chạy thành công với kernel mới; cả 9 code cell có execution count liên tục, không có output lỗi.
- Notebook chứa trực tiếp ba hàm R2; AST của từng hàm khớp module `.py`. Không cần import module R1/R2 để chạy phần R2 trong notebook nộp.
- So với commit gốc, chỉ thay hai placeholder của R2 bằng code/giải thích/kiểm chứng. Nguồn các cell R1/R3/R4/R5 giữ nguyên; output được tính lại bằng Run All.
- Kiểm tra độc lập phép đo bằng vòng lặp: đúng chiều ánh xạ, mẫu số loại điểm ngoài ảnh, khoảng cách Euclid, biên `eps`, trường hợp rỗng và ghép nhiều-đối-một.
- Chạy lại bộ phát hiện từ ảnh NPZ và tham số JSON cho đúng điểm đã lưu; xác minh SHA-256 cài đặt. PNG xám 16 bit có đúng kích thước/cường độ lượng tử hóa từ ảnh float64; đã xem trực tiếp hình so sánh, nhãn và số đo không bị che/cắt.
- Kiểm tra phần cài đặt R2 chỉ dùng NumPy, số học và `scipy.ndimage.gaussian_filter` để làm mờ; không gọi bộ phát hiện góc dựng sẵn. `cv2.resize` chỉ tạo ảnh thí nghiệm, `cv2.imwrite` chỉ xuất ảnh kiểm chứng.

## Phần còn chờ và cách bàn giao

1. Repo chưa có `repeatability` của R3.1. Khi có, chạy script với `--repeatability-module <module_cua_R3>`; notebook tự gọi thêm hàm `repeatability` nếu đã định nghĩa ở A.3. Cần đối chiếu chiều ánh xạ, miền xét và dung sai trước khi nghiệm thu R2.4.
2. R2.5-R2.6 (quét tham số không tầm thường và phân tích thí nghiệm) thuộc bước tiếp theo; mục Cặp 1 vẫn là placeholder.
3. Notebook chung còn các placeholder của R3-R5 và tên nhóm chưa xác nhận. Trạng thái chạy được hiện tại chưa có nghĩa là toàn bộ bài đã đủ nội dung để nộp theo PDF.

Chi tiết dữ liệu và cách chạy với R3 nằm tại [scale_results.md](scale_results.md).
