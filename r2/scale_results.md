# R2.4 / A3 - Kiểm chứng thay đổi tỉ lệ 3 lần

**Trạng thái: số đo chẩn đoán tạm thời; chưa thay thế kết quả từ hàm R3.1.**

## Yêu cầu và phạm vi

- PDF mục 3.7/A3: cùng một hình ở hai tỉ lệ, phóng to 3 lần; báo cáo repeatability của Harris cổ điển và Harris-Laplace.
- R2.4 phụ thuộc phần phát hiện R2.3 và hàm đo `repeatability` của R3.1.
- Repo hiện chưa có `repeatability` của R3.1. Dùng công thức kiểm tra độc lập tạm thời; phần R3 trong notebook vẫn chờ bàn giao.
- Đã tích hợp ba hàm R2.1-R2.3, hình, hai số đo và mô tả ánh xạ vào đúng mục A.1/A3 của notebook chung. Không thực hiện quét tham số R2.5 hay phân tích hoàn thiện R2.6.

## Tái lập

Chạy từ thư mục gốc dự án:

```bash
.venv/bin/python -m r2.scale_verification
```

Sau khi R3 bàn giao, chạy lại với tên module thực tế:

```bash
.venv/bin/python -m r2.scale_verification --repeatability-module <module_cua_R3>
```

Script truyền điểm dạng `(row, col, response)` cho hàm R3, giữ dữ liệu phát hiện gốc trong NPZ. Hàm R3 chưa được gọi hoặc kiểm chứng ở lượt chạy hiện tại; trường `official_r3_repeatability` trong JSON là `null`.

Notebook chứa trực tiếp ba hàm R2 và kiểm chứng A3, không cần import file `.py` của R2 khi nộp. Chạy Restart & Run All để tính lại. Khi phần A.3 của R3 đã định nghĩa `repeatability`, cell A3 sẽ gọi thêm hàm đó và in kết quả riêng; khi chưa có, output ghi rõ `CHỜ R3.1`.

Mỗi lần chạy đều xuất đủ ba ảnh vào `anh/` ở gốc dự án:

- [Ảnh A gốc](../anh/r2_a3_original.png): **128 hàng x 160 cột**.
- [Ảnh B phóng 3 lần](../anh/r2_a3_scaled_3x.png): **384 hàng x 480 cột**.
- [Hình so sánh](../anh/r2_a3_scale_comparison.png): **1440 hàng x 1920 cột**.

Ảnh A và B được xuất trực tiếp từ chính mảng `image_a`, `image_b` của thí nghiệm,
dưới dạng PNG xám 16 bit (làm tròn `65535 * intensity`). Các bước phát hiện điểm
và tính số đo vẫn dùng mảng `float64` gốc, không đọc ngược ảnh PNG đã lượng tử hóa.
Dữ liệu chính xác được giữ trong NPZ; sai số lượng tử hóa ảnh xuất không quá
`0.5 / 65535` theo thang [0,1].

## Dữ liệu, tham số và ánh xạ

- A: ảnh tổng hợp `128 x 160`, nền 0.1, bốn hình chữ nhật với kích thước/độ tương phản khác nhau; làm mờ Gaussian `sigma=1.0`, `reflect`. Dữ liệu `float64` trong `[0,1]`.
- B: `384 x 480`, tạo trực tiếp từ A bằng `cv2.resize(..., fx=3, fy=3, interpolation=cv2.INTER_LINEAR)`.
- Ánh xạ tâm pixel A sang B: `row_B = 3 * (row_A + 0.5) - 0.5 = 3*row_A + 1`; tương tự cho `col`. Không dùng nhầm `(3*row, 3*col)` với quy ước tâm pixel của resize này.
- Harris: giữ cùng `sigma_i=2.0`, `sigma_d=1.4`, `k=0.04`, `thresh_rel=0.01` ở cả hai ảnh.
- Harris-Laplace: giữ cùng một dãy `scale_pyramid(1.2, 1.2, 18)` ở cả hai ảnh, xấp xỉ `[1.2, 26.6233]`; `k=0.04`, `thresh_rel=0.01`, `log_thresh=0.0`. Dùng quy ước R2.3 đã chốt: ngưỡng theo từng tầng, bỏ tầng đầu/cuối.
- Chỉ dùng một cấu hình cố định. Dải sigma rộng để bao phủ cấu trúc sau phóng 3 lần; không nhân sẵn sigma của B với 3 để cấp trước tỉ lệ đúng cho bộ phát hiện.

## Định nghĩa số đo chẩn đoán

Chiếu từng điểm nguồn A sang B. Chỉ xét điểm chiếu nằm trong miền tâm pixel B: `0 <= row <= H_B-1`, `0 <= col <= W_B-1`.

Một điểm nguồn khớp khi khoảng cách Euclid tới ít nhất một điểm B không quá `eps=3.0` pixel **trong ảnh B**. Số đo bằng số điểm nguồn khớp chia cho số điểm nguồn hợp lệ.

Đây là phép đo có hướng A sang B, cho phép nhiều điểm nguồn khớp cùng một điểm đích; chỉ so vị trí, không ghép theo sigma. Không thay bằng ghép một-đối-một hoặc tự ý khử điểm nhiều tỉ lệ. Nếu không có điểm nguồn hợp lệ, script ghi giá trị 0.0 và mẫu số 0 để tránh diễn giải đó là kết quả đạt.

Script có kiểm tra nội bộ cho ánh xạ, loại điểm ngoài ảnh, khoảng cách đúng biên `eps`, trường hợp rỗng và khớp một phần.

## Kết quả lần chạy hiện tại

| Phương pháp | Điểm A | Điểm B | Nguồn hợp lệ | Khớp | Repeatability chẩn đoán |
| --- | ---: | ---: | ---: | ---: | ---: |
| Harris cổ điển | 16 | 16 | 16 | 12 | 0.750000 |
| Harris-Laplace | 33 | 26 | 33 | 26 | 0.787879 |

![Kết quả phát hiện ở ảnh A và ảnh B phóng 3 lần](../anh/r2_a3_scale_comparison.png)

Ở cấu hình và dữ liệu này, Harris-Laplace có số đo cao hơn khoảng **3.79 điểm phần trăm**. Cả hai phương pháp vẫn có điểm không lặp lại trong dung sai 3 pixel. Số điểm phát hiện giữa hai phương pháp khác nhau, nên không diễn giải số lượng điểm lớn hơn là tự động chính xác hơn. Một ví dụ và phép ghép nhiều-đối-một chưa chứng minh ưu thế tổng quát hay bất biến tỉ lệ hoàn hảo.

## Dữ liệu bàn giao và giới hạn

- `results/r24/r24_results.json`: tham số, định nghĩa phép đo, số điểm, kết quả và SHA-256 implementation dùng lúc chạy.
- `results/r24/r24_points.npz`: hai ảnh, dãy sigma, toàn bộ điểm, mặt nạ hợp lệ và khoảng cách gần nhất để R3 đối chiếu.
- `../anh/r2_a3_original.png`: ảnh A gốc của kiểm chứng, 128 hàng x 160 cột.
- `../anh/r2_a3_scaled_3x.png`: ảnh B phóng 3 lần, 384 hàng x 480 cột.
- `../anh/r2_a3_scale_comparison.png`: hình so sánh hai phương pháp.
- Khi có R3.1, chạy lại và đối chiếu định nghĩa miền xét, chiều ánh xạ, dung sai và cách ghép. Chưa nghiệm thu số repeatability chính thức của R2.4 khi thiếu phụ thuộc này.
