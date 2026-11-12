# R4 — Region Growing và SRG

Tệp `region_growing.py` cài đặt các hàm phân đoạn trong Phần B:

- `region_growing_classic(img, seeds, T, order="stack")` phát triển vùng theo ngưỡng, dùng ngăn xếp LIFO (`"stack"`) hoặc hàng đợi FIFO (`"queue"`). Hạt giống là tọa độ `(hàng, cột)`; nhãn có kiểu `int32`, pixel không đạt ngưỡng mang nhãn `-1`.
- `srg(img, seeds, connectivity=4, stale="lazy", tie="insertion")` phát triển đồng thời các vùng từ hạt giống bằng heap cực tiểu toàn cục. Hàm trả về `(labels, boundary_mask)` và gán nhãn mọi pixel. `stale="lazy"` dùng trung bình vùng hiện tại và kiểm tra lại phần tử trong heap; `"frozen"` dùng cường độ hạt giống. Quy tắc xử lý đồng hạng có tính tất định; `"random"` dùng thứ tự giả ngẫu nhiên cố định để có thể lặp lại kết quả.

Cả hai hàm nhận ảnh xám số hai chiều không rỗng. Các hạt giống phải có tọa độ `(hàng, cột)` phân biệt, nằm trong ảnh và được gán nhãn theo thứ tự đầu vào. SRG hỗ trợ liên thông 4 hoặc 8. `boundary_mask` đánh dấu các pixel ứng viên từng kề với nhiều hơn một vùng đã gán nhãn trong lúc phát triển; pixel được chọn vào vùng sau đó vẫn giữ dấu biên.

Bộ kiểm thử có hai phép so sánh có thể lặp lại: với ảnh gradient ngang mượt kích thước 5×7 và hạt giống tại `(2, 0)`, `(2, 6)`, lazy và frozen gán khác nhau cho hai pixel; với ảnh phẳng 3×5, quy tắc đồng hạng insertion và raster tạo ra bản đồ nhãn khác nhau.

Chạy kiểm thử trong thư mục này bằng lệnh:

```powershell
python -m unittest -v
```

## Ảnh tổng hợp và thí nghiệm R4

Không cần chuẩn bị ảnh đầu vào riêng. Tạo ảnh xám tổng hợp, hình so sánh các nhãn và bảng quét ngưỡng `T` bằng:

```powershell
python create_synthetic_experiment.py
```

Script tạo `synthetic_gradient.png` (ảnh đầu vào), `segmentation_comparison.png` (ảnh gốc, kết quả stack/queue/SRG và `boundary_mask`), `threshold_sweep.csv` cùng `threshold_sweep.png` (độ phủ và số pixel khác nhãn theo ngưỡng), và `flat_image_ties.png` (so sánh quy tắc phá hòa trên ảnh phẳng). Ảnh tổng hợp có hai vùng cường độ thấp/cao, dải chuyển tiếp mượt và một ít biến thiên cường độ; hai hạt giống được đặt ở hai phía. Trong hình so sánh, màu xám là pixel Region Growing chưa gán nhãn, còn hai màu nổi là hai vùng.

## Kiểm chứng và kết quả phần B (R4.4–R4.7)

Chạy script sẽ kiểm tra kích thước/kiểu dữ liệu của nhãn và mặt nạ biên, sau đó thực thi các kiểm chứng:

- **B1–B2:** SRG gán nhãn toàn bộ 21.600 pixel và tạo đúng hai vùng cho hai hạt giống.
- **B3:** chạy lại khi đảo thứ tự hạt giống; so nhãn sau khi quy đổi ID theo seed, để không nhầm việc đổi tên nhãn với thay đổi phân hoạch. Trên ảnh này, số pixel khác sau quy đổi là 0.
- **B4:** đo số pixel khác nhãn cho stack–queue, stack–SRG và queue–SRG trên cùng ảnh.
- **B5:** trên ảnh hằng 3×5, so hình dạng vùng và số pixel của từng nhãn theo insertion/raster/random; kết quả random có thể tái lập nhờ seed cố định trong cài đặt.

Với ảnh 120×180 đã chọn, tại `T=20`, stack và queue khác nhau 51 pixel; stack–SRG khác 2.561 pixel và queue–SRG khác 2.612 pixel. Khi tăng `T`, độ phủ tăng từ 370 pixel ở `T=0` lên 19.039 ở `T=20`, và đạt đủ 21.600 pixel tại `T=80`. Đây là điểm chuyển đáng chú ý: ngưỡng thấp chặn phát triển tại dải chuyển tiếp, còn ngưỡng đủ lớn cho Region Growing phủ toàn ảnh như SRG. Tuy vậy, ở `T=80`, stack và queue vẫn khác nhãn 217 pixel dù cả hai đều phủ ảnh. Cả hai cùng dùng điều kiện lệch so với trung bình vùng hiện tại, nhưng thứ tự LIFO/FIFO làm thay đổi thứ tự cập nhật trung bình và do đó thay đổi quyết định kết nạp pixel.

Trên ảnh phẳng, mọi độ tương phản SRG bằng nhau nên quy tắc phá hòa quyết định trực tiếp thứ tự phát triển và hình dạng vùng. Với hai seed ở hai đầu hàng giữa, insertion tạo ranh giới gần dọc và chia 9/6 pixel; raster gán 14/1 pixel; random tạo ranh giới gấp khúc và chia 7/8 pixel. Hình và số pixel của từng vùng được lưu trong `flat_image_ties.png` và in ra khi chạy script. Kết quả trên là quan sát của ảnh tổng hợp này, không phải bảo đảm thuật toán sẽ luôn cho các số đo tương tự trên ảnh khác.
