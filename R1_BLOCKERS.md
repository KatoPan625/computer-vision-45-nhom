# R1 — Danh sách vướng mắc (blocker)

Cập nhật phần bàn giao R2: 11/11/2026. R1 không làm thay việc của role khác; dưới đây là cái cần, cái R1 tạm làm, và hạn.

| # | Việc / Role | Cần gì | R1 tạm làm gì | Hạn |
|---|---|---|---|---|
| 1 | `repeatability` — **R3** (R3.1) | Hàm thật đúng chữ ký `repeatability(pts_a, pts_b, transform, img_shape, eps=3.0)` | Notebook kiểm chứng A2 tự gọi `repeatability` nếu đã có, nếu chưa thì in "CHỜ R3 BÀN GIAO". R1 chạy thử bằng một stub tạm cục bộ (không push, không vào notebook): A2 cho 1.000 với eps=3 px, 21/21 điểm. | 13/11 |
| 2 | `thresh_rel` của `harris_laplace` — **R2, đã chốt** | `max(R)` lấy theo từng tầng | Đã cài và tích hợp vào A.1 notebook; xem `r2/REVIEW_R2_1_TO_R2_4.md` | Đã xử lý 11/11 |
| 3 | Thang ảnh [0,1] và mode biên — **R2, R4, R5** | Cả nhóm xác nhận ảnh `float64` [0,1] (ảnh hưởng ngưỡng `T` của R4, `log_thresh` của R2) và Gaussian `mode="reflect"` | R1 đã cài theo đề xuất này | 11/11 |
| 4 | Dạng `seeds` và quy ước nhãn — **R4/R5** | `[(row, col), ...]` hay cho phép seed là vùng; nhãn vùng i = i? | Ghi là điểm mở trong `docs/INTERFACE.md` | 12/11 |
| 5 | `grid_occupancy` — **R3** (A5) / giảng viên | Đề gọi là "hàm cho sẵn" nhưng không kèm mã | Để placeholder A5 "CHỜ R3 BÀN GIAO"; R3 hỏi giảng viên nguồn hàm | 15/11 |
| 6 | Tên notebook `bt1_<Nhom>.ipynb` — **cả nhóm / giảng viên** | Tên nhóm chính thức | File tạm tên `bt1_TEN_NHOM.ipynb` (ký tự `<>` không hợp lệ trên Windows); đổi tên khi xác nhận | 19/11 |
| 7 | Hướng dẫn AI nội bộ — **đã cập nhật** | Yêu cầu hiện hành cho phép agent hỗ trợ toàn bộ phạm vi R1 | Đã bỏ gate tự viết/cell rỗng/prompt từng cell trong phần R1. Bản đề nguồn giữ nguyên. | Đã xử lý |
| 8 | Công thức (1), (2) (và (4), (5)) bị mất — **R1** (1,2), **R3** (4), **R4/R5** (5) | Đối chiếu với PDF gốc | R1 dùng công thức Harris chuẩn: `M = sigma_d^2 * G(sigma_i) * [Lx², LxLy; LxLy, Ly²]`, `R = det M − k·(tr M)²`; ghi chú trong ô đầu notebook | 12/11 |
| 9 | Quyền truy cập repo — **R1** | Mời R2–R5 vào repo nhóm private `KatoPan625/computer-vision-45-nhom` (nhánh `main`) | Đã push bản dùng chung; nhóm thống nhất quy trình nhánh/PR | 11/11 |

## Phần bàn giao R2 và placeholder còn lại
A.1 (R2.1–R2.3) và A3 (R2.4) đã tích hợp vào notebook. A3 hiện in hai số đo độc lập và hình phóng 3×; tự gọi thêm `repeatability` khi R3 định nghĩa hàm ở A.3. Chưa nghiệm thu số đo chính thức của R2.4 trước khi có R3.1.

R2 đã xác nhận thang ảnh `[0,1]` và Gaussian `reflect` như R1; dòng 3 còn chờ R4/R5.

Còn placeholder: A.2 + A.3 (R3), A5 (R3), B.0 (R4/R5), B1–B2 (R4), B3–B5 (R5), 3 cặp thí nghiệm (R2.5–R2.6, R3, R4/R5).
Khi bàn giao: gửi R1 cell code + output + nhận xét dựa trên kết quả; prompt cũ giữ như lịch sử; R1 thay đúng cell "CHỜ … BÀN GIAO".
