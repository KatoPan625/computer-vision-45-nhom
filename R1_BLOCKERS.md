# R1 — Danh sách vướng mắc (blocker)

Cập nhật: 10/11/2026 (các điểm giao diện đã chốt, xem `docs/INTERFACE.md`). R1 không làm thay việc của role khác; dưới đây là cái cần, cái R1 tạm làm, và hạn.

| # | Việc / Role | Cần gì | R1 tạm làm gì | Hạn |
|---|---|---|---|---|
| 1 | `repeatability` — **R3** (R3.1) | Hàm thật đúng chữ ký `repeatability(pts_a, pts_b, transform, img_shape, eps=3.0)` | Notebook kiểm chứng A2 tự gọi `repeatability` nếu đã có, nếu chưa thì in "CHỜ R3 BÀN GIAO". R1 chạy thử bằng một stub tạm cục bộ (không push, không vào notebook): A2 cho 1.000 với eps=3 px, 21/21 điểm. | 13/11 |
| 2 | `thresh_rel` của `harris_laplace` — **R2** | — | **Đã chốt**: max(R) trên toàn bộ các tầng (INTERFACE mục 5) | Đã xử lý |
| 3 | Thang ảnh [0,1] và mode biên — **R2, R4, R5** | — | **Đã chốt**: `float64` [0,1], Gaussian `reflect`, đạo hàm `np.gradient` (INTERFACE mục 1–2) | Đã xử lý |
| 4 | Dạng `seeds` và quy ước nhãn — **R4/R5** | — | **Đã chốt**: seed là pixel `(row, col)`, nhãn i = chỉ số seed; quy tắc phá hòa, lazy/frozen, boundary_mask ở INTERFACE mục 11–15 | Đã xử lý |
| 5 | `grid_occupancy` — **R3** (A5) / giảng viên | Đề gọi là "hàm cho sẵn" nhưng không kèm mã | **Đã chốt** định nghĩa + mã tham chiếu lưới 10×10 (INTERFACE mục 10); thay nếu giảng viên cung cấp bản chính thức | Đã xử lý |
| 6 | Tên notebook `bt1_<Nhom>.ipynb` — **cả nhóm / giảng viên** | Tên nhóm chính thức | File tạm tên `bt1_TEN_NHOM.ipynb` (ký tự `<>` không hợp lệ trên Windows); đổi tên khi xác nhận | 19/11 |
| 7 | Hướng dẫn AI nội bộ — **đã cập nhật** | Yêu cầu hiện hành cho phép agent hỗ trợ toàn bộ phạm vi R1 | Đã bỏ gate tự viết/cell rỗng/prompt từng cell trong phần R1. Bản đề nguồn giữ nguyên. | Đã xử lý |
| 8 | Công thức (1), (2), (4), (5) — **R1** | — | **Đã đối chiếu PDF gốc**: R1 khớp (1), (2); (4), (5) ghi lại trong INTERFACE mục 3, 8, 13 | Đã xử lý |
| 9 | Quyền truy cập repo — **R1** | — | Đã mời R2–R5 vào `KatoPan625/computer-vision-45-nhom` (nhánh `main`); 2 lời mời đang chờ chấp nhận | 11/11 |

## Phần R2–R5 trong notebook đang là placeholder
A.1 (R2), A.2 + A.3 (R3), A3 (R2), A5 (R3), B.0 (R4/R5), B1–B2 (R4), B3–B5 (R5), 3 cặp thí nghiệm (R2, R3, R4/R5).
Khi bàn giao: gửi R1 cell code + output + nhận xét dựa trên kết quả; prompt cũ giữ như lịch sử; R1 thay đúng cell "CHỜ … BÀN GIAO".
