# Giao diện chung — 15 hàm Bài tập 2 (R1.1)

Nguồn: đề mục 3.6 (Phần A) và 4.4 (Phần B). **Không đổi tên/tham số/mặc định.**
Chủ sở hữu theo tab "Chi tiết công việc" của bảng phân công.

## Quy ước dùng chung (đã đối chiếu với chữ ký trong đề — nhất quán)

| Mục | Quy ước | Căn cứ trong đề |
|---|---|---|
| Ảnh vào | xám 2D `float64`, thang [0,1]; hàm nhận `uint8` thì chia 255 | đề không quy định thang → **nhóm chốt** |
| Tọa độ | `(row, col)`, gốc trên-trái | `harris_classic` trả `(row, col, response)` |
| Điểm Harris | `(N,3)` `(row, col, response)`, giảm dần theo response; rỗng → `(0,3)` | 3.6 `harris_classic` |
| Harris–Laplace | `(N,4)` `(row, col, sigma, response)` | 3.6 `harris_laplace` |
| ANMS/top_n | `(n_keep,3)`; anms giảm dần theo bán kính r | 3.6 |
| Nhãn vùng | `int32`, `-1` = không thuộc vùng nào; sau `srg` mọi nhãn `>= 0` | 4.4 |
| `boundary_mask` | `bool`, cùng kích thước ảnh | 4.4 `srg` → `(labels, boundary_mask)` |
| `seeds` | danh sách tọa độ `(row, col)`; vùng i ↔ `seeds[i]` (nhãn = chỉ số seed) | đề không nói rõ → **nhóm chốt** (R4/R5) |
| `transform` (repeatability) | hàm `(row, col)` ở A → `(row, col)` ở B | 3.6 `repeatability` |

## Chữ ký 15 hàm

| # | Hàm | Chủ | Trả về |
|---|---|---|---|
| 1 | `gaussian_blur(img, sigma)` | R1 | ảnh float64 cùng kích thước |
| 2 | `structure_tensor(img, sigma_i, sigma_d)` | R1 | `(Mxx, Mxy, Myy)`, đã nhân `sigma_d**2` |
| 3 | `harris_response(img, sigma_i, sigma_d, k=0.04)` | R1 | R cùng kích thước ảnh |
| 4 | `nms_2d(response, window=3)` | R1 | mảng bool |
| 5 | `harris_classic(img, sigma_i=2.0, sigma_d=1.4, k=0.04, thresh_rel=0.01)` | R1 | `(N,3)` |
| 6 | `scale_pyramid(sigma0=1.2, xi=1.2, n_levels=10)` | R2 | mảng 1D `sigma_n = xi**n * sigma0` |
| 7 | `log_normalized(img, sigma)` | R2 | `sigma**2 * |Lxx + Lyy|` |
| 8 | `harris_laplace(img, sigmas, k=0.04, thresh_rel=0.01, log_thresh=0.0)` | R2 | `(N,4)` |
| 9 | `anms(points, n_keep, c_robust=0.9)` | R3 | `(n_keep,3)` giảm dần theo r |
| 10 | `top_n(points, n_keep)` | R3 | `(n_keep,3)` |
| 11 | `repeatability(pts_a, pts_b, transform, img_shape, eps=3.0)` | R3 | float trong [0,1] |
| 12 | `region_growing_classic(img, seeds, T, order="stack")` | R4 | nhãn int32, -1 ngoài vùng |
| 13 | `srg(img, seeds, connectivity=4, stale="lazy", tie="insertion")` | R4 (lõi, lazy) + R5 (frozen, tie) | `(labels, boundary_mask)` |
| 14 | `srg_step_frames(img, seeds, n_frames=8, **kwargs)` | R5 | list `n_frames` mảng nhãn |
| 15 | `seed_sensitivity(img, seeds, segment_fn, n_trials=20, jitter=3)` | R5 | bản đồ tần suất đổi nhãn |

Bản R1 (1–5) nằm ở `r1/r1_harris.py`, dùng: `from r1_harris import harris_classic, harris_response, gaussian_blur`.
R1 hiện thực:
- `gaussian_blur` gọi `scipy.ndimage.gaussian_filter(..., mode="reflect")`.
- Đạo hàm: `np.gradient` (sai phân trung tâm) trên ảnh đã làm mờ ở `sigma_d`.
- `R = det(M) - k * trace(M)**2` (Harris & Stephens chuẩn — công thức (1),(2) bị mất trong bản .md, xem `R1_BLOCKERS.md`).
- `nms_2d`: pixel phải `>=` mọi láng giềng và `>` các láng giềng đứng trước theo thứ tự raster → mỗi đỉnh phẳng chỉ giữ 1 pixel (trước đây góc bàn cờ nằm giữa 4 pixel bị đếm 4 lần); ngoài biên coi là `-inf`.
- `harris_classic`: ngưỡng `R > thresh_rel * max(R)`; nếu `max(R) <= 0` trả `(0,3)`.

## Điểm còn mở — nhóm cần chốt (hạn 11/11)

1. **Thang ảnh [0,1]** (R1 đề xuất). Ảnh hưởng trực tiếp ngưỡng `T` của `region_growing_classic` (R4) và giá trị tuyệt đối của R / LoG / `log_thresh` (R2). Ai nạp ảnh bằng `cv2.imread` phải chia 255.
2. **`thresh_rel` của `harris_laplace`** (R2, đã chốt 11/11): `max(R)` lấy **theo từng tầng**; dùng `R > thresh_rel * max(R)`, NMS không gian và cực đại LoG theo tỉ lệ. Đã ghi trong notebook.
3. **Mode biên** (R1/R2 thống nhất): dùng `reflect` cho mọi Gaussian. R2 tính LoG bằng làm mờ rồi `np.gradient` hai lần trên từng trục, `edge_order=1`. Kiểm chứng loại điểm sát biên/viền đen khi cần. R2 dùng ảnh `float64` `[0,1]`, chuẩn hóa ảnh số nguyên `[0,255]` bằng chia 255; các role khác xác nhận riêng.
4. **`seeds`** (R4/R5): dạng `[(row, col), ...]` hay cho phép seed là vùng (đề: "mỗi tập là một pixel hoặc một vùng liên thông")? Nhãn của vùng i có bằng i không?
5. **`grid_occupancy`** (A5, R3): đề nói "hàm cho sẵn" nhưng không kèm mã → chờ giảng viên.
