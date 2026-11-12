# Giao diện chung — 15 hàm Bài tập 2 (R1.1)

Nguồn: đề mục 3.6 (Phần A) và 4.4 (Phần B). **Không đổi tên/tham số/mặc định.**
Chủ sở hữu theo tab "Chi tiết công việc" của bảng phân công.

## Quy ước dùng chung (đã đối chiếu với chữ ký trong đề — nhất quán)

| Mục | Quy ước | Căn cứ trong đề |
|---|---|---|
| Ảnh vào | Phần A: xám 2D `float64`, thang [0,1]; hàm nhận `uint8` thì chia 255 (dùng lại `_to_float` của R1). Phần B: giữ cường độ theo thang gốc (uint8 → 0–255), không chia 255 | đề không quy định thang → **đã chốt** (phần B chốt lại 12/11, xem mục 1) |
| Tọa độ | `(row, col)`, gốc trên-trái | `harris_classic` trả `(row, col, response)` |
| Điểm Harris | `(N,3)` `(row, col, response)`, giảm dần theo response; rỗng → `(0,3)` | 3.6 `harris_classic` |
| Harris–Laplace | `(N,4)` `(row, col, sigma, response)` | 3.6 `harris_laplace` |
| ANMS/top_n | `(n_keep,3)`; anms giảm dần theo bán kính r | 3.6 |
| Nhãn vùng | `int32`, `-1` = không thuộc vùng nào; sau `srg` mọi nhãn `>= 0` | 4.4 |
| `boundary_mask` | `bool`, cùng kích thước ảnh | 4.4 `srg` → `(labels, boundary_mask)` |
| `seeds` | list các pixel `(row, col)` kiểu int; vùng i ↔ `seeds[i]` (nhãn = chỉ số seed) | đề không nói rõ → **đã chốt** |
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
- `harris_classic`: ngưỡng `R > thresh_rel * max(R)`; nếu `max(R) <= 0` (ảnh hằng, không có góc) trả `(0,3)`. Không dùng ngưỡng tuyệt đối vì R tỉ lệ với (tương phản)⁴.

## Quyết định đã chốt (R1, 10/11/2026 — căn cứ đề PDF gốc)

Các điểm trước đây để mở nay chốt như sau. Ai thấy sai so với đề thì mở issue/PR kèm trích dẫn đề, đừng tự đổi trong code.

**Chung**
1. **Thang ảnh**: mọi hàm nhận ảnh xám 2D.
   - **Phần A** (R1, R2, R3): đổi sang `float64` [0,1] bằng `_to_float` (uint8 chia 255); `log_thresh` của R2 hiểu theo thang [0,1]. Nạp ảnh: `cv2.imread(path, cv2.IMREAD_GRAYSCALE)` rồi chia 255.
   - **Phần B** (R4, R5) — *chốt lại 12/11*: giữ cường độ theo thang gốc, `uint8` → `float64` 0–255, **không** chia 255 (`_as_gray_image` của R4). Ngưỡng `T` của `region_growing_classic` và δ của `srg` tính theo mức xám 0–255 (ví dụ `T=20` = 20 mức xám). Lý do: phần B độc lập với phần A, R4 đã làm toàn bộ kiểm chứng và quét `T` theo thang này; đổi sang [0,1] (kèm chia `T` cho 255) chỉ đổi đơn vị, không đổi thứ tự kết nạp của SRG hay kết quả phân vùng.
2. **Biên**: mọi Gaussian dùng `gaussian_blur` của R1 (`mode="reflect"`). Đạo hàm dùng `np.gradient` (sai phân trung tâm) trên ảnh đã làm mờ; đạo hàm bậc hai lấy `np.gradient` hai lần. Không dùng tham số `order=` của `gaussian_filter` (đề chỉ cho phép hàm này để làm mờ).
3. **Công thức** (đã đối chiếu PDF gốc, mục 3.1): `M = σD² · G(σI) ∗ [Lx², LxLy; LxLy, Ly²]`, `Lx = ∂x[G(σD) ∗ I]`, `R = det M − k (tr M)²`. Bản R1 khớp.

**A1 — Harris–Laplace (R2)**
4. Mỗi tầng `σn`: `sigma_i = σn`, `sigma_d = 0.7 * σn` (đề mục 3.3), gọi `harris_response` của R1 rồi `nms_2d`.
5. **`thresh_rel` lấy theo max(R) trên toàn bộ các tầng** (một ngưỡng chung `thresh_rel * max_n max(R_n)`). Lý do: R đã chuẩn hóa `σD²` nên so được giữa các tầng; ngưỡng theo từng tầng sẽ cho tầng không có cấu trúc (max nhỏ) sinh điểm nhiễu.
6. Lọc tỉ lệ tại **cùng pixel (row, col)**: giữ khi `|LoG(σn)| > |LoG(σn−1)|` và `> |LoG(σn+1)|` (bất đẳng thức chặt) và `|LoG(σn)| > log_thresh`. Tầng đầu và tầng cuối thiếu một láng giềng → **bị loại**.
7. Đầu ra `(N,4)` `(row, col, sigma, response)`, `sigma = σn` (tỉ lệ tích hợp), sắp giảm dần theo response; rỗng → `(0,4)`.

**A2 — ANMS và đo lường (R3)**
8. `anms`: `r_i = min ‖x_i − x_j‖` trên các j có `f_i < c_robust · f_j`; không có j nào → `r_i = inf`. Sắp giảm dần theo r, hòa thì giữ thứ tự đầu vào (sort ổn định). `top_n`: `points[:n_keep]` sau khi sắp giảm dần theo response. `n_keep > N` → trả cả N điểm.
9. `repeatability`: với mỗi điểm A, `transform(row, col)` → `(row', col')` ở B (gọi từng điểm, số thực). Chỉ xét điểm chiếu nằm trong `0 ≤ row' ≤ H−1`, `0 ≤ col' ≤ W−1` với `(H, W) = img_shape[:2]` của **ảnh B**. Điểm "lặp lại" nếu có điểm B gần nhất cách `≤ eps` (khoảng cách Euclid, không bắt cặp một-một). Kết quả = số lặp lại / số điểm chiếu hợp lệ; không có điểm hợp lệ → `0.0`.
10. **`grid_occupancy`**: đề nói "cho sẵn" nhưng không kèm mã. Nhóm dùng định nghĩa dưới đây (đúng mô tả đề: tỉ lệ ô lưới có ít nhất một điểm), lưới mặc định 10×10. Nếu giảng viên cung cấp bản chính thức thì thay vào.

```python
def grid_occupancy(points, img_shape, n_cells=10):
    """Tỉ lệ ô (trong lưới n_cells x n_cells) có ít nhất một điểm. points: (N, >=2) (row, col, ...)."""
    H, W = img_shape[:2]
    if len(points) == 0:
        return 0.0
    r = np.minimum((points[:, 0] * n_cells / H).astype(int), n_cells - 1)
    c = np.minimum((points[:, 1] * n_cells / W).astype(int), n_cells - 1)
    return len(set(zip(r.tolist(), c.tolist()))) / n_cells ** 2
```

**Phần B — Region Growing / SRG (R4, R5)**
11. `seeds`: list pixel `(row, col)` (một pixel mỗi seed). Seed trùng nhau hoặc nằm ngoài ảnh → `ValueError`. Nhãn vùng i = i, kiểu `int32`.
12. `region_growing_classic`: lân cận 4 (theo giả mã đề 4.1); điều kiện `|I[q] − mu| <= T`, cập nhật `mu` ngay khi kết nạp. Nhiều seed chạy lần lượt theo thứ tự danh sách; pixel đã có nhãn không bị giành lại.
13. `srg`: `connectivity` ∈ {4, 8}. Heap phần tử `(delta, khóa_phá_hòa, row, col, region)`:
    - `tie="insertion"` → khóa = bộ đếm tăng dần lúc push; `"raster"` → `row * W + col`; `"random"` → `rng.random()` với `rng = np.random.default_rng(0)` cố định để tái lập.
    - `stale="lazy"`: khi pop, nếu pixel đã có nhãn thì bỏ; tính lại delta với trung bình hiện tại, nếu khác giá trị đã lưu thì push lại thay vì kết nạp. `"frozen"`: delta = `|I(x) − I(seed_i)|`, không đổi.
    - `boundary_mask[x] = True` khi lúc kết nạp, x kề **từ 2 vùng khác nhau trở lên** (đề mục 4.2).
14. So nhãn giữa hai lần chạy (B3, B4, `seed_sensitivity`): vì nhãn = chỉ số seed, ánh xạ nhãn qua seed tương ứng (ví dụ đảo danh sách seed thì nhãn i ↔ n−1−i) trước khi đếm pixel khác. `region_growing_classic` có pixel `-1`: đếm như một nhãn riêng.
15. `seed_sensitivity`: mỗi lần thử dịch từng seed `±jitter` px (số nguyên, `rng = np.random.default_rng(trial)`), cắt về trong ảnh; so với lần chạy gốc theo mục 14; trả mảng `int` đếm số lần đổi nhãn.

**Nộp bài**
16. Tên notebook tạm `bt1_TEN_NHOM.ipynb`; đổi thành `bt1_<tên nhóm>.ipynb` khi có tên nhóm chính thức.
17. Quy trình: mỗi role làm nhánh riêng, mở PR vào `main`, R1 ghép notebook. Mỗi role chỉ sửa cell "CHỜ … BÀN GIAO" của mình.
