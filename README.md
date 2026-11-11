# Bài tập 2 — Thị giác máy tính (Harris + Region Growing/SRG)

| Đường dẫn | Nội dung |
|---|---|
| `bt1_TEN_NHOM.ipynb` | Notebook nộp (tên tạm, chờ xác nhận) — R1 và R2.1–R2.4 đã tích hợp; R2.4 chờ số đo chính thức R3.1; các phần khác còn placeholder |
| `r1/r1_harris.py`, `r1/test_r1_harris.py` | 5 hàm Harris nền (R1) + 20 test |
| `r2/harris_laplace.py`, `r2/test_harris_laplace.py` | 3 hàm Harris–Laplace (R2.1–R2.3) và kiểm thử |
| `r2/scale_verification.py`, `r2/scale_results.md` | Kiểm chứng phóng 3×, ảnh, số đo độc lập và hướng dẫn nhận hàm R3 |
| `r2/implementation_review.md` | Đối chiếu yêu cầu PDF, bằng chứng kiểm tra và phần còn thiếu |
| `docs/INTERFACE.md` | Chữ ký 15 hàm, quy ước chung, điểm cần chốt — **R2–R5 đọc trước** |
| `R1_BLOCKERS.md` | Việc đang chờ role khác |
| `Computer_Vision_45.pdf` | Đề bài gốc |
| `anh/` | Ảnh dùng trong bài (đường dẫn tương đối) |

## Cài đặt và chạy

```bash
python -m venv .venv
.venv/Scripts/python -m pip install -r requirements.txt     # Linux/macOS: .venv/bin/python
```

Test R1 (Git Bash / Linux / macOS):

```bash
cd r1 && PYTHONPATH=. ../.venv/Scripts/python -m pytest -v
```

PowerShell: `cd r1; $env:PYTHONPATH='.'; ..\.venv\Scripts\python -m pytest -v`

Chạy toàn bộ notebook, lưu output:

```bash
.venv/Scripts/python -m jupyter nbconvert --to notebook --execute --inplace bt1_TEN_NHOM.ipynb
```

## Dùng hàm Harris của R1 (R2/R3)

```python
import sys; sys.path.insert(0, "r1")
from r1_harris import gaussian_blur, harris_response, nms_2d, harris_classic
pts = harris_classic(img)        # (N,3): (row, col, response), giảm dần
```

## Kiểm tra R2.1–R2.4 (Linux/macOS)

Chạy từ thư mục gốc:

```bash
.venv/bin/python -m pytest -q
.venv/bin/python -m r2.scale_verification
.venv/bin/python -m jupyter nbconvert --to notebook --execute --inplace bt1_TEN_NHOM.ipynb
```

Notebook chứa trực tiếp ba hàm R2 và kiểm chứng A3, không cần import module R2 khi nộp.
Ngưỡng Harris–Laplace được lấy theo từng tầng; Gaussian dùng `reflect`, ảnh xám `[0,1]`.
Số đo độc lập A→B hiện tại: Harris `12/16 = 0.750000`, Harris–Laplace `26/33 = 0.787879`, dung sai 3 px trong B.
Chưa có hàm `repeatability` R3.1 trong repo: xem `r2/scale_results.md` để chạy lại với hàm chính thức.
R2.5–R2.6 và các phần R3–R5 chưa được hoàn thiện trong nhánh này.

## Quy trình nhóm

Mỗi role làm trên nhánh riêng (`r2-...`, `r3-...`), mở PR vào `main`. Không sửa cell/hàm của role khác; thay đúng cell "CHỜ … BÀN GIAO" của mình hoặc gửi R1 ghép. Xem `R1_BLOCKERS.md` để biết việc đang chờ.
