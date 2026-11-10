# Bài tập 2 — Thị giác máy tính (Harris + Region Growing/SRG)

| Đường dẫn | Nội dung |
|---|---|
| `bt1_TEN_NHOM.ipynb` | Notebook nộp (tên tạm, chờ xác nhận) — phần R1 đã có output, phần R2–R5 là placeholder |
| `r1/r1_harris.py`, `r1/test_r1_harris.py` | 5 hàm Harris nền (R1) + 20 test |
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

## Quy trình nhóm

Mỗi role làm trên nhánh riêng (`r2-...`, `r3-...`), mở PR vào `main`. Không sửa cell/hàm của role khác; thay đúng cell "CHỜ … BÀN GIAO" của mình hoặc gửi R1 ghép. Xem `R1_BLOCKERS.md` để biết việc đang chờ.
