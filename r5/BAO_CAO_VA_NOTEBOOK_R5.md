# TỔNG HỢP KẾT QUẢ & MÃ NGUỒN BÀN GIAO - VAI TRÒ R5 (HUY)
**Bài tập lớn Thị giác máy tính - Phần B: Seeded Region Growing (SRG)**

---

## 1. Danh sách các hàm tự cài đặt (R5.1 – R5.4)

### 1.1. Hàm `srg_step_frames` (R5.3)
Trích xuất danh sách $N$ snapshot của ma trận nhãn `labels` tại các mốc tiến trình phát triển vùng (từ lúc chỉ có hạt giống $0\%$ đến khi phân đoạn toàn bộ ảnh $100\%$).

```python
def srg_step_frames(
    img: np.ndarray,
    seeds: Iterable[Coordinate],
    n_frames: int = 5,
    connectivity: int = 4,
    stale: str = "lazy",
    tie: str = "insertion",
) -> list[np.ndarray]:
    """Phân đoạn ảnh bằng SRG và trích xuất các mốc tiến trình lan vùng."""
    ...
```

### 1.2. Hàm `seed_sensitivity` (R5.4)
Đo lường độ nhạy cảm của thuật toán phân đoạn khi rung lắc nhẹ vị trí hạt giống trong bán kính `jitter` qua `n_trials` lần chạy; trả về bản đồ nhiệt tần suất pixel bị đổi nhãn (giá trị thuộc $[0.0, 1.0]$).

```python
def seed_sensitivity(
    img: np.ndarray,
    seeds: Iterable[Coordinate],
    segment_fn: Callable[[np.ndarray, list[Coordinate]], np.ndarray] | None = None,
    n_trials: int = 20,
    jitter: int = 2,
    random_state: int = 42,
) -> np.ndarray:
    """Đo lường độ nhạy cảm của thuật toán phân đoạn ảnh khi dịch chuyển nhẹ hạt giống."""
    ...
```

### 1.3. Hàm `align_labels_by_seeds` (Hỗ trợ Kiểm chứng B3)
Chuẩn hóa và ánh xạ lại ID nhãn dựa trên tọa độ hạt giống tương ứng để so sánh hình thái phân vùng thực chất khi đảo thứ tự danh sách hạt giống đầu vào.

---

## 2. Kết quả các bài Kiểm chứng (B3, B4, B5)

### Kiểm chứng B3: Đảo thứ tự danh sách hạt giống
* **Thực nghiệm:** Chạy SRG với hạt giống gốc `[S0, S1]` và danh sách đảo ngược `[S1, S0]`.
* **Kết quả đo lường:**
  * So sánh thô (chưa ánh xạ ID): Lệch $21600 / 21600$ pixel ($100\%$) do nhãn 0 và 1 bị hoán đổi ID.
  * Sau khi dùng `align_labels_by_seeds`: **Lệch đúng 0 pixel ($0.00\%$)**.
* **Nhận xét:** Thứ tự khai báo trong danh sách hạt giống không làm thay đổi ranh giới hình thái của các vùng phân đoạn khi được chuẩn hóa nhãn theo hạt giống tương ứng.

### Kiểm chứng B4: Đối chiếu Region Growing (Stack vs Queue) và SRG
* **Thực nghiệm:** Đo lường trên cùng ảnh gradient với ngưỡng $T = 20.0$:
  * `Stack vs Queue`: Lệch **51 pixel** ($0.24\%$). Nguyên nhân do thứ tự duyệt DFS (ngăn xếp LIFO) và BFS (hàng đợi FIFO) làm thay đổi thứ tự chạm tới và cập nhật trung bình vùng ở dải biên ngoài.
  * `Stack vs SRG`: Lệch **2561 pixel** ($11.86\%$). Do Region Growing dừng khi độ chênh lệch vượt ngưỡng $T$, để lại các pixel chưa phân vùng (nhãn `-1`), trong khi SRG sử dụng hàng đợi ưu tiên toàn cục để phân hoạch toàn bộ ảnh.
  * `Queue vs SRG`: Lệch **2612 pixel** ($12.09\%$).

### Kiểm chứng B5: Ảnh phẳng và các Quy tắc Phá hòa (Tie-breaking)
* **Thực nghiệm:** Chạy trên ảnh phẳng đồng màu kích thước $40 \times 60$ với 2 hạt giống.
* **Kết quả đo lường:**
  * Lệch giữa `insertion` (FIFO) và `raster`: **1159 pixel** ($48.29\%$).
  * Lệch giữa `insertion` và `random`: **1155 pixel** ($48.12\%$).
* **Nhận xét & Cơ chế:** Trên ảnh phẳng, mọi pixel đều có khoảng cách $\Delta = 0$. Thuật toán hoàn toàn phụ thuộc vào quy tắc phá hòa:
  * `insertion`: Phát triển lan tỏa đều theo dạng hình thoi cân xứng (tương đương khoảng cách Manhattan).
  * `raster`: Ưu tiên các pixel ở hàng trên và cột bên trái, khiến ranh giới bị kéo xiên lệch hẳn về góc phần tư.
  * `random`: Tạo đường biên lởm chởm, gồ ghề ngẫu nhiên.
  $\rightarrow$ **Minh chứng rõ ràng việc thay đổi quy tắc phá hòa làm biến đổi trực tiếp hình dạng ranh giới phân vùng.**

---

## 3. Thí nghiệm Phần B (R5.7)

### Thí nghiệm B.1: So sánh cơ chế thích nghi Lazy vs Frozen
* **Định lượng:** Trên ảnh gradient mượt, Lazy và Frozen lệch nhau **78 pixel** ($0.36\%$).
* **Giải thích cơ chế:**
  * **Lazy SRG (Trung bình động):** Liên tục cập nhật giá trị trung bình $\mu_k$ khi vùng mở rộng. Nhờ đó, vùng có khả năng thích nghi theo sự chuyển tiếp dần dần của cường độ sáng.
  * **Frozen SRG (Cố định theo seed):** Độ chênh lệch $\Delta$ luôn được tính theo cường độ ban đầu của hạt giống $I(seed)$. Khi dải chuyển tiếp kéo dài, đường biên dừng lại sớm hơn tại vị trí cân bằng khoảng cách với hai hạt giống.

### Thí nghiệm B.2: Trực quan hóa diễn biến lan vùng (`srg_step_frames`)
* Trích xuất thành công 6 khung hình tại các mốc tiến trình: $0\% \rightarrow 20\% \rightarrow 40\% \rightarrow 60\% \rightarrow 80\% \rightarrow 100\%$.
* Minh họa trực quan quá trình hai mặt sóng phân đoạn lan tỏa từ hạt giống, chạm nhau tại ranh giới chuyển tiếp và lấp đầy toàn bộ không gian ảnh.

### Thí nghiệm B.3: Bản đồ nhiệt độ nhạy hạt giống (`seed_sensitivity`)
* **Thực nghiệm:** Thử nghiệm với $\text{jitter} = \pm 5 \text{ pixel}$, $n\_trials = 30$:
  * **Chế độ Lazy:** $0 \text{ pixel}$ bị đổi nhãn (độ nhạy cực đại $0.00$). Lazy có độ bền vững (*robustness*) cực cao vì khi đã lan rộng qua hàng nghìn pixel, trung bình vùng $\mu$ triệt tiêu hoàn toàn sai số dịch chuyển vài pixel của hạt giống ban đầu.
  * **Chế độ Frozen:** $48 \text{ pixel}$ bị đổi nhãn tại dải biên tranh chấp (độ nhạy cực đại $0.20$). Do cường độ $I(seed)$ thay đổi trực tiếp theo vị trí gieo hạt, làm xê dịch điểm cân bằng $|I(p) - I(seed_0)| = |I(p) - I(seed_1)|$.

---

## 4. Bảng tổng hợp số liệu đo lường

| Tiêu chí / Phép đo | Giá trị | Đơn vị | Nhận xét |
| :--- | :---: | :---: | :--- |
| **Tổng số pixel ảnh thử nghiệm** | 21,600 | pixel | Kích thước $120 \times 180$ |
| **B3: Sai lệch thô khi đảo Seed** | 21,600 | pixel ($100\%$) | Do hoán đổi nhãn $0 \leftrightarrow 1$ |
| **B3: Sai lệch sau khi chuẩn hóa nhãn** | **0** | pixel (**$0.00\%$**) | Khẳng định tính bất biến hình thái |
| **B4: Sai lệch Stack vs Queue ($T=20$)** | 51 | pixel ($0.24\%$) | Lệch thứ tự DFS vs BFS |
| **B4: Sai lệch Stack vs SRG ($T=20$)** | 2,561 | pixel ($11.86\%$) | SRG phân hoạch $100\%$ ảnh |
| **B5: Sai lệch Insertion vs Raster (Ảnh phẳng)** | 1,159 | pixel ($48.29\%$) | Chứng minh vai trò của tie-breaking |
| **Thí nghiệm B1: Lệch Lazy vs Frozen** | 78 | pixel ($0.36\%$) | Khác biệt cơ chế cập nhật trung bình |
| **Thí nghiệm B3: Số pixel nhạy cảm (Lazy)** | **0** | pixel ($0.00\%$) | Rất bền vững trước nhiễu hạt giống |
| **Thí nghiệm B3: Số pixel nhạy cảm (Frozen)** | **48** | pixel ($0.22\%$) | Nhạy cảm tại dải biên tranh chấp |

---

## 5. Khai báo Prompt AI (Theo quy định bài tập)

Theo quy định đề bài: *"Cell thí nghiệm dùng AI phải có Markdown ngay phía trên ghi nguyên văn prompt"*. Dưới đây là các prompt đã sử dụng cho các cell vẽ đồ thị và trực quan hóa:

> **Cell Kiểm chứng B3, B4, B5:**
> ```text
> Viết script matplotlib trực quan hóa kiểm chứng B3 (đối chiếu đảo seed trước và sau khi align nhãn), kiểm chứng B4 (so sánh Stack vs Queue vs SRG), và kiểm chứng B5 (hiển thị 3 panel ranh giới phân vùng trên ảnh phẳng khi đổi 3 luật tie-breaking insertion, raster, random). Sử dụng colormap tương phản rõ nét và đánh dấu hạt giống.
> ```

> **Cell Thí nghiệm B1, B2, B3:**
> ```text
> Viết mã trực quan hóa thí nghiệm phân đoạn SRG:
> 1. Vẽ 4 panel so sánh Lazy vs Frozen và làm nổi bật các pixel sai khác bằng màu đỏ.
> 2. Vẽ dãy 6 frames tiến trình lan vùng từ srg_step_frames.
> 3. Vẽ heatmap từ ma trận seed_sensitivity với colormap inferno, hiển thị vòng tròn bán kính jitter quanh vị trí seed và colorbar chú thích tần suất đổi nhãn.
> ```
