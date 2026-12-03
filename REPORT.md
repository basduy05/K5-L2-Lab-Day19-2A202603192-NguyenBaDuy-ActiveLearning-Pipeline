# Báo cáo Day 19 · Active learning

Giữ các đề mục và điền nội dung vào từng chỗ trống. Nếu chưa có dữ liệu, điền `N/A` và lý do. Giữ thông tin cá nhân ngoài báo cáo.

## 1. Dữ liệu

- **Weight khởi tạo:** `yolo26n.pt` (giữ cố định cho `baseline`, `round0`, `round1` và `round2`; cấu hình 50 epoch, `imgsz=640`, `freeze=23`).
- **Số ảnh test và số box theo từng lớp** (`car`, `truck`, `pedestrian`): 30 ảnh test (thuộc 3 đoạn ghi `R04`, `R05`, `R06`), tổng 91 box gồm `car`: 69, `truck`: 14, `pedestrian`: 8.
- **Cách tôi chọn 20 ảnh vòng 0 và lý do:** Chạy `py tools/al.py init --seed 42` để chọn 20 ảnh trải đều trên cả 7 đoạn ghi trong `pool` (`R01`: 3, `R02`: 3, `R03`: 3, `R07`: 3, `R08`: 3, `R09`: 3, `R10`: 2), bảo đảm hai ảnh cùng đoạn ghi cách nhau ít nhất 3 giây. Cách này giúp tập train đầu tiên bao phủ nhiều bối cảnh đường, góc nhìn và mật độ phương tiện khác nhau thay vì dồn vào một đoạn video.
- **Quy ước tôi tự thêm khi gán nhãn** (kèm ID ảnh nếu có): Tuân thủ `docs/GUIDELINE.md`, chỉ giữ các box cao >= 16 px trên ảnh gốc 480x300 và loại bỏ toàn bộ xe quá xa dưới ngưỡng (ví dụ tại `d19_024.jpg`, `d19_068.jpg`, `d19_070.jpg`, `d19_168.jpg`); các ảnh không có vật đạt tiêu chí vẫn đánh dấu Đã duyệt với 0 box (ví dụ `d19_039.jpg` ở `round0`).

## 2. Kết quả từng phase

Dán bảng từ `results/summary.md` sau khi chạy `python3 tools/al.py summary`.

**AP50** đo chất lượng phát hiện của từng lớp ở ngưỡng [IoU](docs/GUIDELINE.md#2-cách-vẽ-box) 0,50. **mAP50** là trung bình AP50 của các lớp có nhãn trong bộ test. Dấu `–` nghĩa là chỉ số chưa xác định, chẳng hạn AP50 của một lớp không có nhãn test.

| Model | Ảnh train | mAP50 | Precision | Recall | F1 | AP50 car | AP50 truck | AP50 pedestrian |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 0 | 0.656 | 0.704 | 0.758 | 0.730 | 0.790 | 0.359 | 0.819 |
| round0 | 20 | 0.655 | 0.699 | 0.714 | 0.707 | 0.828 | 0.361 | 0.776 |
| round1 | 35 | 0.614 | 0.691 | 0.736 | 0.713 | 0.814 | 0.378 | 0.650 |
| round2 | 50 | 0.638 | 0.701 | 0.747 | 0.723 | 0.809 | 0.331 | 0.773 |

## 3. Từng vòng active learning

Dùng số ảnh trong `selections/roundN.txt` làm mẫu số. Lấy số box từ `labels/roundN.edits.json`. Nếu còn ảnh chưa duyệt, ghi lý do.

| Vòng | Số ảnh đã duyệt / số ảnh được chọn | Số box giữ / chỉnh / đổi lớp / thêm / xóa | ID ảnh bất định tiêu biểu và vì sao model phân vân |
|---|---:|---|---|
| round1 | 15 / 15 | 57 / 0 / 2 / 3 / 4 | `d19_129.jpg` (uncertainty `0.9536`), `d19_219.jpg` (`0.8667`), `d19_133.jpg` (`0.7563`). Model dự đoán chồng hai box cả `car` và `truck` lên cùng một xe (phân vân giữa xe con/SUV và xe tải nhỏ), kèm một box `truck` giả ở mép trái `d19_129.jpg`, và bỏ sót `truck` ở `d19_133.jpg`, `d19_188.jpg`, `d19_191.jpg`. |
| round2 | 15 / 15 | 37 / 1 / 1 / 3 / 4 | `d19_193.jpg` (uncertainty `0.8162`), `d19_206.jpg` (`0.7441`), `d19_140.jpg` (`0.5578`). Ở `d19_193.jpg` và `d19_140.jpg`, model vẫn phân vân giữa `car` và `truck` nên gợi ý 2 box đè nhau trên cùng một xe; ở `d19_206.jpg`, model nhầm `pedestrian` gần mép phải thành `truck` (và gợi ý cả hai lớp chồng nhau), đồng thời bỏ sót `pedestrian` nhỏ ở `d19_088.jpg`. |

## 4. Phân tích

- **So sánh model sau train với baseline COCO** (dùng AP50 theo từng lớp nếu có): So với `baseline` (`mAP50 = 0.656`, `Precision = 0.704`, `Recall = 0.758`, `F1 = 0.730`), sau 50 ảnh train ở `round2`, model đạt `mAP50 = 0.638`, `Precision = 0.701`, `Recall = 0.747`, `F1 = 0.723` — hồi phục đáng kể so với đáy `0.614` ở `round1` nhưng vẫn hơi thấp hơn `baseline` COCO pre-trained trên bộ test 30 ảnh. Xét theo lớp: `AP50 car` tăng từ `0.790` (`baseline`) lên `0.809` (`round2`, cao nhất `0.828` ở `round0`); `AP50 truck` từ `0.359` tăng nhẹ lên `0.378` ở `round1` rồi giảm còn `0.331` ở `round2`; `AP50 pedestrian` giảm từ `0.819` xuống `0.650` ở `round1` nhưng phục hồi lại `0.773` ở `round2` (với `Recall` tăng từ `0.250` ở `round0` lên `0.625` ở `round2`).
- Lớp nào cải thiện nhiều nhất, lớp nào kém nhất và vì sao?: `car` là lớp ổn định và cải thiện rõ nhất so với `baseline` (`0.790` → `0.809`) vì chiếm phần lớn số nhãn train qua 3 vòng (`28 + 46 + 36 = 110` box `car`), giúp đầu phát hiện thích nghi tốt với góc nhìn camera hành trình của tập dữ liệu. Ngược lại, `truck` cải thiện kém nhất (`0.359` → `0.331`, `TP = 6/14`, `FP = 9`, `FN = 8`) do mất cân bằng dữ liệu nặng (cả 3 vòng chỉ có `7 + 14 + 1 = 22` box `truck`, đặc biệt `round2` chỉ thêm được 1 box `truck`) và hình dáng pickup/xe cỡ vừa dễ bị nhầm với `car`. Với `pedestrian`, việc thiếu mẫu ban đầu (`round0` chỉ 3 box, `round1` 2 box) làm AP50 giảm ở `round1`, và khi `round2` bổ sung thêm 5 box người đi bộ thì chỉ số tăng trở lại ngay (`0.650` → `0.773`).
- **Lỗi theo ID ảnh** (một ví dụ bỏ sót và một ví dụ nhận nhầm nếu có, kèm giả thuyết cho từng lỗi):
  - *Bỏ sót (FN, tại `round2`):* `d19_123.jpg` — model bỏ sót 1 `car` tại `(229, 154, 250, 171)`; hoặc `d19_266.jpg` — bỏ sót 2 `pedestrian` tại `(311, 140, 322, 166)` và `(278, 145, 299, 189)` cùng 2 `car` bị che một phần. Giả thuyết: các đối tượng ở xa có kích thước nhỏ (cao 17–26 px, gần ngưỡng 16 px) hoặc đứng thành nhóm sát nhau bị che khuất khiến độ tin cậy thấp và bị bỏ sót; đồng thời tổng số mẫu `pedestrian` trong tập train mới chỉ có 10 box.
  - *Nhận nhầm (FP, tại `round2`):* `d19_037.jpg` — xe tải ground truth tại `(45, 161, 103, 189)` bị model nhận nhầm thành `car` với độ tin cậy `0.89`; hoặc `d19_267.jpg` — model dự đoán nhầm 1 `truck` (`0.34`) tại `(384, 152, 453, 211)` dù ảnh chỉ có 1 `car`. Giả thuyết: dữ liệu `truck` ít và đa dạng góc nhìn (xe đầu kéo, thùng hàng, bán tải có thùng chuyên dụng) nên model dễ phân loại nhầm giữa `truck` và `car` hoặc sinh dự đoán giả ở vùng lề ảnh.
- Ảnh model chọn khác gì so với ảnh tôi tự chọn ở vòng 0?: `round0` được lấy rải đều qua 7 đoạn ghi (`R01`–`R03`, `R07`–`R10`, mỗi đoạn 2–3 ảnh), gồm cả ảnh thưa vật thể như `d19_039.jpg` (0 box). Ngược lại, các ảnh model chọn ở `round1` và `round2` theo độ bất định tập trung vào các khung hình khó: cảnh đông xe, xe cắt mép ảnh hoặc các trường hợp ranh giới nhập nhằng khiến model sinh 2 box đè nhau (`car` vs `truck` ở `d19_129.jpg`, `d19_219.jpg`, `d19_193.jpg`, `d19_140.jpg`, hoặc `pedestrian` vs `truck` ở `d19_206.jpg`).

## 5. Giới hạn

- Bộ test 30 ảnh từ ba đoạn ghi giới hạn cách tôi diễn giải kết quả như thế nào?: Quy mô bộ test nhỏ (chỉ 30 ảnh từ 3 đoạn `R04`, `R05`, `R06`), đặc biệt số lượng mẫu của `truck` (14 box) và `pedestrian` (8 box) rất ít. Chỉ cần 1–2 box đổi từ TP sang FN/FP là `AP50` của lớp đó và `mAP50` chung đã biến động mạnh, đồng thời 3 đoạn ghi chưa đại diện cho mọi điều kiện thời tiết, ánh sáng hoặc mật độ giao thông khác.
- Tôi dừng ở vòng nào, vì sao và sẽ làm gì nếu có thêm hai giờ?: Tôi dừng ở `round2` (tổng 50 ảnh train qua 3 vòng: `round0`, `round1`, `round2`) vì đã hoàn thành đủ 2 vòng active learning bắt buộc trong thời lượng lab và có đầy đủ số liệu đối chứng qua các mốc. Nếu có thêm hai giờ, tôi sẽ làm tiếp `round3` và bổ sung các ảnh chứa `truck` và `pedestrian` để khắc phục sự mất cân bằng dữ liệu (`110 car` vs `22 truck` vs `10 pedestrian`), rà lại tính nhất quán nhãn cho các ca ranh giới `car`/`truck`, và thử một nhánh thí nghiệm riêng điều chỉnh `freeze` hoặc augmentation (không dùng điểm test để chọn cấu hình).
