# Train xong mà độ chính xác chưa cao: Nên xem gì, sửa gì?

> Chương này trình bày một quy trình có hệ thống để chẩn đoán và cải thiện một mô hình phát hiện vật thể (object detection) sau khi train. Ví dụ minh họa xuyên suốt là dự án **đếm xe qua vạch** dùng **YOLO26s** fine-tune trên bộ dữ liệu **UA-DETRAC**, kết hợp tracker **ByteTrack**. Mọi tham số trong ví dụ code đều là tham số của thư viện **Ultralytics**.

---

## 0. Nguyên tắc nền tảng: Chẩn đoán trước, sửa sau

Sai lầm phổ biến nhất của người mới là thấy kết quả thấp liền đổi nhiều thứ cùng lúc: tăng epoch, đổi learning rate, đổi sang model to hơn... Khi kết quả thay đổi (tốt lên hay xấu đi), ta không biết thay đổi nào gây ra.

Hãy làm theo vòng lặp:

```
Đo → Xác định lỗi nằm ở đâu → Đặt 1 giả thuyết → Sửa đúng 1 thứ → Đo lại trên CÙNG tập val
```

Ba điều kiện bắt buộc để vòng lặp này có ý nghĩa:

1. **Chia train/val đúng cách.** Với dữ liệu video, phải chia **theo video (hoặc theo camera)**, không chia theo từng khung hình. Nếu khung 100 nằm trong train và khung 105 của cùng video nằm trong val, model chỉ cần "nhớ" là đạt điểm cao — điểm val khi đó là ảo.
   *Ví dụ:* Trong dự án đếm xe, script `prepare.py` chọn video val bằng `i % 6 == 0`, nghĩa là cả video được đưa vào val chứ không trộn khung hình.
2. **Tách tập để chỉnh và tập để báo cáo.** Dùng một tập `dev` để thử các thiết lập, và giữ riêng một tập `final` chỉ chạy **một lần** ở cuối. Nếu chỉnh tham số trên chính tập dùng để báo cáo, con số báo cáo sẽ lạc quan hơn thực tế.
3. **Đặt luật thắng trước khi chạy.** Ví dụ: "Model mới chỉ được chọn nếu ít hơn cũ ít nhất 5 lỗi trên tập dev". Có luật trước thì không tự lừa mình bằng những chênh lệch nhỏ do nhiễu.

---

## 1. Lỗi nằm ở tầng nào?

Trong một hệ thống thực tế, mô hình detector hiếm khi đứng một mình. Với bài toán đếm xe, kết quả cuối cùng đi qua 3 tầng:

```
Detector (YOLO) → Tracker (ByteTrack) → Logic nghiệp vụ (vạch đếm)
```

Mỗi tầng có cách đo riêng:

| Câu hỏi | Cách kiểm tra |
|---|---|
| Detector có nhìn thấy vật thể không? | `mAP`, `Recall` từ `model.val()`; hoặc chỉ số `DetA` của TrackEval |
| Tracker có giữ đúng ID không? | `IDSW`, `AssA`, `IDF1` (TrackEval) |
| Logic nghiệp vụ có đúng không? | Xem lại video tại các ca sai (đếm sót, đếm thừa) |

**Tại sao bước này quan trọng?** Giả sử hệ thống đếm sót 26 xe và đếm thừa 22 xe. Nếu đo ra `DetA` cao nhưng `AssA` thấp, nghĩa là detector vẫn thấy xe nhưng tracker làm gãy ID — khi đó **train lại model không giúp được gì**; việc cần làm là chỉnh tracker (thời gian giữ track, ngưỡng ghép, điểm neo của khung...).

> **Bài học:** Đừng train lại khi lỗi không nằm ở detector.

---

## 2. Đọc đường cong huấn luyện (`results.csv` / `results.png`)

Ultralytics lưu các file này trong `runs/detect/trainX/`. Đây là thứ cần xem đầu tiên sau mỗi lần train.

| Bạn thấy gì | Chẩn đoán | Hướng xử lý |
|---|---|---|
| Train loss giảm, **val loss tăng lại**, mAP val đạt đỉnh sớm | **Overfit** (học thuộc) | Thêm dữ liệu đa dạng, tăng augmentation, giảm LR, freeze nhiều hơn, dừng sớm |
| Cả train loss lẫn val loss **đều cao**, giảm chậm | **Underfit** (học chưa đủ) | Train lâu hơn, freeze ít hơn, dùng model lớn hơn, kiểm tra lại nhãn |
| Val mAP **dao động mạnh** giữa các epoch | LR quá lớn hoặc tập val quá nhỏ | Giảm `lr0`, tăng `warmup_epochs`, mở rộng tập val |
| Loss giảm rồi **đi ngang ngay** | LR quá nhỏ, hoặc model đã chạm trần của dữ liệu | Thử tăng LR một nấc; nếu không đổi thì vấn đề nằm ở dữ liệu |
| mAP **tụt mạnh ngay epoch đầu** so với model pretrained | LR quá lớn phá trọng số đã học sẵn | Giảm LR, bật warmup, freeze backbone |
| Có **cú nhảy** ở vài epoch cuối | `close_mosaic` vừa tắt mosaic augmentation | Bình thường, thường là cải thiện |

### Ví dụ minh họa: Model đạt tốt nhất ngay ở epoch 1

Trong dự án đếm xe, YOLO26s đạt kết quả val tốt nhất ngay epoch đầu tiên — dấu hiệu overfit rất sớm. Nguyên nhân khả dĩ nhất nằm ở **dữ liệu**, không phải ở model:

- Dữ liệu được trích cứ 5 khung hình lấy 1 (`STEP = 5`). Ở 25 fps, hai ảnh liên tiếp chỉ cách nhau 0,2 giây — gần như giống hệt nhau.
- Tập train chỉ có khoảng 50 video, tức khoảng 50 góc camera. Số **ảnh** nhiều, nhưng số **tình huống khác nhau** thì ít.

Kết quả: chỉ sau một epoch, model đã "thấy hết" mọi góc camera; từ epoch thứ hai trở đi nó chỉ học thuộc thêm chi tiết của tập train.

> **Bài học:** Số lượng ảnh không đồng nghĩa với độ đa dạng của dữ liệu.

---

## 3. Đọc các chỉ số đánh giá (`model.val()`)

```python
from huggingface_hub import hf_hub_download
from ultralytics import YOLO

m = YOLO(hf_hub_download("quoocnhaan/VeCount", "best.pt"))
r = m.val(data="data.yaml", imgsz=960, split="val", plots=True)

print("mAP50:", r.box.map50, "mAP50-95:", r.box.map)
for i, name in r.names.items():
    print(name, "AP50:", r.box.ap50[i], "AP50-95:", r.box.ap[i])
```

### Bảng tra triệu chứng

| Triệu chứng | Ý nghĩa | Hướng sửa |
|---|---|---|
| **Precision thấp, Recall cao** | Báo nhiều vật thể giả (bóng cây, biển quảng cáo...) | Tăng ngưỡng `conf`; thêm **ảnh nền không có vật thể** (khoảng 5–10% tập train, file nhãn rỗng) |
| **Precision cao, Recall thấp** | Bỏ sót vật thể, thường là vật nhỏ, ở xa, hoặc bị che | Hạ `conf`, tăng `imgsz`, thêm dữ liệu vật nhỏ, kiểm tra nhãn bị thiếu |
| **mAP50 cao nhưng mAP50-95 thấp** | Tìm thấy vật nhưng khung ôm chưa sát | Tăng trọng số `box`; kiểm tra nhãn có được vẽ cẩu thả không |
| **Một lớp có AP rất thấp** | Lớp đó ít dữ liệu hoặc dễ nhầm với lớp khác | Xem confusion matrix; bổ sung dữ liệu; cân nhắc gộp lớp |
| **Confusion matrix: hai lớp nhầm nhau nhiều** (ví dụ bus ↔ car) | Hai lớp trông giống nhau ở góc nhìn đó | Thêm dữ liệu đa dạng cho lớp hiếm; hoặc xử lý ở bước hậu xử lý |
| **Cột/hàng "background" lớn** | Nhiều FP (báo ở chỗ không có vật) hoặc FN (bỏ sót) | Phân tích lỗi bằng mắt (mục 4) |

### Các file biểu đồ nên mở

- **`confusion_matrix_normalized.png`** — lớp nào bị nhầm với lớp nào.
- **`F1_curve.png`** — đỉnh của đường cong cho biết **ngưỡng `conf` tối ưu cho detection**. Lưu ý: ngưỡng tối ưu cho bài toán nghiệp vụ (ví dụ đếm xe) có thể khác. Trong dự án đếm xe, ngưỡng tốt nhất cho việc đếm là `0.45`, chỉ tìm ra được bằng cách chạy thử trên mục tiêu cuối cùng.
- **`PR_curve.png`** — lớp nào có đường cong "lõm" xuống là lớp yếu.
- **`val_batch*_pred.jpg` đối chiếu với `val_batch*_labels.jpg`** — **xem bằng mắt**. Đây là bước quan trọng nhất và hay bị bỏ qua nhất.

### Cẩn thận với lớp có quá ít mẫu

Trong dự án đếm xe, lớp `others` chỉ có 13 xe ở tập kiểm tra cuối, và độ chính xác của lớp này là 53,8%. Với 13 mẫu, chỉ cần sai thêm 1–2 xe là con số thay đổi rất mạnh — nó **không đủ tin cậy để kết luận**. Lựa chọn hợp lý: bổ sung dữ liệu nếu lớp đó quan trọng, hoặc gộp nó vào lớp khác.

---

## 4. Phân tích lỗi bằng mắt (Error Analysis)

Con số cho biết model sai **bao nhiêu**. Muốn biết sai **vì sao**, phải nhìn từng ca. Lấy khoảng 50 ca lỗi rồi phân loại:

| Loại lỗi | Ví dụ | Cách sửa |
|---|---|---|
| Vật nhỏ / ở xa | Ô tô cuối đường chỉ rộng ~15 px | `imgsz` lớn hơn; cắt ảnh thành nhiều phần (kỹ thuật SAHI) |
| Bị che khuất | Xe sau che xe trước | Thêm dữ liệu cảnh đông; cho tracker giữ ID lâu hơn |
| Ban đêm, mưa, chói đèn | Nhầm đèn pha thành xe | Thêm ảnh đêm; augmentation độ sáng `hsv_v` |
| **Nhãn sai hoặc thiếu** | Model đúng nhưng nhãn bỏ sót xe | **Sửa nhãn, đừng sửa model** |
| Một vật ra 2 khung | Xe buýt vừa bị nhận là `bus` vừa là `car` | NMS không phân biệt lớp (class-agnostic NMS); thêm dữ liệu cho lớp đó |
| Vùng bị loại trừ | Vật nằm trong vùng bị che (ignored region) | Kiểm tra mặt nạ có nhất quán giữa lúc train và lúc chạy thật không |

**Mẹo:** Hãy chia lỗi theo **kích thước khung**, theo **từng video/camera**, theo **ngày/đêm**. Lỗi thường không rải đều mà dồn vào vài trường hợp cụ thể.
*Ví dụ:* Trong dự án đếm xe, video `MVI_40903` sót 9 xe và `MVI_40902` sót 5 xe — chiếm gần một nửa tổng số xe sót. Đó là nơi đầu tiên cần xem.

---

## 5. Cải thiện dữ liệu — thường mang lại nhiều nhất

Thứ tự ưu tiên khi cải thiện một mô hình detection thường là:

```
Dữ liệu  >  Augmentation  >  Hyperparameter  >  Kiến trúc model
```

1. **Chất lượng nhãn.** Chỉ vài phần trăm nhãn sai cũng có thể kéo mAP xuống rõ rệt. Hãy xem ngẫu nhiên khoảng 100 ảnh trước khi train.
2. **Độ đa dạng quan trọng hơn số lượng.** 20 camera khác nhau có giá trị hơn 2 giờ quay từ 1 camera. Với dữ liệu video, có thể **tăng khoảng cách trích khung** (ví dụ từ 5 lên 10–25 khung) mà gần như không mất thông tin, đồng thời train nhanh hơn.
3. **Cân bằng lớp.** Lớp hiếm cần thêm ảnh: nhân bản ảnh chứa lớp hiếm, hoặc dùng augmentation `copy_paste`.
4. **Ảnh nền (negative samples).** Ảnh không có vật thể (đường vắng) kèm file nhãn rỗng giúp model bớt báo giả.
5. **Khoảng cách miền dữ liệu (domain gap).** Model train trên UA-DETRAC (đường phố Trung Quốc, chủ yếu ô tô, camera đặt cao) sẽ **kém hẳn** khi đưa sang giao thông Việt Nam (xe máy dày đặc, góc quay khác). Không có hyperparameter nào bù được khoảng cách này — bắt buộc phải có dữ liệu từ môi trường đích.

---

## 6. Tinh chỉnh hyperparameter

### Cấu hình fine-tune tham khảo (Ultralytics)

```python
from ultralytics import YOLO

model = YOLO("yolo26s.pt")
model.train(
    data="data.yaml", imgsz=960, epochs=30, batch=16,
    optimizer="AdamW", lr0=2e-4, lrf=0.1, cos_lr=True,  # LR nhỏ khi fine-tune
    warmup_epochs=3,
    freeze=10,                    # đóng băng backbone (tầng 0–9)
    patience=8,                   # dừng sớm nếu 8 epoch không cải thiện
    mosaic=1.0, close_mosaic=5,   # tắt mosaic ở 5 epoch cuối
    hsv_v=0.5, scale=0.5, fliplr=0.5,
    seed=0,                       # cố định seed để so sánh công bằng
)
```

### Bảng tham số

| Tham số | Khi nào chỉnh | Gợi ý |
|---|---|---|
| `lr0` | Overfit sớm, hoặc mAP tụt ở epoch đầu | Fine-tune với AdamW: `1e-4` đến `5e-4`. Tham khảo: RT-DETR dùng `1e-5` cho backbone và `1e-4` cho phần head |
| `freeze` | Ít dữ liệu → freeze nhiều; nhiều dữ liệu và miền khác xa → freeze ít | Thử `0`, `10`, `22` rồi so sánh |
| `epochs` + `patience` | Luôn đặt | Nếu đỉnh đến sớm: ít epoch, `patience` nhỏ |
| `imgsz` | Vật nhỏ bị sót | 640 → 960 → 1280 (chi phí tính toán tăng xấp xỉ theo bình phương) |
| `mosaic`, `mixup`, `copy_paste` | Overfit | Tăng augmentation; dùng `close_mosaic` để model được thấy ảnh thật ở cuối |
| `hsv_v`, `hsv_s` | Kém khi ánh sáng thay đổi, ban đêm | Tăng lên |
| `fliplr` | Hầu như luôn bật | **Tắt** nếu hướng trái/phải mang ý nghĩa (ví dụ: biển báo chỉ hướng, xe đi ngược chiều) |
| `cls`, `box` | Nhầm lớp nhiều → tăng `cls`; khung lệch → tăng `box` | Chỉ chỉnh sau khi đã thử các cách ở trên |
| Model lớn hơn (s → m → l) | **Underfit thật sự** (train loss vẫn cao) | Không giúp gì nếu đang overfit |

> **Quy tắc vàng:** Mỗi lần chỉ đổi **một** tham số và ghi lại kết quả.

---

## 7. Tối ưu sau khi train — không cần train lại

Những bước sau rất rẻ, nên làm **trước** khi nghĩ đến việc train lại:

- **Ngưỡng `conf`:** Chọn theo **mục tiêu nghiệp vụ cuối cùng** (ví dụ số lỗi đếm), không chọn theo mAP. Hãy quét một lưới giá trị (ví dụ `0.10, 0.15, 0.25, 0.35, 0.45, 0.55`) và chọn giá trị tốt nhất trên tập dev.
- **`imgsz` lúc chạy thật:** Có thể khác lúc train — ví dụ train ở 960 nhưng suy luận ở 1280. Đáng để thử.
- **Tham số tracker:** Thời gian giữ track khi mất dấu (`buffer`), ngưỡng ghép (`match`), ngưỡng tin cậy cao/thấp...
- **Logic nghiệp vụ:** Ví dụ với vạch đếm, dùng **điểm giữa cạnh đáy khung** (nơi bánh xe chạm đất) thay vì **tâm khung**. Với xe cao như xe buýt, tâm khung "lơ lửng" trên không và có thể cắt vạch sớm hoặc muộn hơn thực tế.
- **TTA (Test-Time Augmentation, `augment=True`):** Thường tăng nhẹ độ chính xác nhưng chậm gấp 2–3 lần.

---

## 8. Ghi chép thí nghiệm

Tạo một bảng đơn giản (ví dụ file `experiments.md`) và ghi lại **mọi** lần chạy:

| # | Thay đổi | Best epoch | mAP50-95 (val) | Lỗi nghiệp vụ (dev) | Kết luận |
|---|---|---|---|---|---|
| 1 | Baseline (`optimizer=auto`) | 1 | … | 58 | Overfit sớm |
| 2 | `freeze=10` | … | … | 50 | Tốt hơn, giữ lại |
| 3 | AdamW, `lr0=2e-4` | ? | ? | ? | ? |

Sau 5–10 dòng, bạn sẽ thấy rõ thay đổi nào thực sự có tác dụng và thay đổi nào chỉ là nhiễu. Bảng này cũng là tài liệu quý khi viết báo cáo hoặc trình bày dự án.

---

## 9. Checklist nhanh khi kết quả thấp

1. ☐ Lỗi nằm ở detector, tracker hay logic nghiệp vụ?
2. ☐ Đường cong huấn luyện cho thấy overfit hay underfit?
3. ☐ Precision thấp hay Recall thấp? Lớp nào yếu nhất?
4. ☐ Đã xem tận mắt ít nhất 50 ca lỗi chưa? Nhãn có sai không?
5. ☐ Dữ liệu train có đa dạng và giống môi trường chạy thật không?
6. ☐ Đã tinh chỉnh `conf` / `imgsz` / tracker lúc chạy thật chưa (không cần train lại)?
7. ☐ Mỗi thí nghiệm chỉ đổi một thứ, so sánh trên cùng tập val, và có ghi chép?

---

## Tóm tắt chương

- **Chẩn đoán trước khi sửa:** xác định đúng tầng gây lỗi (detector, tracker hay logic).
- **Đọc đường cong và chỉ số** để phân biệt overfit/underfit, precision/recall, lỗi phân loại/lỗi định vị.
- **Nhìn tận mắt các ca lỗi** — đây là bước mang lại nhiều hiểu biết nhất.
- **Dữ liệu là đòn bẩy lớn nhất**; hyperparameter và kiến trúc model đứng sau.
- **Tận dụng các tối ưu không cần train lại** như ngưỡng `conf`, `imgsz`, tham số tracker.
- **Thay đổi từng thứ một và ghi chép đầy đủ.**
