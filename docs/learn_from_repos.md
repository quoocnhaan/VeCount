# Học gì từ 4 repo nổi tiếng cho dự án đếm xe & bắt lỗi giao thông

Tài liệu này rút ra những bài học thực tế từ 4 mã nguồn mở lớn về **object detection** (phát hiện vật thể) và **multi-object tracking** (theo dõi nhiều vật thể, viết tắt MOT):

1. **[lyuwenyu/RT-DETR](https://github.com/lyuwenyu/RT-DETR/tree/0e359ab8821311d31108c3956111bf261a556056)** — Detector dùng Transformer thời gian thực, bỏ hẳn bước lọc khung trùng **NMS** (*Non-Maximum Suppression* — thuật toán xóa khung trùng lặp).
2. **[THU-MIG/yolov10](https://github.com/THU-MIG/yolov10/tree/453c6e38a51e9d1d5a2aa5fb7f1014a711913397)** — Bản YOLO đầu tiên bỏ NMS bằng kỹ thuật 2 đầu dự đoán, là "tiền bối" trực tiếp của **YOLO26** bạn đang chạy.
3. **[corfyi/UCMCTrack](https://github.com/corfyi/UCMCTrack/tree/7851a49078a6666725d1bda670f0046fcc0d715f)** — Tracker thuần toán học, chiếu xe xuống mặt đường 3D (ground plane) để chống rung camera và tránh mất ID.
4. **[JonathonLuiten/TrackEval](https://github.com/JonathonLuiten/TrackEval/tree/12c8791b303e0a0b50f753af204249e622d0281a)** — Bộ thước đo chuẩn quốc tế để chấm điểm tracker (**HOTA**, **MOTA**, **IDF1**).

Mọi nhận xét đều gắn trực tiếp với dự án hiện tại của bạn:
- Model **YOLO26s** fine-tune trên UA-DETRAC (`car`/`bus`/`others`, `imgsz=960`, `freeze=10`, tốt nhất ngay ở epoch 1 nên có dấu hiệu overfit sớm).
- Pipeline **ByteTrack** + vạch đếm trong [app.py](../app.py), [track.py](../track.py) và chấm điểm trong [evaluate.py](../evaluate.py) (độ chính xác đếm cuối cùng 96.5%: 26 xe bị sót, 22 xe đếm thừa).
- Web **Gradio + Docker** chạy trên **RTX 4060 Ti 16 GB**, và mục tiêu kế tiếp là **bắt lỗi giao thông Việt Nam** (xe máy, không đội mũ bảo hiểm, đi ngược chiều).

> **Lưu ý về độ chính xác:** Mọi con số, tên hàm và dòng code dưới đây đều lấy trực tiếp từ mã nguồn đã đọc tại commit cố định của từng repo, file cục bộ trong dự án của bạn và thư viện `ultralytics==8.4.250` cài trong `.venv`. Các số tốc độ/AP từ README hoặc bài báo được ghi rõ là *"tác giả công bố"*. Riêng bài báo chỉ được đọc qua phần tóm tắt trên mạng, chưa đọc toàn văn. Những chỗ phân tích nguyên nhân hay dự đoán trên dữ liệu giao thông Việt Nam đều được đánh dấu rõ là **[Suy đoán]**.

---

## 1. RT-DETR & RT-DETRv2 (`lyuwenyu/RT-DETR`)

- **Repo:** [lyuwenyu/RT-DETR](https://github.com/lyuwenyu/RT-DETR/tree/0e359ab8821311d31108c3956111bf261a556056) (commit `0e359ab`)
- **Bài báo:** *DETRs Beat YOLOs on Real-time Object Detection* ([arXiv:2304.08069](https://arxiv.org/abs/2304.08069), CVPR 2024) và *RT-DETRv2* ([arXiv:2407.17140](https://arxiv.org/abs/2407.17140)).

### 1.1. Bài toán nó giải quyết

Các dòng YOLO cũ (v5, v8) sinh ra hàng nghìn khung ứng viên rồi phải chạy bước hậu xử lý **NMS** để lọc bớt khung trùng, khiến tốc độ phụ thuộc vào số lượng vật thể và dễ xóa nhầm vật đứng sát nhau. Các mô hình **DETR** (*DEtection TRansformer* — phát hiện vật thể kiểu Transformer, dự đoán thẳng từng vật một) không cần NMS nhưng lại quá chậm để chạy thời gian thực. **RT-DETR** là mô hình DETR đầu tiên đủ nhanh để chạy **real-time** (thời gian thực) mà vẫn giữ được lợi thế không cần NMS.

*Ví dụ đời thường:* Ở ngã tư Việt Nam giờ cao điểm, hai chiếc xe máy đi sát sườn nhau khiến hai khung dự đoán chồng lên nhau tới 70–80%. Với NMS truyền thống, bộ lọc dễ tưởng là một xe và xóa nhầm chiếc phía sau; còn RT-DETR dùng **self-attention** (cơ chế các dự đoán "nhìn thấy nhau") để tự thống nhất: "tôi nhận xe trái, anh nhận xe phải".

### 1.2. Kiến trúc & 3 ý tưởng cốt lõi

```mermaid
flowchart LR
    A["Anh dau vao (640x640)"] --> B["Backbone CNN (PResNet / HGNetv2)"]
    B -->|"S3 (/8), S4 (/16)"| D["CCFF: FPN + PAN (CSPRepLayer)"]
    B -->|"S5 (/32) nho nhat"| C["AIFI: 1 lop Transformer Self-Attention"]
    C --> D
    D --> E["IoU-aware Query Selection (chon top 300)"]
    E --> F["Transformer Decoder (3-6 lop, Deformable Attention)"]
    F --> G["Top-300 khung & nhan (Khong can NMS)"]
```

Ba ý tưởng làm nên RT-DETR (trong bản PyTorch `rtdetrv2_pytorch`):

1. **Efficient Hybrid Encoder (AIFI + CCFF)** — *Bộ mã hóa lai tách việc*:
   - Các bản DETR cũ gộp cả 3 tầng đặc trưng `S3, S4, S5` vào Transformer nên số token rất lớn và cực chậm.
   - RT-DETR chỉ chạy **self-attention** trên mỗi tầng nhỏ nhất `S5` (`use_encoder_idx: [2]`, bước nhảy `stride=32` — gọi là **AIFI**: *Attention-based Intra-scale Feature Interaction*). Ví dụ ảnh `640×640` thì `S5` chỉ có `20×20 = 400` ô, tính cực nhanh.
   - Sau đó, việc trộn 3 tầng `S3, S4, S5` giao cho mạng tích chập CNN kiểu FPN + PAN dùng khối `CSPRepLayer` (gọi là **CCFF**: *CNN-based Cross-scale Feature Fusion*). Xem [hybrid_encoder.py](https://github.com/lyuwenyu/RT-DETR/blob/0e359ab8821311d31108c3956111bf261a556056/rtdetrv2_pytorch/src/zoo/rtdetr/hybrid_encoder.py#L299-L333).

2. **IoU-aware Query Selection** — *Chọn sẵn 300 "câu hỏi" chất lượng cao*:
   - DETR dùng một tập cố định **object queries** (truy vấn vật thể, mặc định `num_queries: 300` — hiểu đơn giản là 300 "ô trống" để điền tối đa 300 vật thể).
   - Thay vì khởi tạo 300 ô trống ngẫu nhiên, RT-DETR cho đầu phụ ở encoder chấm điểm mọi vị trí rồi chọn top 300 vị trí có điểm tin cậy cao nhất đưa vào decoder ([rtdetrv2_decoder.py](https://github.com/lyuwenyu/RT-DETR/blob/0e359ab8821311d31108c3956111bf261a556056/rtdetrv2_pytorch/src/zoo/rtdetr/rtdetrv2_decoder.py#L477-L539)).
   - Trong lúc train, đầu phân loại được dạy bằng **VFL** (*Varifocal Loss* — hàm mất mát lấy chính **IoU** làm điểm mục tiêu, thay vì nhãn cứng `1.0`). Nhờ đó, khung nào khớp vị trí tốt sẽ có điểm phân loại cao hơn, giúp bước chọn top 300 chọn trúng khung đẹp ([rtdetrv2_criterion.py](https://github.com/lyuwenyu/RT-DETR/blob/0e359ab8821311d31108c3956111bf261a556056/rtdetrv2_pytorch/src/zoo/rtdetr/rtdetrv2_criterion.py#L69-L97)).

3. **Decoder linh hoạt & cải tiến ở RT-DETRv2 (Discrete Sampling + CDN)**:
   - Decoder có 6 lớp (với R50) hoặc 3 lớp (với R18). Mỗi lớp đều có đầu dự đoán riêng và đều được tính loss khi train, nên khi chạy thật bạn có thể chỉnh `eval_idx` để dừng sớm ở lớp 3, 4 hoặc 5 để tăng tốc mà **không cần train lại** ([rtdetrv2_decoder.py](https://github.com/lyuwenyu/RT-DETR/blob/0e359ab8821311d31108c3956111bf261a556056/rtdetrv2_pytorch/src/zoo/rtdetr/rtdetrv2_decoder.py#L234-L269)).
   - Khi train, RT-DETR thêm **CDN** (*Contrastive DeNoising* — tạo thêm `num_denoising: 100` khung nhiễu từ nhãn thật để bắt decoder tập sửa khung lệch thành khung đúng), giúp hội tụ nhanh hơn hẳn.
   - Bản **RT-DETRv2** thêm tùy chọn `cross_attn_method: discrete` thay phép nội suy `grid_sample` (hay bị lỗi hoặc chậm trên TensorRT cũ) bằng lấy chỉ số rời rạc `index_select` ([rtdetrv2_decoder.py](https://github.com/lyuwenyu/RT-DETR/blob/0e359ab8821311d31108c3956111bf261a556056/rtdetrv2_pytorch/src/zoo/rtdetr/rtdetrv2_decoder.py#L38-L82)).

### 1.3. Cách họ train (giá trị thực từ config & source)

Cấu hình chuẩn của **RT-DETRv2-L (ResNet-50vd)** và **RT-DETRv2-S (ResNet-18vd)**:

| Hạng mục | Giá trị thực | File & dòng tham chiếu |
|---|---|---|
| **Optimizer** | `AdamW`, `betas=[0.9, 0.999]`, `weight_decay=0.0001` (norm/BN có `weight_decay=0`) | [`optimizer.yml#L14-L26`](https://github.com/lyuwenyu/RT-DETR/blob/0e359ab8821311d31108c3956111bf261a556056/rtdetrv2_pytorch/configs/rtdetrv2/include/optimizer.yml#L14-L26) |
| **Learning rate (backbone vs head)** | **R50:** Backbone `0.00001` (`1e-5`) vs Encoder/Decoder `0.0001` (`1e-4`) — **nhỏ hơn 10 lần!** <br> **R18:** Dùng chung `0.0001` và không freeze (`freeze_at: -1, freeze_norm: False`) | [`optimizer.yml#L16-L24`](https://github.com/lyuwenyu/RT-DETR/blob/0e359ab8821311d31108c3956111bf261a556056/rtdetrv2_pytorch/configs/rtdetrv2/include/optimizer.yml#L16-L24), [`rtdetrv2_r18vd_120e_coco.yml#L14-L37`](https://github.com/lyuwenyu/RT-DETR/blob/0e359ab8821311d31108c3956111bf261a556056/rtdetrv2_pytorch/configs/rtdetrv2/rtdetrv2_r18vd_120e_coco.yml#L14-L37) |
| **Freeze backbone (R50)** | `freeze_at: 0` (đóng băng stem đầu), `freeze_norm: True` (đóng băng toàn bộ BatchNorm của backbone) | [`rtdetrv2_r50vd.yml#L18-L25`](https://github.com/lyuwenyu/RT-DETR/blob/0e359ab8821311d31108c3956111bf261a556056/rtdetrv2_pytorch/configs/rtdetrv2/include/rtdetrv2_r50vd.yml#L18-L25) |
| **LR Schedule** | `MultiStepLR` với `milestones: [1000], gamma: 0.1` — tức là **giữ LR phẳng (không giảm)** suốt 72 hay 120 epoch! | [`optimizer.yml#L29-L32`](https://github.com/lyuwenyu/RT-DETR/blob/0e359ab8821311d31108c3956111bf261a556056/rtdetrv2_pytorch/configs/rtdetrv2/include/optimizer.yml#L29-L32) |
| **Epochs** | `72` (6x cho R50/R101), `120` (cho R18/R34) | [`optimizer.yml#L10`](https://github.com/lyuwenyu/RT-DETR/blob/0e359ab8821311d31108c3956111bf261a556056/rtdetrv2_pytorch/configs/rtdetrv2/include/optimizer.yml#L10), [`rtdetrv2_r18vd_120e_coco.yml#L29`](https://github.com/lyuwenyu/RT-DETR/blob/0e359ab8821311d31108c3956111bf261a556056/rtdetrv2_pytorch/configs/rtdetrv2/rtdetrv2_r18vd_120e_coco.yml#L29) |
| **Warmup** | `LinearWarmup`, `warmup_duration: 2000` **bước (iterations)**, gọi `lr_warmup_scheduler.step()` sau mỗi batch | [`optimizer.yml#L35-L37`](https://github.com/lyuwenyu/RT-DETR/blob/0e359ab8821311d31108c3956111bf261a556056/rtdetrv2_pytorch/configs/rtdetrv2/include/optimizer.yml#L35-L37), [`warmup.py#L41-L46`](https://github.com/lyuwenyu/RT-DETR/blob/0e359ab8821311d31108c3956111bf261a556056/rtdetrv2_pytorch/src/optim/warmup.py#L41-L46), [`det_engine.py#L79-L80`](https://github.com/lyuwenyu/RT-DETR/blob/0e359ab8821311d31108c3956111bf261a556056/rtdetrv2_pytorch/src/solver/det_engine.py#L79-L80) |
| **EMA & Grad Clip** | `ModelEMA`: `decay=0.9999`, `warmups=2000`, công thức `d = decay * (1 - exp(-x/2000))`; `clip_max_norm: 0.1`; `use_amp: True` | [`optimizer.yml#L2-L11`](https://github.com/lyuwenyu/RT-DETR/blob/0e359ab8821311d31108c3956111bf261a556056/rtdetrv2_pytorch/configs/rtdetrv2/include/optimizer.yml#L2-L11), [`ema.py#L36`](https://github.com/lyuwenyu/RT-DETR/blob/0e359ab8821311d31108c3956111bf261a556056/rtdetrv2_pytorch/src/optim/ema.py#L36) |
| **Augmentation & khi nào tắt** | `RandomPhotometricDistort (p=0.5)`, `RandomZoomOut`, `RandomIoUCrop (p=0.8)`, `RandomHorizontalFlip`, `Resize 640`, đa tỷ lệ `scales=[480..800]` (R18 tắt `scales`). <br> **Tắt ở cuối (RT-DETRv2):** tắt `PhotometricDistort`, `ZoomOut`, `IoUCrop` và `multiscales` từ **epoch 71/72** (R50) hoặc **epoch 117/120** (R18). Bản RT-DETR v1 không tắt. | [`dataloader.yml#L5-L24`](https://github.com/lyuwenyu/RT-DETR/blob/0e359ab8821311d31108c3956111bf261a556056/rtdetrv2_pytorch/configs/rtdetrv2/include/dataloader.yml#L5-L24), [`rtdetrv2_r18vd_120e_coco.yml#L40-L46`](https://github.com/lyuwenyu/RT-DETR/blob/0e359ab8821311d31108c3956111bf261a556056/rtdetrv2_pytorch/configs/rtdetrv2/rtdetrv2_r18vd_120e_coco.yml#L40-L46), [`container.py#L62-L76`](https://github.com/lyuwenyu/RT-DETR/blob/0e359ab8821311d31108c3956111bf261a556056/rtdetrv2_pytorch/src/data/transforms/container.py#L62-L76) |
| **Losses** | `loss_vfl` (trọng số `1`, `alpha=0.75, gamma=2.0`), `loss_bbox` L1 (`5`), `loss_giou` GIoU (`2`) — tính ở lớp cuối + tất cả lớp decoder phụ (`aux_outputs`) + encoder (`enc_aux_outputs`) + nhánh denoising (`dn_aux_outputs`) | [`rtdetrv2_r50vd.yml#L72-L76`](https://github.com/lyuwenyu/RT-DETR/blob/0e359ab8821311d31108c3956111bf261a556056/rtdetrv2_pytorch/configs/rtdetrv2/include/rtdetrv2_r50vd.yml#L72-L76), [`rtdetrv2_criterion.py#L140-L220`](https://github.com/lyuwenyu/RT-DETR/blob/0e359ab8821311d31108c3956111bf261a556056/rtdetrv2_pytorch/src/zoo/rtdetr/rtdetrv2_criterion.py#L140-L220) |
| **Matching (gán nhãn)** | **HungarianMatcher** (ghép 1-1 bằng `scipy.optimize.linear_sum_assignment`): ma trận chi phí `2*cost_class + 5*cost_bbox(L1) + 2*cost_giou` (`alpha=0.25, gamma=2.0`) | [`rtdetrv2_r50vd.yml#L78-L82`](https://github.com/lyuwenyu/RT-DETR/blob/0e359ab8821311d31108c3956111bf261a556056/rtdetrv2_pytorch/configs/rtdetrv2/include/rtdetrv2_r50vd.yml#L78-L82), [`matcher.py#L97-L108`](https://github.com/lyuwenyu/RT-DETR/blob/0e359ab8821311d31108c3956111bf261a556056/rtdetrv2_pytorch/src/zoo/rtdetr/matcher.py#L97-L108) |

*Lưu ý hay cho người học:* Hãy nhìn cách RT-DETR dùng **differential learning rate** (tốc độ học khác nhau giữa các phần): backbone đã học sẵn trên ImageNet chỉ dùng `lr = 1e-5`, còn phần đầu mới ghép dùng `1e-4` (gấp 10 lần), đồng thời đóng băng BatchNorm (`freeze_norm: True`) để không làm hỏng phân phối đặc trưng cũ. Đây là bài học cực sát với chuyện model của bạn overfit ngay từ epoch 1!

### 1.4. Cách họ tối ưu tốc độ (theo công bố của tác giả)

1. **Bỏ hẳn NMS**: Hậu xử lý chỉ còn một lệnh `torch.topk` lấy top 300 điểm cao nhất ([rtdetr_postprocessor.py#L51-L60](https://github.com/lyuwenyu/RT-DETR/blob/0e359ab8821311d31108c3956111bf261a556056/rtdetrv2_pytorch/src/zoo/rtdetr/rtdetr_postprocessor.py#L51-L60)).
2. **Chỉ chạy Transformer trên S5 (stride 32)** thay vì cả 3 tầng đặc trưng.
3. **RepVggBlock re-parameterization** (*gộp nhánh khi triển khai*): Khi train có 2 nhánh song song (`3×3 conv + BN` và `1×1 conv + BN`), khi gọi `model.deploy()` sẽ gộp toán học thành **1 lớp `3×3 conv` duy nhất** không còn BN ([hybrid_encoder.py#L36-L84](https://github.com/lyuwenyu/RT-DETR/blob/0e359ab8821311d31108c3956111bf261a556056/rtdetrv2_pytorch/src/zoo/rtdetr/hybrid_encoder.py#L36-L84)).
4. **Cắt bớt số lớp decoder lúc chạy thật** qua `eval_idx`, và tùy chọn `discrete_sampling` (RT-DETRv2) cho thiết bị không tối ưu `grid_sample`.

**Số liệu tốc độ & AP trên COCO val2017 (tác giả công bố** trong [README.md](https://github.com/lyuwenyu/RT-DETR/blob/0e359ab8821311d31108c3956111bf261a556056/README.md#L87-L103) và [rtdetrv2_pytorch/README.md](https://github.com/lyuwenyu/RT-DETR/blob/0e359ab8821311d31108c3956111bf261a556056/rtdetrv2_pytorch/README.md#L36-L53), đo trên 1 GPU NVIDIA T4, TensorRT FP16, `batch_size=1`, `640×640`):

| Model | AP (COCO) | Params | FLOPs | FPS (T4 TRT FP16 — *tác giả công bố*) |
|---|---:|---:|---:|---:|
| RT-DETR-R18 | 46.5 | 20M | 60G | 217 FPS (~4.6 ms) |
| RT-DETRv2-S (R18) | **48.1** | 20M | 60G | 217 FPS (~4.6 ms) |
| RT-DETRv2-M (R50-m) | **51.9** | 36M | 100G | 145 FPS (~6.9 ms) |
| RT-DETRv2-L (R50) | **53.4** | 42M | 136G | 108 FPS (~9.3 ms) |

### 1.5. 5 file mã nguồn nên đọc (theo thứ tự)

1. **[rtdetr.py](https://github.com/lyuwenyu/RT-DETR/blob/0e359ab8821311d31108c3956111bf261a556056/rtdetrv2_pytorch/src/zoo/rtdetr/rtdetr.py#L19-L44)** (44 dòng): Nhìn toàn cảnh 3 dòng `backbone -> encoder -> decoder` và cách `deploy()` gọi `convert_to_deploy()`.
2. **[hybrid_encoder.py](https://github.com/lyuwenyu/RT-DETR/blob/0e359ab8821311d31108c3956111bf261a556056/rtdetrv2_pytorch/src/zoo/rtdetr/hybrid_encoder.py#L36-L84)** và [dòng 299–333](https://github.com/lyuwenyu/RT-DETR/blob/0e359ab8821311d31108c3956111bf261a556056/rtdetrv2_pytorch/src/zoo/rtdetr/hybrid_encoder.py#L299-L333): Xem phép gộp `RepVggBlock` và cách `forward` chỉ đưa `S5` qua Transformer rồi ghép FPN + PAN.
3. **[rtdetrv2_decoder.py](https://github.com/lyuwenyu/RT-DETR/blob/0e359ab8821311d31108c3956111bf261a556056/rtdetrv2_pytorch/src/zoo/rtdetr/rtdetrv2_decoder.py#L234-L269)** và [dòng 477–539](https://github.com/lyuwenyu/RT-DETR/blob/0e359ab8821311d31108c3956111bf261a556056/rtdetrv2_pytorch/src/zoo/rtdetr/rtdetrv2_decoder.py#L477-L539): Xem `eval_idx` dừng sớm và `_get_decoder_input` / `_select_topk` chọn top 300 query.
4. **[matcher.py](https://github.com/lyuwenyu/RT-DETR/blob/0e359ab8821311d31108c3956111bf261a556056/rtdetrv2_pytorch/src/zoo/rtdetr/matcher.py#L67-L110)**: Đọc trọn 40 dòng hàm ghép 1-1 bằng `linear_sum_assignment` — rất ngắn, rất dễ hiểu.
5. **[rtdetrv2_criterion.py](https://github.com/lyuwenyu/RT-DETR/blob/0e359ab8821311d31108c3956111bf261a556056/rtdetrv2_pytorch/src/zoo/rtdetr/rtdetrv2_criterion.py#L69-L116)** + **[optimizer.yml](https://github.com/lyuwenyu/RT-DETR/blob/0e359ab8821311d31108c3956111bf261a556056/rtdetrv2_pytorch/configs/rtdetrv2/include/optimizer.yml#L1-L37)**: Xem cách VFL dùng IoU làm nhãn mềm và cách tách LR giữa backbone với head.

### 1.6. Áp dụng gì cho dự án của BẠN — và không nên áp dụng gì?

- **Nên áp dụng:**
  - **Tư duy tách LR nhỏ cho backbone / giữ LR nhỏ khi fine-tune:** Khi bạn fine-tune YOLO26s trên UA-DETRAC, mô hình đạt tốt nhất ngay epoch 1. *[Suy đoán]* Một lý do rất có thể là UA-DETRAC gồm nhiều khung hình liên tiếp gần giống hệt nhau từ vài góc camera cố định, cộng với LR mặc định của Ultralytics (`optimizer=auto` tính `lr_fit = 0.002 * 5 / (4 + 3) = 0.001429` cho `AdamW` hoặc `0.01` cho `MuSGD`, xem `.venv/Lib/site-packages/ultralytics/engine/trainer.py` dòng 1230–1231) lớn hơn nhiều so với `1e-5`–`1e-4` của RT-DETR. Khi sang dự án **bắt lỗi giao thông Việt Nam**, hãy thử fine-tune với LR nhỏ hơn (`lr0=1e-4` đến `5e-4` với `AdamW`), chia tập train/val **theo video/góc camera** (giống cách bạn đã làm rất tốt trong [evaluate.py](../evaluate.py#L33-L38)) và bật augmentation mạnh hơn rồi tắt ở vài epoch cuối.
  - **Cân nhắc RT-DETRv2-S nếu làm sản phẩm thương mại:** Giấy phép Apache-2.0 cực kỳ thân thiện (xem mục 1.7), và ở cảnh xe máy đông đúc chồng lấn tại Việt Nam, cơ chế không cần NMS của DETR rất đáng thử nghiệm để so trực tiếp với YOLO26s trên RTX 4060 Ti 16 GB của bạn.
- **Không nên áp dụng ngay:**
  - **Không cần đổi từ YOLO26s sang RT-DETR cho bài toán UA-DETRAC hiện tại:** Độ chính xác đếm của bạn đã đạt 96.5% và YOLO26s đã chạy nhẹ (10.0M params, 22.8 GFLOPs so với 20M params, 60 GFLOPs của RT-DETRv2-S).
  - **Không cần dùng `discrete_sampling`:** RTX 4060 Ti chạy TensorRT mới hỗ trợ `grid_sample` rất tốt.

### 1.7. Giấy phép (Licence)

- **Apache License 2.0** ([LICENSE](https://github.com/lyuwenyu/RT-DETR/blob/0e359ab8821311d31108c3956111bf261a556056/LICENSE)).
- **Ý nghĩa với bạn:**
  - **Portfolio:** Dùng thoải mái, chỉ cần giữ thông báo bản quyền.
  - **Sản phẩm thương mại (SaaS / bán cho khách):** Rất an toàn! Bạn **không** bị bắt buộc phải mở mã nguồn sản phẩm của mình, và còn được cấp quyền bảo hộ bằng sáng chế rõ ràng. *(Chú ý: Chỉ bản gốc `lyuwenyu/RT-DETR` là Apache-2.0; nếu gọi RT-DETR qua gói `ultralytics` thì vẫn dính giấy phép AGPL-3.0 của Ultralytics!)*

---

## 2. YOLOv10 (`THU-MIG/yolov10`) — và so sánh trực tiếp với YOLO26 của bạn

- **Repo:** [THU-MIG/yolov10](https://github.com/THU-MIG/yolov10/tree/453c6e38a51e9d1d5a2aa5fb7f1014a711913397) (commit `453c6e3`)
- **Bài báo:** *YOLOv10: Real-Time End-to-End Object Detection* ([arXiv:2405.14458](https://arxiv.org/abs/2405.14458), NeurIPS 2024).

### 2.1. Bài toán nó giải quyết

Các bản YOLO trước v10 đều gán **nhiều ô lưới (one-to-many)** cho cùng 1 vật thể khi train để học nhanh hơn, nhưng cái giá phải trả là lúc chạy thật nó sinh ra nhiều khung trùng cho cùng 1 xe và buộc phải dùng **NMS**. Nếu chỉ đổi thẳng sang gán **1-1 (one-to-one)** như DETR thì mô hình CNN nhận quá ít tín hiệu học nên tụt mAP. **YOLOv10** giải bài toán này bằng cách **dùng cả hai đầu khi train, rồi vứt đầu one-to-many khi chạy thật**, vừa học tốt vừa không cần NMS.

*Ví dụ đời thường:* Bạn có thể tưởng tượng đầu **one-to-many** như "10 giáo viên cùng chấm bài" để phần thân mạng (backbone) học thật nhanh, còn đầu **one-to-one** là "1 giám khảo duy nhất" tập thói quen mỗi chiếc xe chỉ xuất đúng 1 khung. Khi đi thi thật (inference), ta chỉ mang đúng "1 giám khảo" đó đi!

### 2.2. Kiến trúc & 3 ý tưởng cốt lõi

```mermaid
flowchart LR
    A["Anh dau vao"] --> B["Backbone: Conv + C2f + SCDown + C2fCIB + SPPF + PSA"]
    B --> C["Neck: FPN + PAN (C2f, SCDown, C2fCIB)"]
    C --> D["Dau one-to-many (cv2, cv3) - Chi dung luc train"]
    C -->|"xi.detach() chan gradient"| E["Dau one-to-one (one2one_cv2, one2one_cv3)"]
    E --> F["v10postprocess: Top-k (Khong can NMS)"]
```

Ba ý tưởng cốt lõi của YOLOv10:

1. **Consistent Dual Assignments (Gán nhãn kép đồng nhất — `v10Detect` + `v10DetectLoss`)**:
   - Đầu phát hiện `v10Detect` nhân bản `cv2` (hồi quy khung) và `cv3` (phân loại) thành thêm `one2one_cv2` và `one2one_cv3` ([head.py#L506-L507](https://github.com/THU-MIG/yolov10/blob/453c6e38a51e9d1d5a2aa5fb7f1014a711913397/ultralytics/nn/modules/head.py#L506-L507)).
   - Trong lúc `forward`, đầu `one2one` nhận đầu vào đã **chặn gradient**: `[xi.detach() for xi in x]` ([head.py#L510](https://github.com/THU-MIG/yolov10/blob/453c6e38a51e9d1d5a2aa5fb7f1014a711913397/ultralytics/nn/modules/head.py#L510)). Nghĩa là chỉ đầu `one2many` (`tal_topk=10`) cập nhật backbone/neck, còn đầu `one2one` (`tal_topk=1`) học cách đọc đặc trưng đó mà không làm nhiễu backbone!
   - "Consistent" (đồng nhất) nghĩa là cả hai đầu dùng chung một công thức chấm điểm khớp **TaskAlignedAssigner** (`alpha=0.5, beta=6.0`, chỉ khác `tal_topk=10` vs `tal_topk=1`, xem [loss.py#L166](https://github.com/THU-MIG/yolov10/blob/453c6e38a51e9d1d5a2aa5fb7f1014a711913397/ultralytics/utils/loss.py#L166) và [loss.py#L717-L720](https://github.com/THU-MIG/yolov10/blob/453c6e38a51e9d1d5a2aa5fb7f1014a711913397/ultralytics/utils/loss.py#L717-L720)). Khi chạy thật (sau export), chỉ chạy đầu `one2one` rồi gọi `ops.v10postprocess` lấy top-300 khung mà không cần NMS ([ops.py#L851-L864](https://github.com/THU-MIG/yolov10/blob/453c6e38a51e9d1d5a2aa5fb7f1014a711913397/ultralytics/utils/ops.py#L851-L864)).

2. **Tối ưu hiệu suất kiến trúc (Efficiency-driven design)**:
   - **Lightweight Classification Head:** Đầu phân loại `cv3` thay 2 lớp Conv 3×3 thường bằng 2 cụm **depthwise separable conv** (tích chập tách chiều sâu `Conv(g=x)` + `Conv 1×1`, [head.py#L502-L504](https://github.com/THU-MIG/yolov10/blob/453c6e38a51e9d1d5a2aa5fb7f1014a711913397/ultralytics/nn/modules/head.py#L502-L504)), giảm mạnh FLOPs vì phân loại nhẹ hơn định vị khung.
   - **SCDown** (*Spatial-Channel Decoupled Downsampling*): Tách việc đổi số kênh (`1×1 Conv`) và giảm kích thước ảnh (`3×3 Depthwise Conv stride=2`, [block.py#L820-L827](https://github.com/THU-MIG/yolov10/blob/453c6e38a51e9d1d5a2aa5fb7f1014a711913397/ultralytics/nn/modules/block.py#L820-L827)).
   - **C2fCIB** (*Compact Inverted Block*): Ở các tầng sâu nhiều kênh (như P5), dùng nút thắt gọn với depthwise conv (và tùy chọn kernel lớn `RepVGGDW` 7×7 khi `lk=True`, [block.py#L737-L769](https://github.com/THU-MIG/yolov10/blob/453c6e38a51e9d1d5a2aa5fb7f1014a711913397/ultralytics/nn/modules/block.py#L737-L769)).

3. **PSA (Partial Self-Attention — Tự chú ý một nửa kênh)**:
   - Đặt đúng 1 khối `PSA` ở cuối backbone (sau SPPF, tầng P5 nhỏ nhất, [yolov10s.yaml#L18](https://github.com/THU-MIG/yolov10/blob/453c6e38a51e9d1d5a2aa5fb7f1014a711913397/ultralytics/cfg/models/v10/yolov10s.yaml#L18)).
   - Tách tensor thành 2 nửa kênh `(a, b)`: nửa `a` đi thẳng, chỉ nửa `b` đi qua Multi-Head Self-Attention + FFN rồi ghép lại ([block.py#L799-L818](https://github.com/THU-MIG/yolov10/blob/453c6e38a51e9d1d5a2aa5fb7f1014a711913397/ultralytics/nn/modules/block.py#L799-L818)). Ý tưởng rất giống AIFI của RT-DETR: chỉ tốn attention ở tầng nhỏ nhất và trên một nửa số kênh để giữ tốc độ cao.

#### So sánh trực tiếp: YOLOv10 vs YOLO26 đang cài trong `.venv` của bạn (`ultralytics==8.4.250`)

Kiểm tra trực tiếp mã nguồn cài sẵn trong `.venv/Lib/site-packages/ultralytics/` cho thấy **YOLO26 kế thừa trực tiếp thiết kế cốt lõi của YOLOv10**, nhưng nâng cấp ở 5 điểm rất quan trọng:

| Khía cạnh | YOLOv10 (`THU-MIG/yolov10`) | YOLO26s trong `.venv` (`ultralytics==8.4.250`) |
|---|---|---|
| **Kiến trúc NMS-free** | `v10Detect` (2 đầu `one2many` + `one2one`, chặn grad `xi.detach()`, `cv3` dùng DWConv) — `head.py:497-510` | Tích hợp thẳng vào `Detect(end2end=True)` (`yolo26.yaml:9`), vẫn có `one2one_cv2/cv3`, `xi.detach()`, `cv3` dùng DWConv — `head.py:128-143, 195-202` |
| **Chạy PyTorch chưa export** | **Bẫy:** `v10Detect.forward` vẫn chạy cả `one2many` khi `not self.export` (`head.py:511-512`)! | `Detect.fuse()` xóa nhánh `cv2/cv3` dư thừa khi `end2end=True`, chỉ chạy `one2one` — `head.py:302-307` |
| **Hồi quy khung (DFL)** | Dùng **DFL** (`reg_max=16` bins) — `loss.py:164, 78-84` | **Bỏ DFL (`reg_max: 1`)** (`yolo26.yaml:10`), dùng `nn.Identity()` (`head.py:139`) và đổi sang **L1 loss chuẩn hóa** (`loss.py:148-156`) cho gọn & dễ export! |
| **Loss & Gán nhãn 2 đầu** | `v10DetectLoss`: cộng đều `1:1` giữa `one2many (topk=10)` và `one2one (topk=1)` — `loss.py:717-727` | `E2ELoss`: trọng số **chuyển dịch dần** (`o2m` giảm từ `0.8 -> 0.1`, `o2o` tăng `0.2 -> 0.9` theo epoch), `one2one` lọc 2 bước `tal_topk=7, tal_topk2=1` — `loss.py:1270-1303`; cộng thêm **phóng to khung GT nhỏ < 16 px** trong `TaskAlignedAssigner` (`tal.py:341-345`)! |
| **Backbone & Optimizer** | `C2f`, `SCDown`, `C2fCIB`, `PSA`; `optimizer=auto` chọn `SGD` (>10k bước) hoặc `AdamW` | `C3k2`, `Conv`, `SPPF` (không kích hoạt), `C2PSA` (`yolo26.yaml:22-32`); `optimizer=auto` chọn **`MuSGD`** (>10k bước, nhân 3× LR cho đầu `cv3`/`one2one_cv3`) hoặc `AdamW` (`trainer.py:1231, 1271-1282`) |

> **Liên hệ cực thú vị với [app.py](../app.py#L49-L51) của bạn!**
> Trong [app.py](../app.py#L49-L51), bạn viết: `# YOLO26 should give one box per vehicle, but sometimes adds a weaker copy (or calls a bus a car as well).` rồi tự chạy thêm `nms(..., MAX_OVERLAP=0.7)`.
> Tại sao cả YOLOv10 lẫn YOLO26 đều có thể thỉnh thoảng ra 2 khung chồng nhau dù là NMS-free? Xem [ops.py#L859-L864](https://github.com/THU-MIG/yolov10/blob/453c6e38a51e9d1d5a2aa5fb7f1014a711913397/ultralytics/utils/ops.py#L859-L864) và `.venv/.../head.py:293-299`: bước `postprocess` gọi `topk(scores.flatten(1), max_det)` trên **toàn bộ `(anchor × class)`** nên **cùng 1 anchor** có thể trúng top-k với cả 2 lớp (`bus` 0.75 và `car` 0.35), hoặc 2 anchor cạnh nhau vẫn ra khung khi vật ở vùng mơ hồ! Việc bạn thêm class-agnostic NMS ở ngưỡng `0.7` trong [app.py](../app.py#L51) là một chốt chặn thực tế và hợp lý khi cho vào ByteTrack.

### 2.3. Cách họ train (giá trị thực từ config, code & log)

| Hạng mục | Giá trị thực | File & dòng tham chiếu |
|---|---|---|
| **Optimizer** | `optimizer=auto`: `SGD(lr=0.01, momentum=0.9, nesterov=True)` khi `iterations > 10000` (train COCO từ đầu dùng nhánh này), hoặc `AdamW(lr_fit, betas=(0.9, 0.999))` khi ít bước hơn (`lr_fit = round(0.002 * 5 / (4 + nc), 6)`). `weight_decay=0.0005` cho trọng số conv, `0.0` cho BN và bias. | [`default.yaml#L25`](https://github.com/THU-MIG/yolov10/blob/453c6e38a51e9d1d5a2aa5fb7f1014a711913397/ultralytics/cfg/default.yaml#L25), [`default.yaml#L91-L94`](https://github.com/THU-MIG/yolov10/blob/453c6e38a51e9d1d5a2aa5fb7f1014a711913397/ultralytics/cfg/default.yaml#L91-L94), [`trainer.py#L714-L750`](https://github.com/THU-MIG/yolov10/blob/453c6e38a51e9d1d5a2aa5fb7f1014a711913397/ultralytics/engine/trainer.py#L714-L750) |
| **LR (backbone vs head)** | **Giống nhau hoàn toàn** (`lr0=0.01`). Chỉ tách 3 nhóm theo `weight_decay`, không tách riêng backbone và head. | [`trainer.py#L725-L750`](https://github.com/THU-MIG/yolov10/blob/453c6e38a51e9d1d5a2aa5fb7f1014a711913397/ultralytics/engine/trainer.py#L725-L750), [`logs/yolov10s.csv#L2`](https://github.com/THU-MIG/yolov10/blob/453c6e38a51e9d1d5a2aa5fb7f1014a711913397/logs/yolov10s.csv#L2) |
| **LR Schedule** | Mặc định **giảm tuyến tính (linear)** từ `lr0` (`0.01`) xuống `lr0 * lrf` (`0.01 * 0.01 = 0.0001`); có tùy chọn `cos_lr: False` cho cosine. | [`default.yaml#L31`](https://github.com/THU-MIG/yolov10/blob/453c6e38a51e9d1d5a2aa5fb7f1014a711913397/ultralytics/cfg/default.yaml#L31), [`default.yaml#L91-L92`](https://github.com/THU-MIG/yolov10/blob/453c6e38a51e9d1d5a2aa5fb7f1014a711913397/ultralytics/cfg/default.yaml#L91-L92), [`trainer.py#L215-L221`](https://github.com/THU-MIG/yolov10/blob/453c6e38a51e9d1d5a2aa5fb7f1014a711913397/ultralytics/engine/trainer.py#L215-L221) |
| **Epochs & Batch** | Mặc định `default.yaml`: `100` epochs, `batch=16`. Train chuẩn COCO trong README & log: **`500` epochs**, `batch=256`, `imgsz=640`, `nbs=64`. | [`README.md#L120`](https://github.com/THU-MIG/yolov10/blob/453c6e38a51e9d1d5a2aa5fb7f1014a711913397/README.md#L120), [`logs/yolov10s.csv#L501`](https://github.com/THU-MIG/yolov10/blob/453c6e38a51e9d1d5a2aa5fb7f1014a711913397/logs/yolov10s.csv#L501) |
| **EMA** | `ModelEMA`: `decay=0.9999`, `tau=2000`, công thức `d = decay * (1 - exp(-updates / 2000))` | [`torch_utils.py#L439-L457`](https://github.com/THU-MIG/yolov10/blob/453c6e38a51e9d1d5a2aa5fb7f1014a711913397/ultralytics/utils/torch_utils.py#L439-L457) |
| **Warmup** | `warmup_epochs: 3.0` (tối thiểu `100` bước): LR trọng số tăng dần `0 -> lr0`, LR bias giảm dần `0.1 -> lr0` (`0.0` khi `optimizer=auto`), momentum tăng `0.8 -> momentum` | [`default.yaml#L95-L97`](https://github.com/THU-MIG/yolov10/blob/453c6e38a51e9d1d5a2aa5fb7f1014a711913397/ultralytics/cfg/default.yaml#L95-L97), [`trainer.py#L330, L367-L378`](https://github.com/THU-MIG/yolov10/blob/453c6e38a51e9d1d5a2aa5fb7f1014a711913397/ultralytics/engine/trainer.py#L367-L378) |
| **Augmentation & khi nào tắt** | `hsv_h=0.015`, `hsv_s=0.7`, `hsv_v=0.4`, `translate=0.1`, `scale=0.5`, `fliplr=0.5`, `mosaic=1.0` (`mixup=0.0`, `copy_paste=0.0`). <br> **Tắt Mosaic** ở **`close_mosaic: 10` epoch cuối** (`epoch == epochs - 10`, tức epoch 490/500 trên COCO). | [`default.yaml#L32`](https://github.com/THU-MIG/yolov10/blob/453c6e38a51e9d1d5a2aa5fb7f1014a711913397/ultralytics/cfg/default.yaml#L32), [`default.yaml#L105-L118`](https://github.com/THU-MIG/yolov10/blob/453c6e38a51e9d1d5a2aa5fb7f1014a711913397/ultralytics/cfg/default.yaml#L105-L118), [`trainer.py#L354-L356`](https://github.com/THU-MIG/yolov10/blob/453c6e38a51e9d1d5a2aa5fb7f1014a711913397/ultralytics/engine/trainer.py#L354-L356) |
| **Losses** | Tổng `loss_one2many + loss_one2one`. Mỗi nhánh gồm: **CIoU** (`box=7.5`) + **BCEWithLogits** (`cls=0.5`) + **DFL** (`dfl=1.5`, `reg_max=16`). | [`default.yaml#L98-L100`](https://github.com/THU-MIG/yolov10/blob/453c6e38a51e9d1d5a2aa5fb7f1014a711913397/ultralytics/cfg/default.yaml#L98-L100), [`loss.py#L72-L85, L233-L246, L717-L727`](https://github.com/THU-MIG/yolov10/blob/453c6e38a51e9d1d5a2aa5fb7f1014a711913397/ultralytics/utils/loss.py#L717-L727) |
| **Label assignment** | `TaskAlignedAssigner(alpha=0.5, beta=6.0)`: nhánh `one2many` dùng `tal_topk=10`, nhánh `one2one` dùng `tal_topk=1`. | [`loss.py#L166, L719-L720`](https://github.com/THU-MIG/yolov10/blob/453c6e38a51e9d1d5a2aa5fb7f1014a711913397/ultralytics/utils/loss.py#L719-L720) |

### 2.4. Cách họ tối ưu tốc độ (theo công bố của tác giả)

1. Bỏ NMS (chỉ giữ `v10postprocess` top-k).
2. Đầu phân loại nhẹ dùng depthwise separable conv (`cv3`), giảm chiều dùng `SCDown`, khối sâu dùng `C2fCIB`, và chỉ chạy `PSA` trên một nửa kênh của tầng `P5`.
3. **Export sang ONNX / TensorRT FP16** để bỏ nhánh `one2many` dư thừa trong `v10Detect` (chính README nhấn mạnh không nên đo tốc độ trên file `.pt` chưa export!).

**Số liệu COCO val (tác giả công bố** trong [README.md#L74-L83](https://github.com/THU-MIG/yolov10/blob/453c6e38a51e9d1d5a2aa5fb7f1014a711913397/README.md#L74-L83) và bài báo arXiv:2405.14458, đo trên NVIDIA T4 GPU, TensorRT FP16, `batch=1`, `640×640`):

| Model | Params | FLOPs | AP (COCO) | Độ trễ (T4 TRT FP16 — *tác giả công bố*) |
|---|---:|---:|---:|---:|
| YOLOv10-N | 2.3M | 6.7G | 38.5% | 1.84 ms (~543 FPS) |
| YOLOv10-S | 7.2M | 21.6G | 46.3% | 2.49 ms (~402 FPS) |
| YOLOv10-M | 15.4M | 59.1G | 51.1% | 4.74 ms (~211 FPS) |
| YOLOv10-B | 19.1M | 92.0G | 52.5% | 5.74 ms (~174 FPS) |

Tác giả cũng công bố YOLOv10-S nhanh hơn RT-DETR-R18 **1.8×** ở mức AP tương đương với số tham số và FLOPs nhỏ hơn **2.8×** ([README.md#L51](https://github.com/THU-MIG/yolov10/blob/453c6e38a51e9d1d5a2aa5fb7f1014a711913397/README.md#L51)).

### 2.5. 5 file mã nguồn nên đọc (theo thứ tự)

1. **[yolov10s.yaml](https://github.com/THU-MIG/yolov10/blob/453c6e38a51e9d1d5a2aa5fb7f1014a711913397/ultralytics/cfg/models/v10/yolov10s.yaml#L1-L39)**: Đối chiếu từng dòng với `.venv/Lib/site-packages/ultralytics/cfg/models/26/yolo26.yaml` để thấy ngay `freeze=10` của bạn đã đóng băng tầng 0..9 (tới `SPPF`), để mở tầng 10 (`C2PSA`) và toàn bộ phần cổ/đầu!
2. **[head.py — `v10Detect`](https://github.com/THU-MIG/yolov10/blob/453c6e38a51e9d1d5a2aa5fb7f1014a711913397/ultralytics/nn/modules/head.py#L497-L535)**: Chỉ 39 dòng! Thấy ngay `xi.detach()`, đầu `one2one`, và vì sao chưa export thì chậm.
3. **[loss.py — `v10DetectLoss`](https://github.com/THU-MIG/yolov10/blob/453c6e38a51e9d1d5a2aa5fb7f1014a711913397/ultralytics/utils/loss.py#L717-L727)**: 11 dòng thể hiện toàn bộ phép gán nhãn kép `tal_topk=10` vs `tal_topk=1`.
4. **[ops.py — `v10postprocess`](https://github.com/THU-MIG/yolov10/blob/453c6e38a51e9d1d5a2aa5fb7f1014a711913397/ultralytics/utils/ops.py#L851-L864)**: 14 dòng hậu xử lý không dùng NMS — giúp bạn hiểu vì sao một vật vẫn có thể xuất hiện ở 2 class khác nhau nếu điểm đều lọt top-k.
5. **[block.py — `CIB`, `PSA`, `SCDown`](https://github.com/THU-MIG/yolov10/blob/453c6e38a51e9d1d5a2aa5fb7f1014a711913397/ultralytics/nn/modules/block.py#L737-L827)**: Xem các khối tối ưu FLOPs trong mạng CNN + Attention hiện đại.

### 2.6. Áp dụng gì cho dự án của BẠN — và không nên áp dụng gì?

- **Nên áp dụng:**
  - **Hiểu rõ `freeze=10` và `conf` của mô hình NMS-free:** Với `yolo26.yaml`, `freeze=10` đóng băng tầng `0..9` (`Conv` đến `SPPF`, xem `.venv/.../trainer.py:392-410`), để mở `C2PSA` và toàn bộ neck/head. Ngoài ra, giống ghi chú của YOLOv10 README về vật nhỏ/xa ([README.md#L56](https://github.com/THU-MIG/yolov10/blob/453c6e38a51e9d1d5a2aa5fb7f1014a711913397/README.md#L56)), khi bạn làm bài toán **mũ bảo hiểm ở Việt Nam** (vật thể rất nhỏ trên đầu người đi xe máy), giữ `imgsz=960` (hoặc thử `1280` / cắt lát ảnh nếu cần) và hạ ngưỡng `conf` hợp lý sẽ quan trọng hơn đổi kiến trúc.
  - **Export sang TensorRT FP16 (`.engine`) trên RTX 4060 Ti:** `app.py` hiện đang chạy file PyTorch `.pt` ([track.py#L22](../track.py#L22), [app.py#L347](../app.py#L347)). YOLO26 đã bỏ DFL (`reg_max=1`) nên export ONNX/TensorRT cực gọn — *[Suy đoán]* phần chạy model có thể nhanh hơn, nhưng chưa đo trên máy bạn. Hãy đo cả tốc độ lẫn `missed + extra` trước khi đổi.
  - **Tận dụng `close_mosaic` khi fine-tune:** Nếu fine-tune ít epoch (vd 15–20 epoch) trên dữ liệu giao thông Việt Nam, nhớ để ý tỷ lệ `close_mosaic` (mặc định tắt 10 epoch cuối) để mô hình kịp nhìn ảnh thật không ghép mảnh.
- **Không nên áp dụng:**
  - **Không cần hạ cấp xuống YOLOv10:** YOLO26s trong `.venv` của bạn đã có sẵn tất cả điểm mạnh của YOLOv10 cộng thêm cải tiến (`E2ELoss` giảm dần trọng số `o2m`, bỏ DFL, phóng to GT nhỏ trong `TaskAlignedAssigner`).

### 2.7. Giấy phép (Licence)

- **GNU Affero General Public License v3.0 (AGPL-3.0)** ([LICENSE](https://github.com/THU-MIG/yolov10/blob/453c6e38a51e9d1d5a2aa5fb7f1014a711913397/LICENSE)) — giống hệt `ultralytics` bạn đang cài!
- **Ý nghĩa với bạn:**
  - **Portfolio công khai (GitHub mở):** Hoàn toàn ổn, miễn là repo của bạn cũng để AGPL-3.0 nếu đóng gói/phân phối cùng mã nguồn đó.
  - **Sản phẩm thương mại chạy web/server (như Docker + Gradio của bạn):** **Cần cực kỳ cẩn thận!** AGPL-3.0 là giấy phép *copyleft mạnh cho dịch vụ mạng*: nếu bạn đưa web Gradio lên server cho người ngoài dùng, bạn có nghĩa vụ công khai mã nguồn toàn bộ ứng dụng dưới AGPL-3.0 (trừ khi mua giấy phép thương mại từ Ultralytics — hoặc đổi sang mô hình giấy phép Apache-2.0 như RT-DETR bản gốc).

---

## 3. UCMCTrack (`corfyi/UCMCTrack`)

- **Repo:** [corfyi/UCMCTrack](https://github.com/corfyi/UCMCTrack/tree/7851a49078a6666725d1bda670f0046fcc0d715f) (commit `7851a49`)
- **Bài báo:** *UCMCTrack: Multi-Object Tracking with Uniform Camera Motion Compensation* ([arXiv:2312.08952](https://arxiv.org/abs/2312.08952), AAAI 2024).

### 3.1. Bài toán nó giải quyết

Các tracker phổ biến như **ByteTrack** (bạn đang dùng trong [app.py#L44-L55](../app.py#L44-L55)) đo độ trùng bằng **IoU trên mặt phẳng ảnh 2D**. Khi camera bị rung, xoay nhanh, hoặc xe chạy nhanh gần ống kính, khung ở khung hình `t` và `t+1` có thể **không còn chồng lên nhau chút nào (IoU = 0)** khiến tracker đổi ID hoặc mất dấu. **UCMCTrack** không dùng mạng ReID nhận diện ngoại hình mà chiếu vị trí vật thể xuống **mặt đất thật (ground plane)** và tính khoảng cách có tính đến độ bất định đo lường, nên theo dõi rất bền cả khi camera rung lắc mạnh.

*Ví dụ đời thường:* Nhìn qua camera hành trình xe ô tô đang qua gờ giảm tốc, hình chiếc xe máy phía trước nhảy lên xuống cả trăm pixel trên màn hình — IoU gần như bằng 0. Nhưng ngoài đời thật trên mặt đường, chiếc xe máy chỉ vừa tiến thêm khoảng 0.4 mét theo đúng hướng cũ.

### 3.2. Kiến trúc & 3 ý tưởng cốt lõi

```mermaid
flowchart LR
    A["Khung phat hien (x, y, w, h, conf)"] --> B["Lay diem cham dat (x+w/2, y+h)"]
    B --> C["Mapper: Chieu Homography InvA xuong mat dat (X, Y) + Ma tran sai so R (CMD)"]
    C --> D["Kalman Filter 4 trang thai [X, Vx, Y, Vy] + PNC (wx, wy)"]
    D --> E["Tinh khoang cach MMD (Mahalanobis + log det S)"]
    E --> F["Ghep 2 vong (High -> Low) bang lapjv"]
    F --> G["Cap nhat trang thai: Tentative -> Confirmed -> Coasted"]
```

### 3.3. Không có bước train model — Giải thích thuật toán cốt lõi

**Nói rõ:** UCMCTrack **không train bất kỳ mô hình học sâu nào**. Nó là một bộ lọc toán học + ghép cặp (tương tự ByteTrack) nhận khung phát hiện từ bất kỳ detector nào (YOLOX, YOLOv8, hay YOLO26s của bạn). Dưới đây là 3 mảnh ghép toán học trong mã nguồn:

1. **Chiếu xuống mặt đất & Phân phối sai số tương quan (Camera Parameters + CMD)** — [`detector/mapper.py`](https://github.com/corfyi/UCMCTrack/blob/7851a49078a6666725d1bda670f0046fcc0d715f/detector/mapper.py#L90-L137):
   - File tham số camera (`cam_para.txt`) chứa 3 ma trận: `IntrinsicMatrix` (`Ki`: tiêu cự và tâm ảnh), `RotationMatrices` (`R`: góc nghiêng camera so với mặt đường), `TranslationVectors` (`T`: vị trí camera tính bằng mm, chia `1000` ra mét ở dòng 67).
   - Từ `KiKo = Ki @ Ko`, lớp `Mapper` tạo ma trận **homography** `A` kích thước `3×3` (phép chiếu phẳng giữa mặt đất `z = z0` và mặt ảnh) và ma trận nghịch đảo `InvA` (dòng 102–104).
   - Với mỗi khung xe, nó lấy **điểm giữa cạnh đáy** `uv = [x + w/2, y + h]` (nơi bánh xe chạm mặt đường, dòng 131) để chiếu xuống tọa độ mặt đất `(X, Y)`.
   - **Điểm thông minh nhất (CMD — *Correlated Measurement Distribution*):** Sai số khung trên ảnh 2D được ước lượng theo chiều cao khung: `u_err = clip(0.05*h, 2, 13)`, `v_err = clip(0.05*h, 2, 10)` (dòng 6–17). Khi chiếu qua đạo hàm (Jacobian `C`, dòng 115), một hình tròn sai số nhỏ trên ảnh biến thành một **hình elip kéo dài và xoay theo hướng tia nhìn** trên mặt đất: `sigma_xy = C @ sigma_uv @ C.T` (dòng 117). Nghĩa là xe ở xa sẽ có sai số dọc chiều sâu rất lớn, còn sai số ngang làn đường lại nhỏ — bộ lọc biết chính xác hướng nào đáng tin!

2. **Bộ lọc Kalman 4 trạng thái + Bù nhiễu quá trình (PNC)** — [`tracker/kalman.py`](https://github.com/corfyi/UCMCTrack/blob/7851a49078a6666725d1bda670f0046fcc0d715f/tracker/kalman.py#L14-L65):
   - Chỉ theo dõi **4 biến trạng thái** `[X, Vx, Y, Vy]` (vị trí và vận tốc trên mặt đất) với mô hình vận tốc đều (`Constant Velocity`, `dt = 1/fps`, dòng 16–18), gọn hơn nhiều so với Kalman 8 biến trên ảnh 2D của ByteTrack.
   - **PNC (*Process Noise Compensation*):** Ma trận nhiễu quá trình `Q = G @ diag(wx, wy) @ G.T` (dòng 23–29) với tham số `wx, wy` điều chỉnh mức độ chấp nhận thay đổi vận tốc đột ngột (hoặc rung lắc camera mà không cần chạy CMC tốn kém trên từng khung hình).
   - **Khoảng cách MMD (*Mapped Mahalanobis Distance*, dòng 59–65):**
     ```python
     diff = y - np.dot(self.kf.H, self.kf.x)
     S = np.dot(self.kf.H, np.dot(self.kf.P, self.kf.H.T)) + R
     return np.dot(diff.T, np.dot(np.linalg.inv(S), diff))[0, 0] + np.log(np.linalg.det(S))
     ```
     Khác với IoU bị "chết cứng" về 0 khi hai khung không chạm nhau, MMD vẫn đo được độ gần hợp lý theo đơn vị độ lệch chuẩn của elip sai số `S` (cộng thêm `log(det(S))` để không ưu ái quá mức những track đã mất dấu lâu có elip quá to).

3. **Ghép cặp 2 vòng kiểu ByteTrack & vòng đời Track** — [`tracker/ucmc.py`](https://github.com/corfyi/UCMCTrack/blob/7851a49078a6666725d1bda670f0046fcc0d715f/tracker/ucmc.py#L45-L216):
   - Chia detection thành điểm cao (`conf >= high_score`) và điểm thấp.
   - Vòng 1: Ghép điểm cao với các track `Confirmed + Coasted` (track đang tạm mất dấu) bằng `lapjv` với ngưỡng chi phí `a1` (dòng 77–108).
   - Vòng 2: Ghép điểm thấp với các track còn lại bằng ngưỡng `a2` (dòng 114–140).
   - Vòng 3: Ghép điểm cao dư với track `Tentative` (mới sinh; cần khớp thêm `birth_count >= 2` lần mới lên `Confirmed`, dòng 145–170). Track `Tentative` mất 2 khung là xóa; track `Coasted` chờ tối đa `max_age` (`cdt`) khung rồi mới xóa (dòng 191–197).
   - Ngoài ra, có công cụ chỉnh tham số camera bằng tay từ 1 bức ảnh tĩnh ([`util/estimate_cam_para.py`](https://github.com/corfyi/UCMCTrack/blob/7851a49078a6666725d1bda670f0046fcc0d715f/util/estimate_cam_para.py)) và tùy chọn đọc file GMC tính sẵn ([`detector/detector.py#L97-L114`](https://github.com/corfyi/UCMCTrack/blob/7851a49078a6666725d1bda670f0046fcc0d715f/detector/detector.py#L97-L114)).

### 3.4. Cách họ tối ưu tốc độ (theo công bố của tác giả)

- **Không dùng mạng ReID** (không cắt ảnh từng xe đưa qua CNN trích xuất đặc trưng ngoại hình).
- **Không bắt buộc chạy CMC từng khung hình** (Camera Motion Compensation bằng optical flow/ORB rất tốn CPU); thay bằng tham số thống nhất `wx, wy` (PNC) trên toàn video.
- **Kalman 4 chiều** gọn nhẹ + thuật toán ghép tuyến tính C++ `lapjv` (`lap` — thư viện bạn đã cài sẵn trong [requirements.txt#L27](../requirements.txt#L27)!).

**Số liệu công bố của tác giả** ([README.md#L57-L60](https://github.com/corfyi/UCMCTrack/blob/7851a49078a6666725d1bda670f0046fcc0d715f/README.md#L57-L60) và bài báo arXiv:2312.08952):
- **Tốc độ:** Hơn **1000 FPS trên 1 CPU** (chỉ tính phần tracking với detection có sẵn — *tác giả công bố* trong bài báo).
- **MOT17 test:** HOTA `65.8`, AssA `66.4`, IDF1 `81.0`, MOTA `80.6` (không dùng ngoại hình).
- **MOT20 test:** HOTA `62.8`, AssA `63.5`, IDF1 `77.4`, MOTA `75.6`.

### 3.5. 5 file mã nguồn nên đọc (theo thứ tự)

1. **[demo.py](https://github.com/corfyi/UCMCTrack/blob/7851a49078a6666725d1bda670f0046fcc0d715f/demo.py#L40-L132)**: Xem cách nối YOLO + `Mapper` + `UCMCTrack` trong 1 file gọn nhẹ (rất giống cấu trúc [app.py](../app.py) của bạn!).
2. **[detector/mapper.py](https://github.com/corfyi/UCMCTrack/blob/7851a49078a6666725d1bda670f0046fcc0d715f/detector/mapper.py#L6-L17)** và [dòng 90–137](https://github.com/corfyi/UCMCTrack/blob/7851a49078a6666725d1bda670f0046fcc0d715f/detector/mapper.py#L90-L137): Xem cách lấy điểm đáy khung, chiếu homography và tính ma trận hiệp phương sai `sigma_xy`.
3. **[tracker/kalman.py](https://github.com/corfyi/UCMCTrack/blob/7851a49078a6666725d1bda670f0046fcc0d715f/tracker/kalman.py#L14-L65)**: Toàn bộ bộ lọc Kalman 4 trạng thái và hàm `distance()` (MMD) chỉ gói gọn trong 65 dòng!
4. **[tracker/ucmc.py](https://github.com/corfyi/UCMCTrack/blob/7851a49078a6666725d1bda670f0046fcc0d715f/tracker/ucmc.py#L45-L196)**: Xem vòng ghép 2 giai đoạn High/Low và vòng đời `Tentative -> Confirmed -> Coasted`.
5. **[util/estimate_cam_para.py](https://github.com/corfyi/UCMCTrack/blob/7851a49078a6666725d1bda670f0046fcc0d715f/util/estimate_cam_para.py#L1-L115)**: Xem cách vẽ lưới mặt đường để tự ước lượng tham số camera chỉ từ 1 khung hình.

### 3.6. Áp dụng gì cho dự án của BẠN — và không nên áp dụng gì?

- **Nên áp dụng:**
  - **Ý tưởng điểm chạm đất (bottom-center `(x1+x2)/2, y2`) cho vạch đếm & bắt đi ngược chiều:** Trong [track.py#L41](../track.py#L41), `LineCounter` hiện đang dùng **tâm khung** `(x1+x2)/2, (y1+y2)/2`. Với xe cao như `bus` hoặc xe tải đi góc chéo, tâm khung bị lơ lửng trên không — có thể lệch khỏi làn đường thật hoặc băng qua vạch sớm/muộn hơn bánh xe! Chuyển sang điểm đáy khung (hoặc thử nghiệm so trên tập `dev`) là ý tưởng trực tiếp từ `mapper.py:131`.
  - **Áp dụng ground-plane / homography cho dự án giao thông Việt Nam (bắt đi ngược chiều, đo tốc độ, lọc làn):** Khi camera gắn cố định trên cột đèn giao thông, chỉ cần chỉnh tham số camera (hoặc 4 điểm homography làn đường) **một lần duy nhất cho mỗi camera**. Sau khi chiếu xuống mặt đất, hướng di chuyển `(Vx, Vy)` và vận tốc thật (m/s) trên mặt đường cực kỳ ổn định dù xe ở gần hay ở xa ống kính!
  - **Lưu ý nhỏ khi bắt "đi ngược chiều":** Cần giữ ít nhất vài khung xác nhận hướng di chuyển (tương tự cơ chế `birth_count >= 2` ở `ucmc.py:167` để không báo lỗi oan vì 1 khung phát hiện bị giật).
- **Không nên áp dụng:**
  - **Không thay ByteTrack bằng UCMCTrack trong web Gradio upload video bất kỳ ([app.py](../app.py)):** UCMCTrack đòi hỏi file `cam_para.txt` khớp với từng góc camera. Người dùng web của bạn tải lên bất kỳ video MP4 nào từ YouTube hay điện thoại — họ sẽ không có (và không muốn ngồi chỉnh tay) tham số camera cho mỗi video! Với bài toán video tùy ý không hiệu chuẩn, ByteTrack (không cần tham số camera) vẫn phù hợp hơn hẳn.

### 3.7. Giấy phép (Licence)

- **MIT License** ([LICENSE](https://github.com/corfyi/UCMCTrack/blob/7851a49078a6666725d1bda670f0046fcc0d715f/LICENSE)).
- **Ý nghĩa với bạn:** Rất thoáng! Dùng tự do cho cả portfolio lẫn sản phẩm thương mại đóng mã nguồn, chỉ cần giữ lại dòng bản quyền MIT khi sao chép code. *(Lưu ý: `demo.py` của họ gọi `ultralytics` YOLOv8, nhưng phần lõi `tracker/` và `detector/mapper.py` hoàn toàn độc lập dưới MIT.)*

---

## 4. TrackEval (`JonathonLuiten/TrackEval`)

- **Repo:** [JonathonLuiten/TrackEval](https://github.com/JonathonLuiten/TrackEval/tree/12c8791b303e0a0b50f753af204249e622d0281a) (commit `12c8791`)
- **Bài báo:** *HOTA: A Higher Order Metric for Evaluating Multi-Object Tracking* ([arXiv:2009.07736](https://arxiv.org/abs/2009.07736), IJCV 2020).

### 4.1. Bài toán nó giải quyết

Khi chỉnh tham số tracker (như `conf`, `buffer`, `match` trong [evaluate.py](../evaluate.py)), nếu chỉ nhìn vào tổng số xe đếm được thì lỗi **sót xe** và lỗi **đếm thừa** có thể triệt tiêu nhau (như chính docstring `tune()` của bạn đã cảnh báo!). Còn các thước đo MOT cũ như **MOTA** lại thiên vị detector (bỏ qua lỗi đổi ID), trong khi **IDF1** lại thiên vị việc giữ ID. **TrackEval** là thư viện chuẩn chính thức của MOTChallenge, KITTI và nhiều benchmark lớn, cung cấp bộ thước đo **HOTA** cân bằng cả phát hiện lẫn giữ ID, đồng thời tách rõ lỗi nằm ở **detector** hay ở **tracker**.

*Ví dụ đời thường:* Giống như chấm bài thi lái xe không chỉ bằng 1 điểm tổng mà tách riêng 2 cột: "Nhìn rõ đường không?" (**DetA**) và "Giữ đúng làn suốt chặng không?" (**AssA**). Nhờ tách ra, bạn biết ngay phải sửa mắt (detector) hay sửa tay lái (tracker).

### 4.2. Kiến trúc & 2 ý tưởng cốt lõi

```mermaid
flowchart LR
    A["Du lieu GT & Tracker (MOTChallenge / KITTI / ...)"] --> B["Dataset._calculate_box_ious (Tinh ma tran IoU vector hoa 1 lan)"]
    B --> C["Evaluator (Co the chay song song nhieu CPU bang Pool)"]
    C --> D["HOTA (DetA, AssA, LocA tren 19 nguong alpha)"]
    C --> E["CLEAR (MOTA, MOTP, IDSW, Frag)"]
    C --> F["Identity (IDF1, IDP, IDR)"]
    D & E & F --> G["Bang tong hop + CSV + Bieu do PDF/PNG"]
```

Hai ý tưởng thiết kế đáng học của TrackEval:
1. **Tách rời hoàn toàn `Dataset` và `Metric`:** Mỗi lớp dataset (như `MotChallenge2DBox`) chỉ lo đọc file và tính sẵn ma trận tương đồng `similarity_scores[t]` (IoU ở từng khung hình). Mọi thước đo (`HOTA`, `CLEAR`, `Identity`) đều dùng chung đúng cấu trúc `data` đó ([eval.py#L58-L130](https://github.com/JonathonLuiten/TrackEval/blob/12c8791b303e0a0b50f753af204249e622d0281a/trackeval/eval.py#L58-L130)).
2. **HOTA phân rã thành `DetA` × `AssA` trên nhiều ngưỡng IoU:** Không chấm chết ở 1 ngưỡng IoU = 0.5 như MOTA/IDF1, HOTA tính trên **19 ngưỡng** `alpha = 0.05, 0.10, ..., 0.95` (`np.arange(0.05, 0.99, 0.05)`, [hota.py#L17](https://github.com/JonathonLuiten/TrackEval/blob/12c8791b303e0a0b50f753af204249e622d0281a/trackeval/metrics/hota.py#L17)) rồi lấy trung bình — vừa thưởng cho khung ôm sát xe, vừa cân bằng 50/50 giữa phát hiện và giữ ID.

### 4.3. Không có train model — Học công thức MOTA, IDF1, HOTA qua ví dụ tính tay

**Nói rõ:** TrackEval là **bộ công cụ chấm điểm thuần Python/NumPy/SciPy**, không có model hay training.

Hãy cùng tính cả 3 thước đo trên **1 ví dụ giao thông nhỏ dài 6 khung hình** (mọi khung ghép đúng đều có **IoU = 0.80**):
- **Xe thật `GT1`** (ô tô) xuất hiện đủ **6 khung (1..6)**. Tracker bám đúng ở cả 6 khung, nhưng đến khung 4 bị **đổi ID** do khuất cột đèn: khung 1–3 mang `ID=A`, khung 4–6 mang `ID=B` (tức **1 IDSW**).
- **Xe thật `GT2`** (xe buýt) xuất hiện **4 khung (1..4)**. Tracker bám sạch bằng `ID=C` ở khung 1–3, nhưng **bỏ sót** ở khung 4 (**1 FN**).
- Ở khung 4, tracker nhận nhầm bóng cây thành một khung ma `ID=D` (**1 FP**).

Tổng kết nhanh: Có **10 khung thật (GT)** và **10 khung dự đoán**. Ở ngưỡng `IoU >= 0.5`, có `TP = 9`, `FN = 1`, `FP = 1`, `IDSW = 1`.

1. **MOTA** ([clear.py#L178](https://github.com/JonathonLuiten/TrackEval/blob/12c8791b303e0a0b50f753af204249e622d0281a/trackeval/metrics/clear.py#L178)):
   $$\text{MOTA} = \frac{\text{TP} - \text{FP} - \text{IDSW}}{\text{TP} + \text{FN}} = \frac{9 - 1 - 1}{9 + 1} = \frac{7}{10} = \mathbf{70.0\%}$$
   *Nhận xét:* Dù `GT1` bị đứt đôi ngay giữa video (nếu rơi đúng vạch đếm là bị đếm thành 2 xe!), MOTA chỉ trừ đúng `1/10 = 10%` cho lỗi `IDSW`. MOTA che giấu lỗi đổi ID rất dễ!

2. **IDF1** ([identity.py#L72-L86, L134](https://github.com/JonathonLuiten/TrackEval/blob/12c8791b303e0a0b50f753af204249e622d0281a/trackeval/metrics/identity.py#L72-L86)):
   - Ghép **toàn cục 1-1** giữa tập ID thật `{GT1, GT2}` và tập ID dự đoán `{A, B, C, D}` sao cho nhiều khung trùng nhất:
     - `GT2 <-> C`: đúng 3 khung.
     - `GT1 <-> A` (hoặc `B`, như nhau): đúng 3 khung. Khi đó `B` (3 khung) bị thừa, `D` (1 khung) bị thừa; 3 khung sau của `GT1` và 1 khung cuối của `GT2` bị thiếu.
   - Vậy `IDTP = 3 + 3 = 6`, `IDFN = 10 - 6 = 4`, `IDFP = 10 - 6 = 4`:
   $$\text{IDF1} = \frac{\text{IDTP}}{\text{IDTP} + 0.5\,\text{IDFP} + 0.5\,\text{IDFN}} = \frac{6}{6 + 2 + 2} = \frac{6}{10} = \mathbf{60.0\%}$$
   *Nhận xét:* IDF1 kéo điểm tụt từ 70% xuống 60%, phơi bày rõ lỗi đứt ID của `GT1`.

3. **HOTA** ([hota.py#L105-L112](https://github.com/JonathonLuiten/TrackEval/blob/12c8791b303e0a0b50f753af204249e622d0281a/trackeval/metrics/hota.py#L105-L112), [L170-L174](https://github.com/JonathonLuiten/TrackEval/blob/12c8791b303e0a0b50f753af204249e622d0281a/trackeval/metrics/hota.py#L170-L174)):
   - **Tại 1 ngưỡng `alpha = 0.50`** (vì IoU = 0.80 >= 0.50 nên cả 9 cặp đều đậu):
     - **Độ chính xác phát hiện (DetA):**
       $$\text{DetA}(0.5) = \frac{\text{TP}}{\text{TP} + \text{FN} + \text{FP}} = \frac{9}{9 + 1 + 1} = \frac{9}{11} \approx \mathbf{81.8\%}$$
     - **Độ chính xác liên kết ID (AssA):** Với mỗi cặp `(GT, ID)` đã khớp, tính độ trùng quỹ đạo $A = \frac{\text{khớp chung}}{\text{độ dài GT} + \text{độ dài ID} - \text{khớp chung}}$:
       - `(GT1, A)` xuất hiện 3 khung: $A = \frac{3}{6 + 3 - 3} = \frac{3}{6} = 0.50$
       - `(GT1, B)` xuất hiện 3 khung: $A = \frac{3}{6 + 3 - 3} = \frac{3}{6} = 0.50$
       - `(GT2, C)` xuất hiện 3 khung: $A = \frac{3}{4 + 3 - 3} = \frac{3}{4} = 0.75$
       - Trung bình trên 9 khung TP:
       $$\text{AssA}(0.5) = \frac{3\times 0.50 + 3\times 0.50 + 3\times 0.75}{9} = \frac{5.25}{9} = \frac{7}{12} \approx \mathbf{58.3\%}$$
     - **HOTA tại `alpha = 0.50`:**
       $$\text{HOTA}(0.5) = \sqrt{\text{DetA}(0.5) \times \text{AssA}(0.5)} = \sqrt{\frac{9}{11} \times \frac{7}{12}} = \sqrt{\frac{21}{44}} \approx \mathbf{69.1\%}$$
   - **Trung bình trên cả 19 ngưỡng `alpha = 0.05..0.95`** (cách TrackEval in ra bảng tổng hợp ở [_base_metric.py#L81-L83](https://github.com/JonathonLuiten/TrackEval/blob/12c8791b303e0a0b50f753af204249e622d0281a/trackeval/metrics/_base_metric.py#L81-L83)):
     - Vì mọi khung khớp đều có IoU = 0.80, có **16/19 ngưỡng** (`0.05..0.80`) đạt kết quả như trên và **3/19 ngưỡng** (`0.85, 0.90, 0.95`) bằng `0`.
     - Vậy $\text{DetA} = \frac{16}{19}\times 81.82\% \approx \mathbf{68.9\%}$, $\text{AssA} = \frac{16}{19}\times 58.33\% \approx \mathbf{49.1\%}$, và $\text{HOTA} = \frac{16}{19}\times 69.08\% \approx \mathbf{58.2\%}$.

**Bài học nhìn thấy ngay từ 3 con số:** Nếu nhìn `MOTA = 70%`, bạn không biết nên sửa detector hay tracker. Nhìn `DetA(0.5) = 81.8%` vs `AssA(0.5) = 58.3%`, bạn thấy ngay lập tức: **detector đang làm khá tốt, điểm yếu chính nằm ở việc tracker làm đứt ID!**

### 4.4. Cách họ tối ưu tốc độ (theo công bố của tác giả)

1. **Tính ma trận IoU vector hóa bằng NumPy 1 lần duy nhất** ([`_base_dataset.py#L250-L276`](https://github.com/JonathonLuiten/TrackEval/blob/12c8791b303e0a0b50f753af204249e622d0281a/trackeval/datasets/_base_dataset.py#L250-L276)), dùng lại cho cả HOTA, CLEAR và Identity.
2. **Trong HOTA, chỉ chạy thuật toán Hungarian 1 lần mỗi khung hình** rồi lọc lại kết quả cho cả 19 ngưỡng `alpha` bằng phép so sánh mảng ([hota.py#L86-L99](https://github.com/JonathonLuiten/TrackEval/blob/12c8791b303e0a0b50f753af204249e622d0281a/trackeval/metrics/hota.py#L86-L99)), thay vì chạy Hungarian 19 lần.
3. **Song song hóa theo từng video (sequence)** bằng `multiprocessing.pool.Pool` ([eval.py#L82-L104](https://github.com/JonathonLuiten/TrackEval/blob/12c8791b303e0a0b50f753af204249e622d0281a/trackeval/eval.py#L82-L104)).

**Số liệu tốc độ (tác giả công bố** trong [Readme.md#L137-L153](https://github.com/JonathonLuiten/TrackEval/blob/12c8791b303e0a0b50f753af204249e622d0281a/Readme.md#L137-L153), chấm CLEAR + Identity trên CPU Intel i7-9700K 8 nhân, trung vị 3 lần chạy):

| Bộ dữ liệu | Số nhân | TrackEval | MOTChallengeEvalKit | py-motmetrics | Tăng tốc (*tác giả công bố*) |
|---|---:|---:|---:|---:|---|
| MOT17-train (`Lif_T`) | 1 nhân | 9.64 s | 66.23 s | 99.65 s | 6.87× / 10.34× |
| MOT17-train (`Lif_T`) | 8 nhân | **1.62 s** | 29.51 s | *(không hỗ trợ)* | **18.22× / 61.51×** |
| MOT20-train (`LPC_MOT`) | 1 nhân | 18.63 s | 105.3 s | 175.17 s | 5.65× / 9.40× |

### 4.5. 4 file mã nguồn nên đọc (theo thứ tự)

1. **[hota.py](https://github.com/JonathonLuiten/TrackEval/blob/12c8791b303e0a0b50f753af204249e622d0281a/trackeval/metrics/hota.py#L24-L173)**: Đọc trọn cách tính `DetA`, `AssA`, `LocA`, `HOTA` trong chưa tới 150 dòng code cực kỳ sạch.
2. **[clear.py](https://github.com/JonathonLuiten/TrackEval/blob/12c8791b303e0a0b50f753af204249e622d0281a/trackeval/metrics/clear.py#L63-L185)**: Xem cách đếm `IDSW`, `Frag`, `MT/PT/ML` và công thức `MOTA`.
3. **[identity.py](https://github.com/JonathonLuiten/TrackEval/blob/12c8791b303e0a0b50f753af204249e622d0281a/trackeval/metrics/identity.py#L46-L90)**: Xem ma trận chi phí mở rộng `(N+M) × (N+M)` giải bài toán ghép ID toàn cục của `IDF1`.
4. **[eval.py](https://github.com/JonathonLuiten/TrackEval/blob/12c8791b303e0a0b50f753af204249e622d0281a/trackeval/eval.py#L54-L135)** + **[mot_challenge_2d_box.py](https://github.com/JonathonLuiten/TrackEval/blob/12c8791b303e0a0b50f753af204249e622d0281a/trackeval/datasets/mot_challenge_2d_box.py#L14-L55)**: Xem kiến trúc plugin của bộ chấm điểm và định dạng dữ liệu MOTChallenge chuẩn (để xuất kết quả UA-DETRAC của bạn sang chấm thử).

### 4.6. Áp dụng gì cho dự án của BẠN — và không nên áp dụng gì?

- **Nên áp dụng ngay (giá trị cao nhất trong 4 repo!):**
  - **Chẩn đoán 26 xe sót & 22 xe thừa của bạn bằng `DetA` vs `AssA`:** Hiện tại [evaluate.py](../evaluate.py#L110-L141) chấm rất tốt độ chính xác **qua vạch đếm** (96.5%), và đã có tách tập `dev`/`final` cực chuẩn. Nhưng nó chưa cho biết trong 26 xe sót + 22 xe thừa kia, bao nhiêu lỗi do **YOLO26s không thấy xe** (`DetA` thấp) và bao nhiêu lỗi do **ByteTrack làm gãy/trộn ID** (`AssA` thấp)! Xuất nhãn XML của UA-DETRAC và đầu ra `track_frames()` sang định dạng văn bản `frame,id,x,y,w,h,conf,-1,-1,-1` (MOTChallenge) rồi chạy TrackEval với `--DO_PREPROC False` (như [Readme.md#L119](https://github.com/JonathonLuiten/TrackEval/blob/12c8791b303e0a0b50f753af204249e622d0281a/Readme.md#L119) gợi ý) sẽ cho bạn biết điểm yếu chung nằm ở detector hay tracker. Nó không chỉ ra nguyên nhân của từng lỗi trong 48 lỗi đếm; muốn biết điều đó phải xem lại từng lần xe qua vạch.
  - **Đưa HOTA/IDF1 vào CV/Portfolio và dự án bắt lỗi Việt Nam:** Với bài toán bắt xe đi ngược chiều, giữ đúng ID trong nhiều khung liên tiếp là sống còn (`AssA` / `IDF1`). Biết báo cáo cả **chỉ số nghiệp vụ** (độ chính xác đếm / precision-recall bắt lỗi) lẫn **chỉ số tracking chuẩn** (HOTA, DetA, AssA) sẽ giúp dự án nổi bật hẳn khi phỏng vấn.
- **Không nên áp dụng:**
  - **Không cần viết class Dataset mới trong TrackEval** — chính tác giả khuyên ở [Readme.md#L113-L116](https://github.com/JonathonLuiten/TrackEval/blob/12c8791b303e0a0b50f753af204249e622d0281a/Readme.md#L113-L116): chỉ cần xuất kết quả của bạn sang định dạng `MOTChallenge` (10 dòng Python) là đủ.
  - **Không bỏ [evaluate.py](../evaluate.py):** HOTA đo chất lượng khung theo dõi trên cả video, còn [evaluate.py](../evaluate.py) đo đúng mục tiêu cuối cùng là đếm xe qua vạch — hãy dùng **song song** cả hai!

### 4.7. Giấy phép (Licence)

- **MIT License** ([LICENSE](https://github.com/JonathonLuiten/TrackEval/blob/12c8791b303e0a0b50f753af204249e622d0281a/LICENSE)).
- **Ý nghĩa với bạn:** Hoàn toàn tự do dùng trong portfolio, script đánh giá nội bộ lẫn sản phẩm thương mại (chỉ giữ bản quyền MIT nếu chép mã nguồn).

---

## 5. Bảng so sánh tổng hợp 4 repo

| Tiêu chí | RT-DETR / v2 | YOLOv10 | UCMCTrack | TrackEval |
|---|---|---|---|---|
| **Vai trò trong pipeline** | Detector (phát hiện) | Detector (phát hiện) | Tracker (theo dõi) | Evaluator (chấm điểm) |
| **Cần train model?** | Có (AdamW, 72–120 ep) | Có (SGD/AdamW, 500 ep COCO) | **Không** (toán học) | **Không** (đo lường) |
| **Cách bỏ NMS / ghép cặp** | Hungarian 1-1 + Self-Attention | Dual head `one2many` + `one2one` | Homography + Kalman 4D + MMD (`lapjv`) | Hungarian (`linear_sum_assignment`) |
| **Điểm nổi bật nhất** | Tách LR backbone/head (10×), Hybrid Encoder AIFI+CCFF, bỏ NMS | "Tiền bối" trực tiếp của YOLO26, đầu `one2one` chặn gradient | Chống rung camera không cần ReID, hiểu độ sâu mặt đường | Phân rã lỗi detector (`DetA`) vs tracker (`AssA`) |
| **Tốc độ (*tác giả công bố*)** | 217 FPS (v2-S, T4 TRT FP16) | 2.49 ms / ~402 FPS (v10-S, T4 TRT FP16) | >1000 FPS (1 CPU, chỉ tracking) | 1.62 s / MOT17-train (8 nhân CPU) |
| **Giấy phép** | **Apache-2.0** | **AGPL-3.0** | **MIT** | **MIT** |
| **Mức độ cần cho bạn lúc này** | Cao (học fine-tune & giấy phép thương mại) | Cao (hiểu sâu YOLO26 đang dùng) | Trung bình–Cao (rất hợp bài toán ngược chiều) | **Rất cao** (dùng được ngay) |

---

## 6. Top 5 bài học đắt giá nhất cho dự án của bạn

1. **Tách rõ lỗi Detector và lỗi Tracker trước khi tinh chỉnh (từ TrackEval):** Đừng đoán mò xem 26 xe sót / 22 xe thừa trong [evaluate.py](../evaluate.py) là do YOLO26s hay do ByteTrack. Hãy đo **HOTA = √(DetA × AssA)**: `DetA` thấp thì cải thiện dữ liệu/detector; `AssA` thấp thì chỉnh tracker (`buffer`, `match`, điểm chạm đất, hoặc homography).
2. **Fine-tune trên dữ liệu camera cố định cần LR nhỏ cho backbone & đóng băng cẩn thận (từ RT-DETR):** RT-DETR dùng `lr=1e-5` cho backbone (nhỏ hơn 10× so với head) và `freeze_norm=True` để không phá đặc trưng cũ. Trong khi đó, Ultralytics `optimizer=auto` dùng LR lớn hơn nhiều và không hạ riêng LR backbone — cộng với `freeze=10` của YOLO26s vẫn để mở `C2PSA` và toàn bộ neck/head, rất dễ khiến mô hình học thuộc nhanh trên UA-DETRAC (đạt đỉnh ngay epoch 1).
3. **Bạn đang chạy "con cháu" của YOLOv10 — hãy khai thác đúng thế mạnh của nó (từ YOLOv10 + `.venv`):** YOLO26s đã kế thừa đầu `one2one` NMS-free của YOLOv10 và còn bỏ luôn DFL (`reg_max=1`). Để đạt tốc độ thật trên RTX 4060 Ti và tối ưu Docker/Gradio, hãy export sang **TensorRT FP16** thay vì chạy file `.pt` thuần; đồng thời hiểu rằng nút chặn NMS nhẹ ở [app.py#L51](../app.py#L51) vẫn hữu ích để dọn các ca trùng 2 class (`bus` + `car`).
4. **Dùng điểm chạm đất `(x_center, y_bottom)` và phép chiếu mặt đường cho bài toán làn đường / ngược chiều (từ UCMCTrack):** Tâm khung 2D hay bị lệch theo chiều cao xe. Dùng điểm giữa cạnh đáy cho [LineCounter](../track.py#L41) và dùng ma trận homography (4 điểm trên mặt đường từ camera giao thông cố định ở Việt Nam) sẽ giúp xác định hướng đi, làn xe và lỗi đi ngược chiều chính xác hơn hẳn so với tọa độ pixel thô.
5. **Để ý giấy phép ngay từ khi lên ý tưởng sản phẩm (từ cả 4 repo):** Portfolio mở thì dùng YOLO26/YOLOv10 rất ổn, nhưng nếu sau này bạn muốn biến hệ thống bắt lỗi giao thông Việt Nam thành **dịch vụ web thương mại đóng mã nguồn**, giấy phép **AGPL-3.0** của Ultralytics là rào cản pháp lý thật sự — khi đó bộ đôi **RT-DETRv2 (Apache-2.0) + UCMCTrack/ByteTrack tự cài (MIT)** là hướng ít ràng buộc hơn về giấy phép code. Bạn vẫn phải kiểm tra giấy phép của dữ liệu train và trọng số model; đây không phải tư vấn pháp lý.

---

## 7. Lộ trình học theo thứ tự giá trị (kèm bài tập thực hành trên chính dự án của bạn)

Mỗi bước gắn với **1 bài tập nhỏ** làm trực tiếp trên `E:\ProjectAI\cv` (không cần đổi toàn bộ hệ thống) và **1 dấu hiệu rõ ràng** để kiểm tra đã thành công.

### Bước 1 — TrackEval: Đo `DetA` vs `AssA` trên 20 video `dev` của UA-DETRAC
- **Đọc trước:** `hota.py`, `clear.py`, `identity.py`.
- **Bài tập nhỏ:** Viết một script tạm xuất nhãn XML từ `load_truth()` trong [evaluate.py](../evaluate.py#L42) và kết quả `track_frames()` (lọc bỏ vùng `ignored`) của `best.pt` (tải từ Hugging Face `quoocnhaan/VeCount`) trên 20 video `dev` ra định dạng MOTChallenge (`frame,id,x,y,w,h,conf,-1,-1,-1`), rồi chạy TrackEval (`HOTA`, `CLEAR`, `Identity`, `--DO_PREPROC False`).
- **Cách kiểm tra thành công:** Bạn in ra được bảng có đầy đủ `HOTA`, `DetA`, `AssA`, `MOTA`, `IDF1`, `IDSW` cho cả `best.pt` và một checkpoint khác do bạn tự train, và chỉ ra được rõ ràng xem mô hình tốt hơn thắng chủ yếu nhờ `DetA` (nhận diện tốt hơn) hay `AssA` (giữ ID tốt hơn).

### Bước 2 — YOLOv10 + YOLO26 (`.venv`): Hiểu tận gốc mô hình đang chạy & Export TensorRT
- **Đọc trước:** `yolov10s.yaml`, `head.py` (`v10Detect`), `loss.py` (`v10DetectLoss`), rồi đối chiếu với `.venv/Lib/site-packages/ultralytics/cfg/models/26/yolo26.yaml` và `loss.py` (`E2ELoss`).
- **Bài tập nhỏ:**
  1. Thử chạy `evaluate.py dev` khi **bật** và **tắt** dòng `nms(..., MAX_OVERLAP)` ở [app.py#L51](../app.py#L51) để đo chính xác lượng xe đếm thừa (`extra`) đến từ lỗi trùng class/khung của đầu `one2one`.
  2. Export `best.pt` sang ONNX hoặc TensorRT FP16 (`imgsz=960`) trên RTX 4060 Ti và đo `ms per frame` bằng [track.py](../track.py#L177) so với bản `.pt`.
- **Cách kiểm tra thành công:** Bạn có 2 con số thực đo: (a) chênh lệch `missed + extra` khi có/không có lớp NMS chặn ở `0.7`, và (b) tốc độ ms/frame của TensorRT FP16 giảm rõ rệt so với `.pt` trong khi số đếm trên 1 video `dev` giữ gần như y hệt.

### Bước 3 — RT-DETR: Học bài học fine-tune chống overfit sớm (chuẩn bị cho dữ liệu Việt Nam)
- **Đọc trước:** `rtdetr.py`, `hybrid_encoder.py`, `matcher.py`, `optimizer.yml`, `dataloader.yml`.
- **Bài tập nhỏ:** Lấy một tập con nhỏ của UA-DETRAC (chia train/val **theo từng chuỗi video `MVI_*`**, không trộn khung hình cùng video vào cả train và val) và chạy 2 lần fine-tune ngắn với YOLO26s: lần 1 dùng mặc định (`optimizer=auto`), lần 2 áp dụng bài học từ RT-DETR (`optimizer="AdamW"`, `lr0=1e-4`, `warmup_epochs=3`, `close_mosaic=3`, bật augmentation màu/scale).
- **Cách kiểm tra thành công:** So sánh `results.csv` của 2 lần chạy và trả lời được: epoch nào tốt nhất, `mAP50-95` cao nhất là bao nhiêu, `val/box_loss` tăng lại từ khi nào. *[Suy đoán]* Lần 2 có thể đạt đỉnh muộn hơn. Nếu không, đó vẫn là một kết quả có ích: vấn đề có lẽ nằm ở dữ liệu, không phải LR.

### Bước 4 — UCMCTrack: Thử điểm chạm đất & Homography cho bài toán bắt đi ngược chiều
- **Đọc trước:** `demo.py`, `detector/mapper.py`, `tracker/kalman.py`, `tracker/ucmc.py`.
- **Bài tập nhỏ:**
  1. Trên tập `dev` của UA-DETRAC, thử đổi điểm theo dõi trong [LineCounter.update](../track.py#L41) từ tâm khung `(x1+x2)/2, (y1+y2)/2` sang điểm đáy `(x1+x2)/2, y2` rồi chạy `evaluate.py dev` để xem `missed + extra` tăng hay giảm.
  2. Lấy 1 clip giao thông Việt Nam (camera cố định), chọn 4 điểm tạo hình chữ nhật trên mặt đường bằng `cv2.getPerspectiveTransform` để chiếu điểm đáy `(x_center, y_bottom)` của từng xe máy xuống tọa độ mặt đường `(X, Y)`, rồi tính vector vận tốc trung bình qua 5 khung gần nhất để gắn cờ đỏ cho xe đi ngược chiều làn đường.
- **Cách kiểm tra thành công:** (a) Có bảng so sánh thực đo giữa tâm khung và điểm đáy trên 20 video `dev`; và (b) trên clip giao thông Việt Nam, video xuất ra đánh dấu đúng hướng mũi tên trên mặt đường và chỉ bật cảnh báo khi xe thực sự đi ngược hướng liên tục qua nhiều khung (không bị nháy cảnh báo giả do rung khung).

---

## 8. Từ điển thuật ngữ nhanh (Glossary)

- **NMS (*Non-Maximum Suppression*):** Thuật toán hậu xử lý xóa các khung dự đoán chồng lên nhau quá ngưỡng IoU, chỉ giữ khung điểm cao nhất.
- **End-to-end / NMS-free:** Mô hình dự đoán trực tiếp mỗi vật thể đúng 1 khung, không cần bước NMS phía sau.
- **Backbone / Neck / Head:** 3 phần của detector — **Backbone** (trích đặc trưng ảnh), **Neck** (trộn đặc trưng nhiều kích cỡ như FPN/PAN), **Head** (đầu dự đoán tọa độ khung và tên lớp).
- **Self-Attention / Transformer:** Cơ chế cho phép mọi vị trí (hoặc mọi khung ứng viên) trao đổi thông tin với nhau trên toàn ảnh thay vì chỉ nhìn lân cận như CNN.
- **Object Query:** Một vector "ô trống" trong DETR đại diện cho một vật thể tiềm năng mà decoder sẽ tinh chỉnh thành khung và nhãn.
- **Hungarian Matching (`linear_sum_assignment`):** Thuật toán ghép đôi 1-1 tối ưu tổng chi phí nhỏ nhất (dùng trong RT-DETR để gán nhãn, và trong ByteTrack/UCMCTrack/TrackEval để ghép khung theo dõi).
- **Dual Assignments (one-to-many / one-to-one):** Huấn luyện song song 2 đầu — một đầu gán nhiều vị trí cho 1 vật (học nhanh), một đầu gán 1-1 (chạy thật không cần NMS).
- **DFL (*Distribution Focal Loss*):** Cách dự đoán cạnh khung dưới dạng phân bố xác suất trên nhiều mốc (`reg_max=16` ở YOLOv8/v10); YOLO26 bỏ DFL (`reg_max=1`) để dùng L1 đơn giản hơn.
- **EMA (*Exponential Moving Average*):** Giữ một bản sao trung bình trượt mượt của trọng số model trong lúc train; thường cho kết quả validation ổn định hơn trọng số cuối cùng.
- **Warmup:** Tăng dần learning rate từ gần 0 lên mức đặt trong vài epoch/bước đầu để tránh gradient nổ sớm.
- **Differential Learning Rate:** Đặt learning rate nhỏ hơn cho backbone (đã pretrain) và lớn hơn cho head (phần mới) khi fine-tune.
- **Homography:** Phép biến đổi ma trận `3×3` ánh xạ qua lại giữa một mặt phẳng 3D (như mặt đường) và ảnh 2D từ camera.
- **Kalman Filter:** Bộ lọc toán học dự đoán vị trí tiếp theo của vật thể dựa trên vị trí + vận tốc cũ, rồi trộn với phép đo mới theo mức độ tin cậy (hiệp phương sai).
- **Mahalanobis Distance:** Khoảng cách tính theo đơn vị độ lệch chuẩn (có tính tới hình dáng elip sai số theo từng hướng), thay vì khoảng cách Euclid hay IoU.
- **IDSW (*ID Switch*):** Số lần một vật thể thật bị tracker đổi sang mã ID khác giữa chừng.
- **MOTA / IDF1 / HOTA:** Ba thước đo MOT chuẩn — **MOTA** nặng về phát hiện (`FP, FN, IDSW`), **IDF1** nặng về khớp ID toàn video, còn **HOTA** cân bằng cả hai qua $\sqrt{\text{DetA} \times \text{AssA}}$ trên 19 ngưỡng IoU.
- **AGPL-3.0 / Apache-2.0 / MIT:** Ba giấy phép mã nguồn mở — **MIT** và **Apache-2.0** thoáng cho sản phẩm thương mại đóng mã nguồn; **AGPL-3.0** yêu cầu công khai mã nguồn nếu triển khai làm dịch vụ mạng cho người dùng (trừ khi mua bản quyền thương mại).
