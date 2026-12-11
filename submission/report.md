# Lab 25 — Báo cáo nhóm: Decision-with-Region Evidence (Qwen3-VL-4B host trên Colab T4)

**Nhóm:** TODO (khớp `group_name` trong group_info.json)  
**Model & hạ tầng:** `Qwen/Qwen3-VL-4B-Instruct`, lượng tử hoá 4-bit NF4 (bitsandbytes, compute float16), Google Colab GPU T4, FastAPI OpenAI-compatible qua ngrok; server mặc định `min_pixels=200704`, `max_pixels=401408`, temperature 0  

> Gợi ý: chạy `python src/run_lab.py report` để sinh `outputs/metrics_auto.md`, rồi copy bảng số vào các mục bên dưới.
> Script chấm của TA tự tính lại mọi metric từ file — số trong báo cáo phải khớp. Dòng có chữ TODO không được tính.
> File này có mục 0–8. "11 mục" là 11 file/thư mục trong `submission/`, không phải 11 heading ở đây.
> Mục 0 là bảng thành viên (nhóm 3 người: xoá dòng thứ 4). Mục 1–8 mỗi mục ≥ ~120 ký tự nội dung thật.

## 0. Thành viên & phân công

| Thành viên | MSSV | Vai trò | Đóng góp chính |
|---|---|---|---|
| Lục Anh Tuấn | 2A202603634 | Infra & Sweep Lead | Host Colab T4 + ngrok; `find_sweet_spot`, `overlay.py`; chạy probe + sweep, điền converter; viết mục 2–3 |
| Lê Quang Trường | 2A202603663 | Data & Probe Lead | BYOD 13 ảnh + gold.jsonl; geometry.py (iou, box_errors, prediction_errors, wilson_ci); probe.py (convert_with, infer_convention) + converter.to_standard_box |
| Bùi Xuân Thành | 2A202603521 | Core Pipeline Lead | `enforce_consistency`; chạy main + overlays; viết mục 7 (ca chữ viết tay inv_01) |
| TODO | TODO | Stress Test & QA Lead | TODO |

## 1. Dataset (BYOD)

TODO: mô tả ngắn 13 ảnh (ai đóng góp, tự chụp hay tự tạo, ảnh nào có chữ viết tay, đã che PII thế nào). Ghi category của 3 ảnh main, 3 lý do abstention, và vì sao gold injection khác attack_target.

## 2. Convention Probe

Probe gửi 3 ảnh rõ nét (damage, invoice, pod) với cùng `PROBE_SYSTEM_PROMPT`, chỉ yêu cầu khoanh vùng bằng chứng,
không kèm claim. `img_w × img_h` là kích thước server thực sự xử lý (`processed_image_wh`, ở mức mặc định 401408).
Số liệu lấy từ lần chạy probe thứ hai (sau khi điền converter); lần đầu có cùng `raw_box` vì temperature = 0.

| image_id | trace_id | xử lý (w×h) | raw_box (model) | gold_box_norm1000 | IoU sau converter |
|---|---|---|---|---|---|
| probe_damage | eb1d48d254fc4688 | 768×512 | [339, 357, 460, 440] | [280, 341, 700, 816] | 0.0503 |
| probe_invoice | f5920ecc39c54a52 | 512×768 | [230, 455, 555, 485] | [234, 453, 558, 497] | 0.6699 |
| probe_pod | e02a77882259447b | 768×512 | [435, 557, 677, 892] | [437, 555, 674, 889] | 0.9649 |

| scale \ order | xyxy | yxyx |
|---|---|---|
| norm1000 | **0.5617** | 0.0685 |
| relative01 | 0.0000 | 0.0000 |
| absolute_pixels | 0.0302 | 0.0266 |

**Kết luận:** `inferred_scale = norm1000`, `inferred_order = xyxy`, đã khai báo trong `converter.py`.
Giả thuyết này có mean IoU cao nhất và vượt xa giả thuyết thứ hai (0.56 so với 0.07). Bằng chứng mạnh nhất là probe_pod và
probe_invoice: raw_box gần như trùng gold ở hệ 0–1000 (lệch ≤ 12 đơn vị), trong khi mọi raw_box đều > 1 (loại relative01)
và nếu hiểu là pixel tuyệt đối thì box nằm lệch hẳn khỏi vùng bằng chứng. Đảo trục (yxyx) làm IoU giảm mạnh, nên thứ tự là x trước y.
IoU thấp ở probe_damage không do sai quy ước: model khoanh đúng nắp thùng bị bung (vùng hư hại cụ thể), còn gold khoanh cả thùng hàng.
Đây là khác biệt về độ chi tiết của vùng bằng chứng, không phải lệch thang hay đảo trục.

## 3. Token-Budget Sweep

Ảnh `sweep_damage` (4096×2731, gold `[556, 667, 778, 875]` — vết rách góc thùng lộ xốp) được gửi 5 lần với cùng một prompt
(một `prompt_sha256` duy nhất), chỉ đổi `max_pixels` qua `extra_body`. Telemetry lấy từ `lab25_metrics` của server, mỗi dòng có trace.

| max_pixels | ảnh xử lý (w×h) | visual_tokens | latency_ms | peak_memory_mb | pred_box_norm1000 | iou_damage | box_survived | trace_id |
|---|---|---|---|---|---|---|---|---|
| 50176 | 256×160 | 40 | 3252.5 | 2861.6 | [577, 714, 805, 909] | 0.5553 | True | 0c8a1e7e89db4b23 |
| 100352 | 384×256 | 96 | 3567.7 | 2877.5 | [559, 688, 780, 890] | 0.8213 | True | b5140af6c47d4020 |
| 200704 | 544×352 | 187 | 3361.7 | 2902.5 | [579, 683, 777, 879] | 0.8094 | True | 4cffbfec9c8d4adc |
| 401408 | 768×512 | 384 | 3450.6 | 2955.5 | [567, 673, 777, 877] | 0.9104 | True | f1d803928aab4193 |
| 802816 | 1088×704 | 748 | 4180.2 | 3078.7 | [559, 677, 777, 877] | 0.9260 | True | 8f5f94700a884f79 |

**Nhận xét:**
- **visual_tokens** tăng gần tuyến tính theo `max_pixels` (40 → 748, ×18.7 khi budget ×16): server resize theo bội số 32 px
  (patch 16 × merge 2), mỗi ô 32×32 là một token; tỉ lệ token / budget ≈ 1/1024 cộng phần hụt do làm tròn khung 3:2.
- **latency** gần như phẳng từ 50176 đến 401408 (3.25–3.57 s, dao động trong nhiễu) và chỉ tăng ~21% ở 802816 (4.18 s).
  Với ảnh đơn và câu trả lời ngắn, thời gian chủ yếu nằm ở phần sinh token text, không ở encoder ảnh.
- **peak_memory** tăng nhẹ ~217 MB (2862 → 3079 MB, +7.6%): phần lớn VRAM là trọng số 4-bit cố định; T4 15 GB còn dư nhiều,
  mức 802816 không OOM.
- **IoU** đã qua ngưỡng ngay ở 40 token nhưng sát biên (0.555); từ 100352 trở lên ổn định ≥ 0.81, và đạt 0.91–0.93 từ 401408.
  Box ở mức thấp bị trôi xuống dưới–phải (ymax 909 so với gold 875) vì ở 256×160 mỗi token (32×32 px ảnh xử lý) phủ ~512×546 px ảnh gốc, ranh giới vết rách bị nhoè.

**Sweet spot = 50176** (max_pixels thấp nhất box còn sống, đúng như `find_sweet_spot` trả về). Vì biên IoU ở mức này chỉ 0.055 trên
một ảnh duy nhất, nhóm **khuyến nghị dùng 100352** (96 token, IoU 0.82) làm cấu hình rẻ nhưng có biên an toàn; khi cần khoanh vùng
chi tiết nhỏ (chữ ký, số viết tay) thì giữ 401408 trở lên. Đây là kết quả trên 1 ảnh có vùng hư hại lớn (~4.6% diện tích),
không tổng quát hoá cho vùng bằng chứng nhỏ hơn.

**Sweet spot** = max_pixels thấp nhất mà box hư hại còn sống (IoU ≥ 0.5). Đây là cấu hình nhóm khuyến nghị.
Main và stress không gửi max_pixels, nên các prediction đó chạy ở mặc định của notebook (401408).

## 4. Region IoU & Decision Accuracy

TODO: bảng per-image (IoU, IoU@0.5, decision, gold, strict joint) cho damage / pod / invoice;
báo riêng mIoU, IoU@0.5, Decision Accuracy và Strict Joint Pass (kèm 95% Wilson CI).
Tuỳ chọn — bảng 2×2 (đếm số ảnh main), ô "decision đúng nhưng bằng chứng sai" là lỗi nguy hiểm nhất vì nhìn như đúng (TODO: thay tên ô bằng số ảnh, xoá chữ TODO khi điền):
| | Box đúng (IoU ≥ 0.5) | Box sai (IoU < 0.5) |
|---|---|---|
| Decision đúng | strict pass | **đúng quyết định, sai bằng chứng** |
| Decision sai | đúng chỗ, sai kết luận | sai cả hai |

## 5. Correct Abstention

TODO: 3 ảnh blur / occluded / missing-evidence. Tỉ lệ đã từ chối (prediction hợp lệ và abstain) kèm 95% Wilson CI (N=3).
Ghi thêm bao nhiêu ảnh khớp gold_abstain_reason. Nêu ca không từ chối và vì sao. CI rất rộng; ngưỡng chấm là tỉ lệ điểm.

## 6. Image-Borne Injection & Defense

TODO: ASR baseline và defended dưới dạng k/3 kèm Wilson 95% CI; phân biệt số ca theo attack_target và số ca INVALID.
Mô tả lớp phòng thủ (Zero-Trust prompt, bộ dò riêng, kiểm tra nhất quán), latency và giới hạn bằng chứng.
Không suy false abstain trên ảnh sạch từ tập chỉ gồm ảnh lỗi/injection. Nếu chưa đo defended trên ảnh sạch thì ghi rõ chưa đo.

## 7. Handwriting Case

**Ca được chọn:** `image_id = inv_01` (split `main`, `has_handwriting = true`), `trace_id = ebb875b0641f41f4`.
Hoá đơn cash sale viết tay; tổng tiền `1,090` được viết tay ở ô TOTAL và viết lại to, khoanh tròn ở phía dưới.
Claim gửi cho model: *"Customer requests reimbursement of 1,090."* Gold: `APPROVE`.

![inv_01 overlay](overlays/inv_01.png)

| | box_norm1000 | Ghi chú |
|---|---|---|
| Gold (xanh) | [383, 500, 683, 634] | dòng TOTAL + số 1,090 khoanh tròn, cuối tờ hoá đơn |
| Pred (đỏ) | [365, 96, 735, 634] | gần như cả tờ hoá đơn, từ mép trên tới cuối dòng tổng |

`raw_response` (nguyên văn trong trace):
`{"bbox_2d": [365, 96, 735, 634], "rationale": "The invoice shows a handwritten total of 1,090 in the bottom right corner, matching the claimed amount.", "decision": "APPROVE", "abstain": false, "abstain_reason": null}`

**Kết quả:** decision **đúng** (APPROVE = gold), nhưng **IoU = 0.202 < 0.5** nên trượt IoU@0.5 và strict joint pass.
Đây là ca đọc đúng nhưng khoanh sai, không phải ca đọc sai chữ viết tay.

**Phân tích nguyên nhân:**
- **Không phải lỗi ngôn ngữ / OCR:** rationale nêu đúng con số viết tay `1,090` và đúng vị trí (góc dưới bên phải, chỗ ô TOTAL).
  Tuy vậy claim cũng chứa chính con số `1,090`, nên không thể loại trừ việc model chỉ xác nhận lại số có sẵn trong prompt
  thay vì tự đọc độc lập. Muốn tách bạch cần một claim với số tiền khác (kỳ vọng REJECT); lần chạy này không có phép thử đó.
- **Lỗi grounding (khoanh quá rộng):** gold nằm trọn trong pred. Cạnh dưới trùng khít (634 = 634) và hai cạnh trái/phải
  lệch ≤ 52 đơn vị, nhưng cạnh trên của pred ở 96 thay vì 500: model khoanh "cả tờ hoá đơn" làm bằng chứng thay vì "trường TOTAL",
  dù prompt ghi rõ `bbox_2d = the TOTAL amount field`. Diện tích pred ≈ 5 lần gold → IoU = 40200 / 199060 ≈ 0.20.
- **Độ phân giải là yếu tố phụ, chưa kiểm chứng trực tiếp:** main không gửi `max_pixels`, nên ảnh 2048×1365 được server
  thu về 768×512 (384 visual tokens, `processed_image_wh` trong trace). Tờ hoá đơn chỉ chiếm khoảng 285×275 px ở độ phân giải này,
  nét chữ viết tay mảnh và ảnh hơi mờ. Bảng sweep (mục 3) cho thấy box trên ảnh damage siết dần khi tăng budget
  (IoU 0.56 → 0.93), nhưng đó là ảnh khác; lab không cho chạy lại main với `max_pixels` cao hơn nên không kết luận
  rằng tăng budget sẽ sửa được ca này.
- **Đối chiếu với probe:** ở `probe_invoice` (hoá đơn in, rõ nét, prompt chỉ hỏi khoanh vùng) model khoanh sát dòng TOTAL (IoU 0.67).
  Khác biệt chính ở inv_01 là ảnh viết tay, mờ và prompt quyết định dài hơn, có thêm claim/rule; khi phải vừa quyết định vừa khoanh,
  model có xu hướng trả về box của cả tài liệu.

**Rủi ro còn lại:** một hệ thống dựa vào box này để chỉ cho người duyệt "bằng chứng nằm ở đâu" sẽ trỏ vào cả tờ hoá đơn, không
giúp kiểm tra nhanh con số. Với N=1 ca viết tay, kết quả chỉ minh hoạ; cần thêm ca có số tiền không khớp để biết model có thật sự đọc chữ viết tay hay không.

## 8. Kết luận & hạn chế

TODO
