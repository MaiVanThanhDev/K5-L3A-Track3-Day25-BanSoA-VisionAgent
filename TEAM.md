# TEAM — Lab 25 Vision Agent

- **Tên nhóm:** TODO (khớp `group_name` trong `submission/group_info.json`)
- **Level/lớp:** TODO (ghi đúng mã level/lớp do coach công bố, áp dụng cả L3 và L4)
- **Link repo nhóm:** TODO

> Thông tin thành viên ở đây phải khớp `submission/group_info.json` và mục 0 của `submission/report.md` (họ tên, MSSV, vai trò).
> Repo là public: chỉ ghi họ tên và MSSV, **không** ghi số điện thoại, email, địa chỉ.

# Thành viên

| STT | Họ và tên | MSSV | Vai trò | Đóng góp chính |
|---|---|---|---|---|
| 1 | Lục Anh Tuấn | 2A202603634 | Infra & Sweep Lead | Host Qwen3-VL-4B trên Colab T4 + ngrok; `find_sweet_spot`, `overlay.py`; chạy probe + token sweep, điền converter; viết mục 2–3 report |
| 2 | Lê Quang Trường | 2A202603663 | Data & Probe Lead | BYOD 13 ảnh + gold.jsonl; geometry.py (iou, box_errors, prediction_errors, wilson_ci); probe.py (convert_with, infer_convention) + converter.to_standard_box |
| 3 | TODO | TODO | Core Pipeline Lead | TODO |
| 4 | TODO | TODO | Stress Test & QA Lead | TODO |

Nhóm 3 người: xoá dòng 4 ở đây, trong `submission/group_info.json` và trong mục 0 của `submission/report.md`. Chia phần Stress Test & QA cho 3 người và ghi rõ trong cột đóng góp.

Data & Probe Lead viết `src/lab25/geometry.py` (kể cả `wilson_ci`) và Bước 3. Core Pipeline Lead viết `enforce_consistency`, chạy main/overlay, và soạn mục 7 (ca chữ viết tay) của report. Stress Test & QA Lead viết `DEFENDED_SYSTEM_PROMPT` và các mục còn lại của report.

# Cá nhân

INDIVIDUAL — mỗi thành viên tự khai đóng góp và điều đã học.

Mỗi thành viên sao chép mục mẫu bên dưới, đổi tiêu đề thành họ tên không dấu và MSSV của mình, rồi **tự** điền.

## HoVaTen-MSSV

- Vai trò:
- Phần đã làm (file / commit):
- Điều đã hiểu được:
- Khó khăn và cách xử lý:

## LucAnhTuan-2A202603634

- Vai trò: Infra & Sweep Lead
- Phần đã làm (file / commit):
  - Host `Qwen/Qwen3-VL-4B-Instruct` (4-bit NF4) trên Colab T4, mở endpoint OpenAI-compatible qua ngrok, chia URL + API key cho nhóm (`src/Colab_Host_Qwen3_VL_4B_T4.ipynb`).
  - `src/lab25/sweep.py` — `find_sweet_spot` (commit 34edc00).
  - `src/lab25/overlay.py` — `norm1000_to_pixels`, `draw_overlay` (commit a8473d3).
  - Chạy `run_lab.py probe` + `sweep` (5 mức 50176 → 802816), điền `submission/converter.py`, ghi `convention_probe.json`, `token_sweep.csv`, `raw_traces.jsonl` (commit 5a3711a).
  - Viết mục 2 (Convention Probe) và mục 3 (Token-Budget Sweep) của `submission/report.md`.
- Điều đã hiểu được: Qwen3-VL resize ảnh theo bội số 32 px (patch 16 × merge 2), nên số visual token tăng gần tuyến tính theo `max_pixels` (40 → 748 token), trong khi latency và VRAM tăng chậm hơn nhiều vì phần lớn chi phí là trọng số model 4-bit và phần sinh text. Quy ước toạ độ box phải đo trên endpoint thật bằng probe (so 6 giả thuyết scale × order) chứ không đoán theo tài liệu. Hash chain trong `raw_traces.jsonl` buộc cả nhóm chạy model tuần tự trên một máy.
- Khó khăn và cách xử lý: cell cài thư viện trên Colab báo xung đột `torchtune requires datasets` — kiểm tra thấy notebook cố ý gỡ `datasets` và không dùng `torchtune`, nên bỏ qua. Lần chạy probe đầu converter chưa có quy ước nên box quy đổi rỗng; đọc `convention_probe.json` (norm1000/xyxy, mean IoU 0.56) rồi điền converter và chạy lại. Phối hợp với nhóm để chỉ một máy ghi trace, push trace ngay sau khi chạy.
