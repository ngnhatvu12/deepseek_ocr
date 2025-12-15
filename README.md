# DeepSeek OCR Tool (Windows)
### DeepSeek API (SiliconFlow) / Hugging Face Local / Fine-tuned Model

DeepSeek OCR Tool là ứng dụng OCR có giao diện (PySide6) dành cho Windows, hỗ trợ **3 chế độ OCR** và **workflow tạo – review – fine-tune dataset** hoàn chỉnh.

---

## ✨ Các chế độ OCR được hỗ trợ

1. **API (SiliconFlow – DeepSeek Vision)**
   - Gửi ảnh lên DeepSeek Vision API
   - Model: `deepseek-ai/deepseek-vl2`
   - Nhanh, không cần tải model về máy
   - Cần API Key SiliconFlow

2. **HF Base (Local – Hugging Face)**
   - Chạy model `deepseek-ai/DeepSeek-OCR` trực tiếp trên máy
   - Không tốn API
   - Rất nặng, yêu cầu máy mạnh (CPU/GPU, RAM)

3. **Fine-tuned (Local)**
   - Chạy model đã fine-tune từ dataset của bạn
   - Phù hợp khi OCR dữ liệu đặc thù (biển báo, tài liệu riêng, form…)

---

## 🧠 Chức năng nâng cao: Review Dataset & Fine-tune

Ngoài OCR 1 ảnh, tool hỗ trợ **workflow hoàn chỉnh để huấn luyện OCR**:

- Quét thư mục ảnh (đệ quy)
- OCR **chỉ các ảnh mới** (chưa có trong dataset)
- Review & sửa `correct_text`
- Lưu `output_dataset.json`
- Train model fine-tuned
- OCR lại bằng model đã train

---

# 1️⃣ Tải & chạy tool

## 1.1. File tải về gồm những gì?

Sau khi tải file zip release và giải nén, bạn sẽ có tối thiểu:

- `DeepSeekOCRTool.exe`
- `.env.example`
- `README.md`

⚠️ **Không có file `.env` sẵn.**  
Người dùng **tự tạo `.env` và tự nhập API key của mình**.

---

## 1.2. Chạy tool

- Double-click `DeepSeekOCRTool.exe`
- Nếu Windows SmartScreen hiện cảnh báo:
  - Chọn **More info → Run anyway**

---

# 2️⃣ Cấu hình bắt buộc trước khi sử dụng

Tool đọc cấu hình từ file **`.env`**, nằm **cùng thư mục với file `.exe`**.

## 2.1. Tạo file `.env`

1. Copy file `.env.example`
2. Đổi tên thành `.env`
3. Mở `.env` bằng Notepad hoặc VS Code

---

# 3️⃣ Hướng dẫn lấy API Key từ SiliconFlow (cho chế độ API)

Chế độ **API** phù hợp nếu bạn:
- Muốn OCR nhanh
- Không muốn tải model nặng về máy
- Chấp nhận gửi ảnh lên API

---

## 3.1. Tạo tài khoản SiliconFlow

- Truy cập website SiliconFlow
- Đăng ký / đăng nhập bằng email hoặc phương thức bạn dùng
- Vào **Dashboard / Account / Developer**

---

## 3.2. Tạo API Key

Trong dashboard SiliconFlow:

1. Tìm mục **API Keys** (hoặc Developer / Tokens / Keys)
2. Bấm **Create New Key**
3. Copy key (dạng `sk-xxxxxxxx`)

🔐 **Lưu ý bảo mật**
- API key giống như mật khẩu
- Không public lên GitHub
- Không chụp màn hình chia sẻ công khai

---

## 3.3. Điền cấu hình vào `.env`

Mở file `.env` và điền nội dung ví dụ:

DEEPSEEK_API_KEY=sk-xxxxxxxxxxxxxxxxxxxx

DEEPSEEK_BASE_URL=https://api.siliconflow.com/v1

DEEPSEEK_DEFAULT_MODE=api

DEEPSEEK_MODEL_NAME=deepseek-ai/DeepSeek-OCR

OUTPUT_DATASET_JSON=output_dataset.json

FINETUNED_MODEL_DIR=models/fine_tuned_deepseek_ocr


### Giải thích nhanh

- `DEEPSEEK_API_KEY`  
  → API key SiliconFlow của bạn

- `DEEPSEEK_BASE_URL`  
  → Base URL API (mặc định dùng SiliconFlow)

- `DEEPSEEK_DEFAULT_MODE`  
  → Mode mặc định khi mở tool (`api` / `hf` / `ft`)

- `DEEPSEEK_MODEL_NAME`  
  → Tên model HuggingFace (cho chế độ Local HF)

- `OUTPUT_DATASET_JSON`  
  → File dataset OCR do tool tạo

- `FINETUNED_MODEL_DIR`  
  → Folder lưu model sau khi fine-tune

- `DATASET_META_JSON`  
  → File meta để tool “nhớ” trạng thái lần dùng trước

---

# 4️⃣ Tool tạo file ở đâu?

Mặc định, tool **đọc/ghi file ngay cạnh file `.exe`**  
(trừ khi bạn dùng path tuyệt đối trong `.env`).

Các file/folder được tạo:

## 4.1. `output_dataset.json`

Dataset OCR dạng list:

[
{
"image_path": "D:\data\img1.jpg",
"predicted_text": "...",
"correct_text": "..."
}
]


---

## 4.2. `dataset_meta.json`

Lưu thông tin “nhớ”:

- Folder ảnh đã chọn
- Dataset JSON path
- Fine-tuned model path
- Thời gian cập nhật gần nhất

---

## 4.3. `models/fine_tuned_deepseek_ocr/`

- Folder chứa model sau khi training

---

# 5️⃣ Hướng dẫn sử dụng chi tiết

Tool có **2 màn hình chính (2 page)**:

- **OCR thường**
- **Fine-tune (Review Dataset)**

Thanh top có 3 nút:

- OCR thường
- Fine-tune (Review Dataset)
- Training model

---

## 5.1. Chế độ OCR thường (OCR 1 ảnh)

### Mục tiêu
OCR nhanh 1 ảnh và xem kết quả.

### Các bước

1. Bấm **Chọn ảnh…**
2. Chọn file ảnh (`.png .jpg .jpeg .bmp .tif .tiff`)
3. Chọn **Chế độ OCR**:
   - DeepSeek API (SiliconFlow)
   - DeepSeek Hugging Face (Local)
   - Fine-tuned DeepSeek (Local)
4. Bấm **Chạy OCR**
5. Kết quả hiển thị trong khung **DeepSeek-OCR Result**

📌 Ô kết quả **editable** – bạn có thể sửa và copy ra ngoài  
📌 OCR thường **không tự lưu dataset**

### Nên dùng mode nào?

- **API**: nhanh, nhẹ, dễ dùng
- **HF Base**: không tốn API nhưng nặng & chậm
- **Fine-tuned**: tốt nhất nếu đã train cho dữ liệu riêng

---

## 5.2. Chế độ Fine-tune (Review Dataset)

### Mục tiêu
Tạo dataset OCR chuẩn để train model.

---

### (A) Thanh điều khiển trên cùng

- **Chọn thư mục ảnh…**  
  → Chọn folder ảnh (tool quét cả subfolder)

- **OCR mode**  
  → Chọn mode dùng để tạo `predicted_text` (API / HF / Fine-tuned)

- **Quét & OCR ảnh mới**  
  → Chỉ OCR ảnh **chưa có trong dataset**

- **Lưu output_dataset.json**  
  → Ghi toàn bộ dataset ra file

- **Hiển thị tất cả ảnh / Chỉ ảnh mới**

---

### (B) Vùng xem & sửa dữ liệu

**Bên trái**
- Preview ảnh
- Nút điều hướng: ← Trước / Sau →
- Nút **Cập nhật ảnh này**

**Bên phải**
- Text box sửa **Correct Text**
- Meta info (path, độ dài text…)

---

### Workflow chuẩn (khuyên dùng)

**Bước 1 — Chọn folder ảnh**  
→ Bấm *Chọn thư mục ảnh…*

**Bước 2 — Quét & OCR ảnh mới**  
→ Tool chỉ OCR ảnh chưa có trong dataset

**Bước 3 — Review & sửa `correct_text`**  
→ Sửa text cho đúng 100%

**Bước 4 — Lưu dataset**  
→ Dùng **Cập nhật ảnh này** thường xuyên để tránh mất dữ liệu

---

## 5.3. Training model (Fine-tune)

### Điều kiện trước khi train
- `output_dataset.json` đã tồn tại
- Dataset đã được review
- Folder ảnh đã được chọn

### Cách train
- Bấm **Training model**
- Tool chạy `train_finetune.py` với tham số mặc định
- Model được lưu vào:


### Sau khi train
- Quay lại OCR thường
- Chọn **Fine-tuned DeepSeek (Local)**
- OCR ảnh bằng model mới

---

# 6️⃣ Lỗi thường gặp & cách xử lý

## 6.1. Lỗi thiếu `DEEPSEEK_API_KEY`
→ Tạo `.env` và điền key SiliconFlow

## 6.2. HF mode báo thiếu torch / transformers
→ Ưu tiên dùng API mode  
→ Hoặc cài đầy đủ môi trường local

## 6.3. Fine-tuned mode không thấy model
→ Chưa training hoặc sai `FINETUNED_MODEL_DIR`

## 6.4. Training thất bại
→ Máy yếu / thiếu RAM / thiếu GPU  
→ Giảm dataset hoặc chạy CPU

---

## 📌 Ghi chú cuối
- API key **luôn do người dùng tự quản lý**
- Tool **không gửi key đi đâu ngoài SiliconFlow**
- Khuyên dùng API mode nếu bạn không rành ML

---

**Chúc bạn OCR hiệu quả 🚀**
