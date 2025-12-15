DeepSeek OCR Tool (Windows) — DeepSeek API / HF Local / Fine-tuned

Ứng dụng OCR có giao diện (PySide6) hỗ trợ 3 chế độ:

API (SiliconFlow): gửi ảnh lên DeepSeek Vision (model deepseek-ai/deepseek-vl2) để OCR.

HF Base (Local): chạy model HuggingFace deepseek-ai/DeepSeek-OCR tại máy.

Fine-tuned (Local): chạy model đã fine-tune lưu local sau khi training.

Ngoài OCR 1 ảnh, tool còn có chế độ Review Dataset / Fine-tune để:

quét folder ảnh

OCR các ảnh mới (chỉ OCR ảnh chưa có trong dataset)

sửa correct_text

lưu output_dataset.json

bấm Training model để train model fine-tuned và OCR bằng model đó.

1) Tải & chạy tool
1.1. File tải về gồm gì?

Sau khi tải file zip release, bạn giải nén sẽ có tối thiểu:

DeepSeekOCRTool.exe
.env.example
README.md


Không có file .env sẵn. Người dùng tự tạo .env và tự nhập API key của mình.

1.2. Chạy tool

Double-click DeepSeekOCRTool.exe

Nếu Windows cảnh báo SmartScreen: chọn More info → Run anyway (tuỳ máy)

2) Cấu hình bắt buộc trước khi dùng

Tool đọc cấu hình từ file .env (nằm cùng thư mục với DeepSeekOCRTool.exe).

2.1. Tạo file .env

Copy file .env.example

Đổi tên thành .env

3) Hướng dẫn lấy API Key từ SiliconFlow (cho chế độ API)

Chế độ API phù hợp nếu bạn muốn OCR nhanh và không muốn tải model nặng về máy.

3.1. Tạo tài khoản SiliconFlow

Truy cập SiliconFlow và đăng ký / đăng nhập (bằng email hoặc phương thức bạn dùng).

Vào trang quản lý tài khoản.

3.2. Tạo API Key

Trong dashboard của SiliconFlow:

Tìm mục API Keys (hoặc mục tương đương: Developer / Tokens / Keys).

Bấm Create New Key

Copy key (dạng sk-...)

Lưu ý bảo mật: API key giống như mật khẩu. Không đăng lên GitHub, không chụp màn hình public.

3.3. Điền vào .env

Mở file .env và điền:

DEEPSEEK_API_KEY=sk-xxxxxxxxxxxxxxxxxxxx
DEEPSEEK_BASE_URL=https://api.siliconflow.com/v1
DEEPSEEK_DEFAULT_MODE=api
DEEPSEEK_MODEL_NAME=deepseek-ai/DeepSeek-OCR
OUTPUT_DATASET_JSON=output_dataset.json
FINETUNED_MODEL_DIR=models/fine_tuned_deepseek_ocr
DATASET_META_JSON=dataset_meta.json


Giải thích nhanh:

DEEPSEEK_API_KEY: key SiliconFlow của bạn

DEEPSEEK_BASE_URL: base URL API (mặc định tool dùng SiliconFlow)

DEEPSEEK_DEFAULT_MODE: mode mặc định khi mở tool (api / hf / ft)

DEEPSEEK_MODEL_NAME: tên model HF (dùng cho chế độ local HF)

OUTPUT_DATASET_JSON: file dataset mà tool tạo (cạnh exe)

FINETUNED_MODEL_DIR: folder model sau training

DATASET_META_JSON: file meta để nhớ lần gần nhất bạn chọn folder nào

4) Tool tạo file ở đâu?

Tool luôn đọc/ghi cạnh file exe (trừ khi bạn cấu hình path tuyệt đối trong .env).

Khi chạy, tool sẽ tạo/ghi các file sau ngay trong thư mục chứa DeepSeekOCRTool.exe:

output_dataset.json
Dataset OCR dạng list:

[
  {
    "image_path": "D:\\data\\img1.jpg",
    "predicted_text": "....",
    "correct_text": "...."
  }
]


dataset_meta.json
Lưu thông tin “nhớ”:

folder ảnh bạn đã chọn

dataset_json path

finetuned_model_dir path

thời gian update gần nhất

models/fine_tuned_deepseek_ocr/
Folder chứa model fine-tuned (sau khi training)

5) Hướng dẫn sử dụng chi tiết theo từng chế độ

Tool có 2 màn hình chính (2 “page”):

Chế độ OCR thường

Chế độ Fine-tune (Review Dataset)

Trên thanh top có 3 nút:

Chế độ OCR thường

Chế độ Fine-tune (Review Dataset)

Training model

5.1) Chế độ OCR thường (OCR 1 ảnh)
Mục tiêu

OCR nhanh 1 file ảnh và xem kết quả.

Các bước chi tiết

Bấm Chọn ảnh…

Chọn ảnh (.png .jpg .jpeg .bmp .tif .tiff)

Chọn Chế độ OCR ở dropdown:

DeepSeek API (SiliconFlow) → gửi ảnh lên API

DeepSeek Hugging Face (Local) → chạy model local deepseek-ai/DeepSeek-OCR

Fine-tuned DeepSeek (Local) → chạy model fine-tuned đã train

Bấm Chạy OCR

Kết quả hiện ở khung DeepSeek-OCR Result

Kết quả có thể chỉnh sửa

Ô kết quả là editable, bạn có thể sửa text tại đây để copy ra ngoài (không tự lưu dataset trong OCR thường).

Nên dùng mode nào?

API: nhanh, không phải tải model, dễ dùng (cần key)

HF Base: không tốn API nhưng rất nặng và có thể chậm

Fine-tuned: nếu bạn đã review dataset và training xong để phù hợp dữ liệu của bạn

5.2) Chế độ Fine-tune (Review Dataset)
Mục tiêu

Tạo dataset OCR + sửa nhãn đúng để chuẩn bị training.

Các thành phần UI chính
(A) Thanh điều khiển trên cùng

Chọn thư mục ảnh…
Chọn folder chứa ảnh. Tool sẽ quét đệ quy (cả subfolder).

OCR mode: dropdown chọn mode OCR dùng để tạo predicted_text:

API / HF / Fine-tuned

Quét & OCR ảnh mới
Chỉ OCR những ảnh chưa tồn tại trong output_dataset.json

Lưu output_dataset.json
Ghi toàn bộ dataset ra file JSON

Hiển thị tất cả ảnh / Chỉ hiển thị ảnh mới

“Ảnh mới” = ảnh chưa có entry trước đó

(B) Vùng xem & sửa dữ liệu

Bên trái: preview ảnh hiện tại + nút điều hướng:

← Trước

Sau →

Cập nhật ảnh này (chỉ lưu entry của ảnh hiện tại)

Bên phải:

text box để sửa Correct Text

meta info (đường dẫn ảnh, độ dài predicted/correct…)

Workflow chuẩn (khuyên dùng)
Bước 1 — Chọn folder ảnh

Bấm Chọn thư mục ảnh…

Chọn folder chứa ảnh cần OCR.

Tool sẽ lưu folder này vào dataset_meta.json để nhớ.

Bước 2 — Quét & OCR ảnh mới

Chọn OCR mode phù hợp:

API nếu bạn muốn OCR nhanh

HF nếu muốn chạy local

Bấm Quét & OCR ảnh mới

Tool sẽ:

đọc output_dataset.json nếu đã có

quét tất cả ảnh trong folder

chỉ OCR ảnh chưa có trong dataset

tạo entry mới:

predicted_text: text OCR

correct_text: để trống (bạn sửa sau)

Bước 3 — Review & sửa correct_text

Sau khi OCR xong:

Tool sẽ load ảnh theo thứ tự

Text hiển thị:

nếu correct_text có → hiển thị correct_text

nếu correct_text trống → hiển thị predicted_text

Bạn sửa text thành đúng 100% (đây là nhãn training).

Bước 4 — Lưu dataset

Có 2 cách:

Cập nhật ảnh này: lưu nhanh 1 ảnh (khuyên dùng thường xuyên)

Lưu output_dataset.json: lưu toàn bộ dataset

Khuyên dùng: review đến đâu bấm “Cập nhật ảnh này” đến đó để tránh mất dữ liệu.

5.3) Training model (Fine-tune model)
Mục tiêu

Train model từ dataset và lưu vào folder fine-tuned để dùng mode Fine-tuned.

Điều kiện trước khi training

output_dataset.json phải tồn tại (bạn đã OCR & lưu dataset)

Bạn đã chọn folder ảnh ở chế độ Fine-tune (để dataset_meta.json có train_folder hợp lệ)

Cách chạy training

Bấm nút Training model

Tool chạy script train_finetune.py với tham số mặc định (epochs=1, …)

Nếu training thành công, model được lưu vào:

models/fine_tuned_deepseek_ocr

Sau khi train xong dùng thế nào?

Quay lại Chế độ OCR thường

Chọn mode Fine-tuned DeepSeek (Local)

OCR ảnh bằng model mới

6) Lỗi thường gặp & cách xử lý
6.1. Lỗi “Thiếu DEEPSEEK_API_KEY”

Nguyên nhân:

Chưa tạo .env

Hoặc .env không có DEEPSEEK_API_KEY

Cách xử lý:

Tạo .env từ .env.example

Dán key SiliconFlow vào DEEPSEEK_API_KEY

6.2. Chọn HF nhưng báo thiếu torch/transformers/Pillow

Nguyên nhân:

Tool build/pack thiếu thư viện hoặc runtime thiếu

Giải pháp:

Nếu bạn là người build: đảm bảo torch, transformers, Pillow có trong môi trường build.

Nếu bạn là người dùng: ưu tiên dùng API mode.

6.3. Fine-tuned mode báo không thấy model

Nguyên nhân:

Chưa training xong

Hoặc folder models/fine_tuned_deepseek_ocr chưa tồn tại

Cách xử lý:

Làm workflow Review Dataset → Training model trước

Hoặc kiểm tra FINETUNED_MODEL_DIR trong .env

6.4. Training không chạy / thất bại

Nguyên nhân phổ biến:

Máy không có Python đầy đủ môi trường training

Thiếu GPU/driver/VRAM hoặc thiếu RAM

Cách xử lý:

Cài Python + pip install requirements

Hoặc giảm dataset / chạy --use_cpu nếu bạn tự chạy script
