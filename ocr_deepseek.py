from __future__ import annotations
import base64
import sys
from typing import Optional
from pathlib import Path
# Thêm thư viện Hugging Face/Local
try:
    from PIL import Image
    from transformers import AutoProcessor, AutoModel
    import torch
    
    _HF_MODEL_LOADED = True
except ImportError:
    print("WARNING: Thư viện PyTorch, Transformers, hoặc PIL chưa được cài đặt.")
    print("Cài đặt: pip install torch transformers Pillow")
    _HF_MODEL_LOADED = False

from openai import OpenAI
from config import (
    DEEPSEEK_API_KEY,
    DEEPSEEK_BASE_URL,
    DEEPSEEK_MODEL_NAME,
    FINETUNED_MODEL_DIR,
)

_api_client: Optional[OpenAI] = None
_hf_processor = None
_hf_model = None

class DeepSeekConfigError(RuntimeError):
    pass

# --- API Mode Setup ---

def get_deepseek_api_client() -> OpenAI:
    global _api_client
    
    if not DEEPSEEK_API_KEY:
        raise DeepSeekConfigError(
            "Thiếu DEEPSEEK_API_KEY. Hãy tạo file .env và set DEEPSEEK_API_KEY."
        )
    
    if _api_client is None:
        base_url = DEEPSEEK_BASE_URL or "https://api.siliconflow.com/v1"
        print("DEBUG base_url (API) =", base_url)
        print("DEBUG key_len (API) =", len(DEEPSEEK_API_KEY))
        
        _api_client = OpenAI(
            api_key=DEEPSEEK_API_KEY,
            base_url=base_url,
        )
    
    return _api_client

# Model vision API
DEEPSEEK_VISION_MODEL_API = "deepseek-ai/deepseek-vl2" # Giữ nguyên tên model API

def _image_to_base64(image_path: str) -> str:
    with open(image_path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")

# --- Hugging Face Mode Setup ---

def get_deepseek_hf_model():
    global _hf_processor, _hf_model
    
    if not _HF_MODEL_LOADED:
        raise DeepSeekConfigError(
            "Thiếu thư viện cần thiết (torch, transformers, Pillow) để chạy chế độ HuggingFace."
        )
    
    if not DEEPSEEK_MODEL_NAME:
        raise DeepSeekConfigError(
            "Thiếu DEEPSEEK_MODEL_NAME trong .env cho chế độ HuggingFace."
        )

    if _hf_model is None:
        model_name = DEEPSEEK_MODEL_NAME
        print(f"Đang tải DeepSeek-OCR từ HuggingFace: {model_name}...")
        
        try:
            # Tải Processor và Model
            _hf_processor = AutoProcessor.from_pretrained(model_name)
            _hf_model = AutoModel.from_pretrained(model_name, trust_remote_code=True, torch_dtype=torch.bfloat16)
            
            # Đẩy lên GPU nếu có
            if torch.cuda.is_available():
                _hf_model = _hf_model.to("cuda")
                print("Đã tải mô hình lên GPU.")
            else:
                print("Đang chạy mô hình trên CPU.")
                
        except Exception as e:
            print(f"Lỗi khi tải mô hình Hugging Face: {e}", file=sys.stderr)
            raise DeepSeekConfigError(f"Lỗi tải mô hình HuggingFace: {e}")
            
    return _hf_processor, _hf_model

def run_deepseek_hf(image_path: str, prompt: Optional[str] = None) -> str:
    """
    Chạy DeepSeek-OCR local từ Hugging Face.
    """
    processor, model = get_deepseek_hf_model()
    
    user_prompt = (
        prompt or "Hãy trích xuất toàn bộ nội dung chữ trong ảnh và trả về dạng plain text."
    )
    
    image = Image.open(image_path).convert("RGB")
    
    # Tạo input cho mô hình
    inputs = processor(images=image, text=user_prompt, return_tensors="pt")
    
    # Đẩy lên GPU nếu có
    if torch.cuda.is_available():
        inputs = {k: v.to("cuda") for k, v in inputs.items()}
        
    # Tạo text
    generate_ids = model.generate(**inputs, max_new_tokens=1024)
    
    # Giải mã output (bỏ qua input prompt tokens)
    output = processor.batch_decode(
        generate_ids[:, inputs['input_ids'].shape[1]:], 
        skip_special_tokens=True, 
        clean_up_tokenization_spaces=False
    )[0]
    
    return output.strip()


# --- Main OCR Function ---

def run_deepseek_ocr(image_path: str, mode: str, prompt: Optional[str] = None, ft_model_dir: Optional[str] = None) -> str:
    """
    Gửi ảnh lên DeepSeek-OCR (API hoặc Hugging Face) để trích xuất text.
    - mode: 'api' hoặc 'hf'
    """
    if mode == 'api':
        client = get_deepseek_api_client()
        img_b64 = _image_to_base64(image_path)
        
        user_prompt = (
            prompt or "Hãy trích xuất toàn bộ nội dung chữ trong ảnh và trả về dạng plain text."
        )
        
        response = client.chat.completions.create(
            model=DEEPSEEK_VISION_MODEL_API,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:image/png;base64,{img_b64}",
                                "detail": "high",
                            },
                        },
                        {
                            "type": "text",
                            "text": user_prompt,
                        },
                    ],
                }
            ],
            temperature=0,
        )
        
        return response.choices[0].message.content or ""
    
    elif mode == 'hf':
        return run_deepseek_hf(image_path, prompt)
    elif mode == "ft":
        return run_deepseek_ft(image_path, prompt, model_dir=ft_model_dir)
    else:
        raise ValueError(f"Chế độ '{mode}' không hợp lệ. Chỉ chấp nhận 'api' hoặc 'hf'.")
    

_ft_processor = None
_ft_model = None

def get_finetuned_model(model_dir: Optional[str] = None):
    """
    Load model đã fine-tune từ local folder (FINETUNED_MODEL_DIR).
    Folder này cần có config/tokenizer/processor weights tương thích với AutoProcessor/AutoModel.
    """
    global _ft_processor, _ft_model

    if not _HF_MODEL_LOADED:
        raise DeepSeekConfigError(
            "Thiếu thư viện (torch, transformers, Pillow) để chạy model fine-tuned."
        )

    model_path = Path(model_dir or FINETUNED_MODEL_DIR).resolve()
    if not model_path.exists():
        raise DeepSeekConfigError(
            f"Không tìm thấy model fine-tuned tại: {model_path}\n"
            "Hãy bấm nút 'Training model' để train và tạo model trước."
        )

    if _ft_model is None:
        print(f"Đang tải Fine-tuned model từ: {model_path}")
        try:
            _ft_processor = AutoProcessor.from_pretrained(str(model_path))
            _ft_model = AutoModel.from_pretrained(
                str(model_path),
                trust_remote_code=True,
                torch_dtype=torch.bfloat16
            )
            if torch.cuda.is_available():
                _ft_model = _ft_model.to("cuda")
                print("Đã tải fine-tuned model lên GPU.")
            else:
                print("Đang chạy fine-tuned model trên CPU.")
        except Exception as e:
            print(f"Lỗi khi tải fine-tuned model: {e}", file=sys.stderr)
            raise DeepSeekConfigError(f"Lỗi tải fine-tuned model: {e}")

    return _ft_processor, _ft_model


def run_deepseek_ft(image_path: str, prompt: Optional[str] = None, model_dir: Optional[str] = None) -> str:
    processor, model = get_finetuned_model(model_dir)

    user_prompt = prompt or "Hãy trích xuất toàn bộ nội dung chữ trong ảnh và trả về dạng plain text."
    image = Image.open(image_path).convert("RGB")

    inputs = processor(images=image, text=user_prompt, return_tensors="pt")
    if torch.cuda.is_available():
        inputs = {k: v.to("cuda") for k, v in inputs.items()}

    generate_ids = model.generate(**inputs, max_new_tokens=1024)
    output = processor.batch_decode(
        generate_ids[:, inputs["input_ids"].shape[1]:],
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False
    )[0]
    return output.strip()
