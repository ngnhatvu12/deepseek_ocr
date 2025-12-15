from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Iterator, Any, Dict, List

# Cập nhật import run_deepseek_ocr (thêm mode)
from ocr_deepseek import run_deepseek_ocr, DeepSeekConfigError

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}

# Định nghĩa kiểu dữ liệu cho một entry trong dataset
DatasetEntry = Dict[str, str]

def iter_images(folder: Path) -> Iterator[Path]:
    """Iterate over all image files recursively."""
    for p in sorted(folder.rglob("*")):
        if p.suffix.lower() in IMAGE_EXTS:
            yield p

def load_existing_dataset(output_json: Path) -> Dict[str, DatasetEntry]:
    """
    Load existing dataset from JSON file into a dictionary keyed by image_path.
    Nếu file không tồn tại hoặc lỗi, trả về dict rỗng.
    """
    if not output_json.exists():
        return {}
    
    try:
        print(f"Đang đọc dataset cũ từ: {output_json}")
        with output_json.open("r", encoding="utf-8") as f:
            data: List[DatasetEntry] = json.load(f)
            # Chuyển List thành Dict với image_path làm key
            return {entry["image_path"]: entry for entry in data}
    except Exception as e:
        print(f"  [Cảnh báo] Không load được file JSON cũ ({output_json}): {e}")
        return {}


def main() -> None:
    if len(sys.argv) < 4:
        print("Cách dùng:")
        print("  python build_training_dataset.py <folder_ảnh> <output_json> <mode_ocr>")
        print("    <mode_ocr>: 'api' (DeepSeek API) hoặc 'hf' (DeepSeek Local/HF)")
        sys.exit(1)

    images_folder = Path(sys.argv[1])
    output_json = Path(sys.argv[2])
    ocr_mode = sys.argv[3].lower()

    if ocr_mode not in ('api', 'hf'):
        print(f"Chế độ OCR '{ocr_mode}' không hợp lệ. Chỉ chấp nhận 'api' hoặc 'hf'.")
        sys.exit(1)

    if not images_folder.is_dir():
        print(f"Folder không tồn tại: {images_folder}")
        sys.exit(1)
    
    # 1. Load dataset cũ
    # dataset_map: key là image_path (str), value là DatasetEntry
    dataset_map: Dict[str, DatasetEntry] = load_existing_dataset(output_json)
    
    new_ocr_count = 0
    total_images_count = 0

    print(f"Đang quét ảnh trong folder: {images_folder}")

    for img_path in iter_images(images_folder):
        total_images_count += 1
        img_path_str = str(img_path)
        
        # Kiểm tra xem ảnh này đã có trong dataset chưa
        if img_path_str in dataset_map:
            print(f"  [Đã có] Bỏ qua: {img_path}")
            continue # Bỏ qua ảnh đã OCR

        # 2. OCR ảnh mới
        print(f"  [OCR Mới]: {img_path}")
        new_ocr_count += 1
        
        try:
            # GỌI OCR VỚI MODE ĐÃ CHỌN
            text = run_deepseek_ocr(img_path_str, mode=ocr_mode) or ""
        except DeepSeekConfigError as e:
            print(f"  [Lỗi config DeepSeek-OCR] {e}")
            text = ""
        except Exception as e:
            print(f"  [Lỗi DeepSeek-OCR] {e}")
            text = ""

        # Thêm entry mới vào map
        dataset_map[img_path_str] = {
            "image_path": img_path_str,
            "predicted_text": text,
            "correct_text": "",  # Bạn sẽ điền sau
        }

    # 3. Ghi lại toàn bộ dataset (bao gồm cũ và mới)
    
    # Sắp xếp lại theo path để file JSON dễ đọc
    sorted_dataset = sorted(dataset_map.values(), key=lambda x: x["image_path"])

    # Ghi ra JSON
    output_json.parent.mkdir(parents=True, exist_ok=True)
    with output_json.open("w", encoding="utf-8") as f:
        # Sử dụng indent=2 để dễ đọc
        json.dump(sorted_dataset, f, ensure_ascii=False, indent=2)

    print(f"\n--- Tóm tắt ---")
    print(f"Tổng số ảnh được quét: {total_images_count}")
    print(f"Số ảnh được OCR mới: {new_ocr_count}")
    print(f"Tổng số entries trong dataset: {len(dataset_map)}")
    print(f"Đã ghi/cập nhật dataset vào: {output_json}")
    print("Các ảnh cũ đã được giữ nguyên.")
    print("Bây giờ bạn có thể chỉnh sửa cột 'correct_text' trong file JSON này.")


if __name__ == "__main__":
    # Cần thêm config vào sys.path để import config.py
    sys.path.append(str(Path(__file__).parent)) 
    main()