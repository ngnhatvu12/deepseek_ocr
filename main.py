from __future__ import annotations
import subprocess
from datetime import datetime
from config import FINETUNED_MODEL_DIR, DATASET_META_JSON
import json
import sys
import traceback
from pathlib import Path
from typing import Optional, Dict, List

from PySide6.QtCore import Qt
from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
    QFileDialog,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QPlainTextEdit,
    QSizePolicy,
    QSplitter,
    QVBoxLayout,
    QWidget,
    QStackedWidget,
)

from ocr_deepseek import run_deepseek_ocr, DeepSeekConfigError

from config import DEEPSEEK_DEFAULT_MODE
try:
    from config import OUTPUT_DATASET_JSON
except ImportError:
    OUTPUT_DATASET_JSON = "output_dataset.json"

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


# =========================================================
# Helpers: app dir + dataset path (cạnh exe)
# =========================================================
def get_app_dir() -> Path:
    """
    Trả về thư mục chứa app:
    - Khi chạy .exe (PyInstaller): thư mục chứa file .exe
    - Khi chạy python: thư mục chứa main.py
    """
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent


def resolve_dataset_json_path(filename_or_path: str) -> Path:
    """
    Nếu OUTPUT_DATASET_JSON là path tuyệt đối => dùng luôn.
    Nếu chỉ là tên file => đặt cạnh exe/main.py.
    """
    p = Path(filename_or_path)
    if p.is_absolute():
        return p
    return get_app_dir() / p

def resolve_app_path(filename_or_path: str) -> Path:
    p = Path(filename_or_path)
    if p.is_absolute():
        return p
    return get_app_dir() / p

def load_meta(meta_path: Path) -> Dict[str, str]:
    if not meta_path.exists():
        return {}
    try:
        with meta_path.open("r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}

def save_meta(meta_path: Path, meta: Dict[str, str]) -> None:
    meta_path.parent.mkdir(parents=True, exist_ok=True)
    with meta_path.open("w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

# =========================================================
# Dataset & file utilities
# =========================================================
def iter_images(folder: Path) -> List[Path]:
    return [p for p in sorted(folder.rglob("*")) if p.suffix.lower() in IMAGE_EXTS]


def load_dataset_map(json_path: Path) -> Dict[str, Dict[str, str]]:
    if not json_path.exists():
        return {}
    try:
        with json_path.open("r", encoding="utf-8") as f:
            data = json.load(f)
        out: Dict[str, Dict[str, str]] = {}
        for e in data:
            if isinstance(e, dict) and "image_path" in e:
                out[str(e["image_path"])] = e
        return out
    except Exception:
        return {}


def save_dataset_map(json_path: Path, dataset_map: Dict[str, Dict[str, str]]) -> None:
    json_path.parent.mkdir(parents=True, exist_ok=True)
    sorted_dataset = sorted(dataset_map.values(), key=lambda x: x.get("image_path", ""))
    with json_path.open("w", encoding="utf-8") as f:
        json.dump(sorted_dataset, f, ensure_ascii=False, indent=2)


# =========================================================
# Main Window
# =========================================================
class MainWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()

        self.setWindowTitle("OCR Tool - DeepSeek-OCR")
        self.resize(1200, 700)
        self.meta_json_path: Path = resolve_app_path(DATASET_META_JSON)
        self.finetuned_model_dir: Path = resolve_app_path(FINETUNED_MODEL_DIR)
        self.image_path: Optional[Path] = None

        # app dir + dataset path cạnh exe/main.py
        self.app_dir: Path = get_app_dir()
        self.dataset_json_path: Path = resolve_dataset_json_path(OUTPUT_DATASET_JSON)

        # ====== STACK: OCR page + TRAIN page ======
        self.stack = QStackedWidget()
        self.page_ocr = QWidget()
        self.page_train = QWidget()
        self.stack.addWidget(self.page_ocr)
        self.stack.addWidget(self.page_train)

        root = QWidget()
        root_layout = QVBoxLayout(root)

        # ====== TOP BAR: switch mode ======
        topbar = QHBoxLayout()
        self.btn_go_ocr = QPushButton("Chế độ OCR thường")
        self.btn_go_train = QPushButton("Chế độ Fine-tune (Review Dataset)")
        self.btn_train_model = QPushButton("Training model")
        topbar.addWidget(self.btn_go_ocr)
        topbar.addWidget(self.btn_go_train)
        topbar.addStretch()
        topbar.addWidget(self.btn_train_model)

        self.btn_go_ocr.clicked.connect(lambda: self.stack.setCurrentWidget(self.page_ocr))
        self.btn_go_train.clicked.connect(lambda: self.stack.setCurrentWidget(self.page_train))  
        self.btn_train_model.clicked.connect(self.on_train_model_clicked)

        root_layout.addLayout(topbar)
        root_layout.addWidget(self.stack)
        self.setCentralWidget(root)

        # build pages
        self._build_ocr_page()
        self._build_train_page()

    # =========================================================
    # PAGE 1: OCR thường
    # =========================================================
    def _build_ocr_page(self) -> None:
        main_layout = QVBoxLayout(self.page_ocr)

        controls_layout = QHBoxLayout()
        self.btn_select_image = QPushButton("Chọn ảnh…")

        self.mode_selector = QComboBox()
        self.mode_selector.addItem("DeepSeek API (SiliconFlow)", "api")
        self.mode_selector.addItem("DeepSeek Hugging Face (Local)", "hf")
        self.mode_selector.addItem("Fine-tuned DeepSeek (Local)", "ft")

        default_mode_index = self.mode_selector.findData(DEEPSEEK_DEFAULT_MODE)
        if default_mode_index != -1:
            self.mode_selector.setCurrentIndex(default_mode_index)

        self.mode_selector.currentIndexChanged.connect(self.update_ocr_button_text)

        self.btn_run_ocr = QPushButton("Chạy OCR (DeepSeek API)")
        self.update_ocr_button_text()
        self.btn_run_ocr.setEnabled(False)

        controls_layout.addWidget(self.btn_select_image)
        controls_layout.addWidget(QLabel("Chế độ OCR:"))
        controls_layout.addWidget(self.mode_selector)
        controls_layout.addWidget(self.btn_run_ocr)
        controls_layout.addStretch()

        splitter = QSplitter(Qt.Horizontal)

        left_widget = QWidget()
        left_layout = QVBoxLayout(left_widget)
        self.image_label = QLabel("Chưa có ảnh")
        self.image_label.setAlignment(Qt.AlignCenter)
        self.image_label.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.image_label.setStyleSheet(
            "QLabel { background-color: #222; color: #bbb; border: 1px solid #444; }"
        )
        left_layout.addWidget(self.image_label)
        splitter.addWidget(left_widget)

        right_widget = QWidget()
        right_layout = QVBoxLayout(right_widget)
        ocr_group = QGroupBox("DeepSeek-OCR Result")
        ocr_layout = QVBoxLayout(ocr_group)
        self.ocr_text = QPlainTextEdit()
        self.ocr_text.setReadOnly(False)
        ocr_layout.addWidget(self.ocr_text)
        right_layout.addWidget(ocr_group)
        splitter.addWidget(right_widget)
        splitter.setSizes([500, 700])

        main_layout.addLayout(controls_layout)
        main_layout.addWidget(splitter)

        self.btn_select_image.clicked.connect(self.on_select_image)
        self.btn_run_ocr.clicked.connect(self.on_run_ocr)

    def update_ocr_button_text(self):
        m = self.mode_selector.currentData()
        if m == "api":
            self.btn_run_ocr.setText("Chạy OCR (API)")
        elif m == "hf":
            self.btn_run_ocr.setText("Chạy OCR (HF Base)")
        else:
            self.btn_run_ocr.setText("Chạy OCR (Fine-tuned)")

    def on_select_image(self) -> None:
        dialog = QFileDialog(self)
        dialog.setNameFilter("Image files (*.png *.jpg *.jpeg *.bmp *.tif *.tiff)")
        dialog.setFileMode(QFileDialog.ExistingFile)

        if dialog.exec() == QFileDialog.Accepted:
            selected_files = dialog.selectedFiles()
            if selected_files:
                self.image_path = Path(selected_files[0])
                self.load_image_preview(self.image_label, self.image_path)
                self.btn_run_ocr.setEnabled(True)
                self.ocr_text.clear()

    def load_image_preview(self, label: QLabel, path: Optional[Path]) -> None:
        if not path:
            label.setText("Chưa có ảnh")
            label.setPixmap(QPixmap())
            return
        pixmap = QPixmap(str(path))
        if pixmap.isNull():
            label.setText("Không load được ảnh")
            label.setPixmap(QPixmap())
            return
        scaled = pixmap.scaled(label.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation)
        label.setPixmap(scaled)

    def resizeEvent(self, event) -> None:  # type: ignore[override]
        super().resizeEvent(event)
        if self.image_path:
            self.load_image_preview(self.image_label, self.image_path)
        if hasattr(self, "train_current_image_label") and getattr(self, "train_current_image_path", None):
            self.load_image_preview(self.train_current_image_label, self.train_current_image_path)

    def on_run_ocr(self) -> None:
        if not self.image_path:
            QMessageBox.warning(self, "Thông báo", "Hãy chọn một bức ảnh trước.")
            return

        current_mode = self.mode_selector.currentData()
        mode_display_name = self.mode_selector.currentText()
        self.ocr_text.clear()

        self.setEnabled(False)
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            self.ocr_text.appendPlainText(f"Đang gọi DeepSeek-OCR ({mode_display_name})...\n")
            try:
                deepseek_result = run_deepseek_ocr(
                    str(self.image_path),
                    mode=current_mode,
                    ft_model_dir=str(self.finetuned_model_dir),
                )
                self.ocr_text.appendPlainText(deepseek_result or "[Không có text được nhận dạng]")
            except DeepSeekConfigError as e:
                self.ocr_text.appendPlainText(
                    f"[Lỗi config DeepSeek-OCR ({mode_display_name})]\n{e}\n"
                    "Hãy kiểm tra DEEPSEEK_API_KEY / DEEPSEEK_BASE_URL (API) hoặc DEEPSEEK_MODEL_NAME (HF) trong file .env."
                )
            except Exception as e:
                self.ocr_text.appendPlainText(f"[Lỗi DeepSeek-OCR]\n{e}\n{traceback.format_exc()}")
        finally:
            QApplication.restoreOverrideCursor()
            self.setEnabled(True)

    # =========================================================
    # PAGE 2: TRAIN / REVIEW DATASET
    # =========================================================
    def _build_train_page(self) -> None:
        layout = QVBoxLayout(self.page_train)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(8)

        # ===== Top controls =====
        ctrl_row = QHBoxLayout()
        ctrl_row.setSpacing(8)

        # chọn mode OCR riêng cho training
        self.train_mode_selector = QComboBox()
        self.train_mode_selector.addItem("DeepSeek API (SiliconFlow)", "api")
        self.train_mode_selector.addItem("DeepSeek Hugging Face (Local)", "hf")
        self.train_mode_selector.addItem("Fine-tuned DeepSeek (Local)", "ft")

        default_mode_index = self.train_mode_selector.findData(DEEPSEEK_DEFAULT_MODE)
        if default_mode_index != -1:
            self.train_mode_selector.setCurrentIndex(default_mode_index)

        # chọn folder bất kỳ
        self.btn_train_choose_folder = QPushButton("Chọn thư mục ảnh…")
        self.train_folder_label = QLabel("Chưa chọn thư mục")
        self.train_folder_label.setStyleSheet("color:#666;")
        self.train_folder_label.setMinimumWidth(260)

        self.btn_train_scan = QPushButton("Quét & OCR ảnh mới")
        self.btn_train_scan.setEnabled(False)

        self.btn_train_save = QPushButton("Lưu output_dataset.json")
        self.btn_train_save.setEnabled(False)

        self.train_status = QLabel("Chưa chạy.")
        self.train_status.setStyleSheet("color: #666;")
        self.train_status.setAlignment(Qt.AlignRight | Qt.AlignVCenter)

        self.view_filter = QComboBox()
        self.view_filter.addItem("Hiển thị tất cả ảnh", "all")
        self.view_filter.addItem("Chỉ hiển thị ảnh mới", "new")
        self.view_filter.setEnabled(False)

        ctrl_row.addWidget(self.btn_train_choose_folder)
        ctrl_row.addWidget(self.train_folder_label)
        ctrl_row.addWidget(QLabel("OCR mode:"))
        ctrl_row.addWidget(self.train_mode_selector)
        ctrl_row.addWidget(self.btn_train_scan)
        ctrl_row.addWidget(self.btn_train_save)
        ctrl_row.addWidget(self.view_filter)
        ctrl_row.addStretch(1)
        ctrl_row.addWidget(self.train_status)

        # ===== Main area =====
        splitter = QSplitter(Qt.Horizontal)
        splitter.setChildrenCollapsible(False)
        splitter.setHandleWidth(6)

        # --- Left: image preview + navigation ---
        left = QWidget()
        left_layout = QVBoxLayout(left)
        left_layout.setContentsMargins(0, 0, 0, 0)
        left_layout.setSpacing(8)

        self.train_current_image_label = QLabel("Chưa có ảnh")
        self.train_current_image_label.setAlignment(Qt.AlignCenter)
        self.train_current_image_label.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.train_current_image_label.setMinimumHeight(360)
        self.train_current_image_label.setStyleSheet(
            "QLabel { background-color: #222; color: #bbb; border: 1px solid #444; }"
        )

        nav = QHBoxLayout()
        nav.setSpacing(8)

        self.btn_prev = QPushButton("← Trước")
        self.btn_next = QPushButton("Sau →")
        self.btn_update_current = QPushButton("Cập nhật ảnh này")
        self.btn_prev.setFixedWidth(110)
        self.btn_next.setFixedWidth(110)
        self.btn_update_current.setFixedWidth(150)
        self.btn_update_current.setEnabled(False)

        self.lbl_index = QLabel("0/0")
        self.lbl_index.setMinimumWidth(60)
        self.lbl_index.setAlignment(Qt.AlignCenter)

        nav.addWidget(self.btn_prev)
        nav.addWidget(self.btn_next)
        nav.addWidget(self.btn_update_current)
        nav.addStretch(1)
        nav.addWidget(self.lbl_index)

        left_layout.addWidget(self.train_current_image_label, 1)
        left_layout.addLayout(nav)

        splitter.addWidget(left)

        # --- Right: text edit + meta ---
        right = QWidget()
        right_layout = QVBoxLayout(right)
        right_layout.setContentsMargins(0, 0, 0, 0)
        right_layout.setSpacing(8)

        group = QGroupBox("Review OCR / Correct Text")
        group_layout = QVBoxLayout(group)
        group_layout.setContentsMargins(10, 10, 10, 10)
        group_layout.setSpacing(8)

        self.train_text = QPlainTextEdit()
        self.train_text.setReadOnly(False)
        self.train_text.setMinimumHeight(360)

        self.train_meta = QLabel("")
        self.train_meta.setStyleSheet("color:#666;")
        self.train_meta.setWordWrap(True)

        group_layout.addWidget(self.train_text, 1)
        group_layout.addWidget(self.train_meta)

        right_layout.addWidget(group, 1)
        splitter.addWidget(right)

        splitter.setStretchFactor(0, 1)
        splitter.setStretchFactor(1, 2)
        splitter.setSizes([520, 760])

        layout.addLayout(ctrl_row)
        layout.addWidget(splitter, 1)

        # ===== Data init =====
        self.train_folder: Optional[Path] = None

        self.train_images: List[Path] = []
        self.train_images_all: List[Path] = []
        self.train_images_new: List[Path] = []
        self.train_index: int = -1

        self.dataset_map: Dict[str, Dict[str, str]] = {}
        self.train_dirty: bool = False

        # signals
        self.btn_train_choose_folder.clicked.connect(self.on_train_choose_folder)
        self.btn_train_scan.clicked.connect(self.on_train_scan_and_ocr)
        self.btn_train_save.clicked.connect(self.on_train_save)
        self.btn_prev.clicked.connect(lambda: self.on_train_navigate(-1))
        self.btn_next.clicked.connect(lambda: self.on_train_navigate(+1))
        self.btn_update_current.clicked.connect(self.on_train_update_current_image)
        self.train_text.textChanged.connect(self.on_train_text_changed)
        self.view_filter.currentIndexChanged.connect(self.on_train_filter_changed)

        self._update_train_nav_state()

    def on_train_choose_folder(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "Chọn thư mục chứa ảnh để OCR")
        if not folder:
            return

        self.train_folder = Path(folder)
        self.train_folder_label.setText(str(self.train_folder))

        self.btn_train_scan.setEnabled(True)
        self.btn_train_save.setEnabled(False)
        self.view_filter.setEnabled(False)

        # reset review state
        self.train_images = []
        self.train_images_all = []
        self.train_images_new = []
        self.train_index = -1
        self.dataset_map = {}
        self.train_dirty = False

        self.train_status.setText("Đã chọn thư mục. Bấm “Quét & OCR ảnh mới” để bắt đầu.")
        self._show_train_item()
        meta = load_meta(self.meta_json_path)
        meta.update({
            "train_folder": str(self.train_folder),
            "dataset_json": str(self.dataset_json_path),
            "finetuned_model_dir": str(self.finetuned_model_dir),
            "updated_at": datetime.now().isoformat(timespec="seconds"),
        })
        save_meta(self.meta_json_path, meta)

    def on_train_scan_and_ocr(self) -> None:
        if not self.train_folder or not self.train_folder.exists():
            QMessageBox.warning(self, "Thiếu dữ liệu", "Hãy chọn thư mục ảnh trước.")
            return

        # dataset json luôn cạnh exe/main.py
        self.dataset_map = load_dataset_map(self.dataset_json_path)

        # list images
        self.train_images_all = iter_images(self.train_folder)
        if not self.train_images_all:
            QMessageBox.information(self, "Thông báo", f"Không có ảnh trong: {self.train_folder}")
            return

        existing_keys = set(self.dataset_map.keys())
        self.train_images_new = [p for p in self.train_images_all if str(p) not in existing_keys]

        self.setEnabled(False)
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            total = len(self.train_images_all)
            new_ocr = 0

            ocr_mode = self.train_mode_selector.currentData() if hasattr(self, "train_mode_selector") else DEEPSEEK_DEFAULT_MODE
            mode_display_name = self.train_mode_selector.currentText() if hasattr(self, "train_mode_selector") else str(ocr_mode)

            for i, img_path in enumerate(self.train_images_all, start=1):
                img_key = str(img_path)

                if img_key in self.dataset_map:
                    self.train_status.setText(f"Đang xử lý {i}/{total} ... (OCR mới: {new_ocr}) | Mode: {mode_display_name}")
                    QApplication.processEvents()
                    continue

                try:
                    text = run_deepseek_ocr(img_key, mode=ocr_mode, ft_model_dir=str(self.finetuned_model_dir),) or ""
                except DeepSeekConfigError as e:
                    text = ""
                    self.train_status.setText(f"[Lỗi config OCR - {mode_display_name}] {e}")
                    QApplication.processEvents()
                except Exception as e:
                    text = ""
                    self.train_status.setText(f"[Lỗi OCR - {mode_display_name}] {e}")
                    QApplication.processEvents()

                self.dataset_map[img_key] = {
                    "image_path": img_key,
                    "predicted_text": text,
                    "correct_text": ""
                }
                new_ocr += 1

                self.train_status.setText(f"Đang xử lý {i}/{total} ... (OCR mới: {new_ocr}) | Mode: {mode_display_name}")
                QApplication.processEvents()

            self.train_status.setText(f"Xong. Tổng ảnh: {total}. OCR mới: {new_ocr}. Dataset: {self.dataset_json_path.name}")
        finally:
            QApplication.restoreOverrideCursor()
            self.setEnabled(True)

        self.btn_train_save.setEnabled(True)
        self.view_filter.setEnabled(True)

        self._apply_train_filter(reset_index=True)

    def _current_train_entry(self) -> Optional[Dict[str, str]]:
        if self.train_index < 0 or self.train_index >= len(self.train_images):
            return None
        p = self.train_images[self.train_index]
        return self.dataset_map.get(str(p))
    
    def on_train_model_clicked(self) -> None:
        meta = load_meta(self.meta_json_path)

        dataset_path = Path(meta.get("dataset_json", str(self.dataset_json_path))).resolve()
        train_folder = meta.get("train_folder", "")
        out_dir = Path(meta.get("finetuned_model_dir", str(self.finetuned_model_dir))).resolve()

        if not dataset_path.exists():
            QMessageBox.warning(self, "Thiếu dataset",
                f"Không thấy dataset:\n{dataset_path}\nHãy Fine-tune OCR và Lưu dataset trước.")
            return

        if not train_folder or not Path(train_folder).exists():
            QMessageBox.warning(self, "Thiếu thư mục ảnh",
                "Chưa có train_folder hợp lệ trong meta.\nHãy vào Fine-tune và chọn folder ảnh.")
            return

        script_path = (get_app_dir() / "train_finetune.py").resolve()
        if not script_path.exists():
            QMessageBox.critical(self, "Thiếu file train_finetune.py", str(script_path))
            return

        self.setEnabled(False)
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            self.train_status.setText("Đang training model... (xem console/log)")
            QApplication.processEvents()

            cmd = [
                sys.executable, str(script_path),
                "--dataset", str(dataset_path),
                "--output_dir", str(out_dir),
                "--base_model", "deepseek-ai/DeepSeek-OCR",
                "--epochs", "1",
                "--batch_size", "1",
                "--grad_accum", "8",
                "--lr", "2e-5",
                "--max_length", "512",
            ]
            result = subprocess.run(cmd, capture_output=True, text=True)

            if result.returncode != 0:
                QMessageBox.critical(self, "Training thất bại",
                    f"stdout:\n{result.stdout}\n\nstderr:\n{result.stderr}")
                self.train_status.setText("Training thất bại.")
                return

            self.train_status.setText(f"Training xong. Model lưu tại: {out_dir}")
            QMessageBox.information(self, "OK", f"Training xong.\nModel lưu tại:\n{out_dir}")

        finally:
            QApplication.restoreOverrideCursor()
            self.setEnabled(True)

    def _show_train_item(self) -> None:
        if not self.train_images:
            self.train_current_image_path = None
            self.train_current_image_label.setText("Chưa có ảnh")
            self.train_text.blockSignals(True)
            self.train_text.setPlainText("")
            self.train_text.blockSignals(False)
            self.lbl_index.setText("0/0")
            self.train_meta.setText("")
            self._update_train_nav_state()
            return

        p = self.train_images[self.train_index]
        self.train_current_image_path = p
        self.load_image_preview(self.train_current_image_label, p)

        entry = self.dataset_map.get(str(p), {"image_path": str(p), "predicted_text": "", "correct_text": ""})
        predicted = entry.get("predicted_text", "")
        correct = entry.get("correct_text", "")
        shown = correct if correct.strip() else predicted

        self.train_text.blockSignals(True)
        self.train_text.setPlainText(shown)
        self.train_text.blockSignals(False)

        self.lbl_index.setText(f"{self.train_index+1}/{len(self.train_images)}")
        self.train_meta.setText(
            f"Path: {p}\n"
            f"predicted_text: {len(predicted)} chars | correct_text: {len(correct)} chars\n"
            f"Dataset file: {self.dataset_json_path}"
        )

        self._update_train_nav_state()

    def _update_train_nav_state(self) -> None:
        has = bool(self.train_images)
        self.btn_prev.setEnabled(has and self.train_index > 0)
        self.btn_next.setEnabled(has and self.train_index < len(self.train_images) - 1)
        self.btn_update_current.setEnabled(has and bool(self.dataset_map))

    def on_train_navigate(self, delta: int) -> None:
        if not self.train_images:
            return

        self._commit_current_text_to_entry()

        self.train_index = max(0, min(len(self.train_images) - 1, self.train_index + delta))
        self._show_train_item()

    def on_train_text_changed(self) -> None:
        self.train_dirty = True

    def _commit_current_text_to_entry(self) -> None:
        entry = self._current_train_entry()
        if not entry:
            return

        p = self.train_images[self.train_index]
        entry["image_path"] = str(p)
        entry["correct_text"] = self.train_text.toPlainText()

    def on_train_update_current_image(self) -> None:
        """
        Chỉ cập nhật entry của ảnh đang xem vào output_dataset.json.
        (Dù file JSON vẫn phải ghi lại toàn bộ, nhưng logic là chỉ chỉnh entry này)
        """
        if not self.train_images or self.train_index < 0:
            QMessageBox.information(self, "Thông báo", "Chưa có ảnh để cập nhật.")
            return

        # commit text đang sửa
        self._commit_current_text_to_entry()

        # load latest từ disk (để tránh overwrite nếu có thay đổi khác)
        disk_map = load_dataset_map(self.dataset_json_path)

        p = self.train_images[self.train_index]
        key = str(p)
        cur_entry = self.dataset_map.get(key)
        if not cur_entry:
            QMessageBox.warning(self, "Lỗi", "Không tìm thấy entry hiện tại trong dataset_map.")
            return

        disk_map[key] = cur_entry

        first_create = not self.dataset_json_path.exists()
        try:
            save_dataset_map(self.dataset_json_path, disk_map)
            self.train_status.setText(f"Đã cập nhật 1 ảnh vào: {self.dataset_json_path}")
            if first_create:
                QMessageBox.information(self, "OK", f"Đã tạo mới dataset tại:\n{self.dataset_json_path}")
            else:
                QMessageBox.information(self, "OK", "Đã cập nhật ảnh hiện tại vào dataset.")
        except Exception as e:
            QMessageBox.critical(self, "Lỗi", f"Không cập nhật được JSON: {e}")

    def on_train_save(self) -> None:
        if not self.train_images_all and not self.dataset_map:
            QMessageBox.information(self, "Thông báo", "Chưa có dữ liệu để lưu. Hãy quét & OCR trước.")
            return

        # commit item hiện tại trước khi lưu
        if self.train_images and 0 <= self.train_index < len(self.train_images):
            self._commit_current_text_to_entry()

        first_create = not self.dataset_json_path.exists()

        try:
            save_dataset_map(self.dataset_json_path, self.dataset_map)
            self.train_dirty = False

            if first_create:
                QMessageBox.information(self, "OK", f"Đã tạo mới dataset tại:\n{self.dataset_json_path}")
            else:
                QMessageBox.information(self, "OK", f"Đã cập nhật dataset:\n{self.dataset_json_path}")

            self.train_status.setText(f"Dataset: {self.dataset_json_path}")
        except Exception as e:
            QMessageBox.critical(self, "Lỗi", f"Không lưu được JSON: {e}")

    def _apply_train_filter(self, reset_index: bool = False) -> None:
        mode = self.view_filter.currentData() if hasattr(self, "view_filter") else "all"

        if mode == "new":
            self.train_images = list(self.train_images_new)
        else:
            self.train_images = list(self.train_images_all)

        if reset_index:
            self.train_index = 0 if self.train_images else -1
        else:
            if not self.train_images:
                self.train_index = -1
            else:
                self.train_index = max(0, min(self.train_index, len(self.train_images) - 1))

        if mode == "new" and not self.train_images:
            self.train_current_image_path = None
            self.train_current_image_label.setText("Không có ảnh mới.")
            self.train_text.blockSignals(True)
            self.train_text.setPlainText("")
            self.train_text.blockSignals(False)
            self.lbl_index.setText("0/0")
            self.train_meta.setText(f"Dataset file: {self.dataset_json_path}")
            self._update_train_nav_state()
            return

        self._show_train_item()

    def on_train_filter_changed(self) -> None:
        if self.train_images and 0 <= self.train_index < len(self.train_images):
            self._commit_current_text_to_entry()
        self._apply_train_filter(reset_index=True)


def main() -> None:
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
