from pathlib import Path

import cv2
import numpy as np
import pymupdf  # PyMuPDF
from paddleocr import (
    DocImgOrientationClassification,
    LayoutDetection,
    TextImageUnwarping,
)


def rotate_image(img: np.ndarray, angle: int) -> np.ndarray:
    """Correct scan rotation reported by PP-LCNet_x1_0_doc_ori."""
    if angle == 90:
        return cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE)
    if angle == 180:
        return cv2.rotate(img, cv2.ROTATE_180)
    if angle == 270:
        return cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
    return img


def unclip_bbox(
    bbox: list[float],
    img_w: int,
    img_h: int,
    ratio: tuple[float, float] = (1.10, 1.15),
) -> tuple[int, int, int, int]:
    """Expand [xmin, ymin, xmax, ymax] by (rx, ry) so handwritten strokes are not clipped."""
    x1, y1, x2, y2 = bbox
    w, h = x2 - x1, y2 - y1
    dx = w * (ratio[0] - 1.0) / 2.0
    dy = h * (ratio[1] - 1.0) / 2.0
    return (
        max(0, int(round(x1 - dx))),
        max(0, int(round(y1 - dy))),
        min(img_w, int(round(x2 + dx))),
        min(img_h, int(round(y2 + dy))),
    )


def load_pages(input_path: str | Path, dpi: int = 300) -> list[tuple[str, np.ndarray]]:
    """Load an image or multi-page PDF into BGR numpy arrays."""
    path = Path(input_path)
    if path.suffix.lower() == ".pdf":
        pages: list[tuple[str, np.ndarray]] = []
        with pymupdf.open(path) as doc:
            for idx, page in enumerate(doc):
                pix = page.get_pixmap(dpi=dpi, alpha=False)
                arr = np.frombuffer(pix.samples, dtype=np.uint8).reshape(
                    pix.height, pix.width, 3
                )
                bgr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
                pages.append((f"{path.stem}_page_{idx + 1:03d}", bgr))
        return pages

    bgr = cv2.imread(str(path))
    if bgr is None:
        raise FileNotFoundError(f"Could not read image: {path}")
    return [(path.stem, bgr)]


class LayoutPreprocessorAndDetector:
    def __init__(
        self,
        device: str = "gpu:0",
        engine: str
        | None = None,  # None -> paddle_static, or "transformers" / "onnxruntime"
        use_orientation: bool = True,
        use_unwarping: bool = False,
        unclip_ratio: tuple[float, float] = (1.10, 1.15),
    ) -> None:
        self.use_orientation = use_orientation
        self.use_unwarping = use_unwarping
        self.unclip_ratio = unclip_ratio

        self.ori_model = (
            DocImgOrientationClassification(
                model_name="PP-LCNet_x1_0_doc_ori",
                device=device,
                engine=engine,
            )
            if use_orientation
            else None
        )
        self.unwarp_model = (
            TextImageUnwarping(
                model_name="UVDoc",
                device=device,
                engine=engine,
            )
            if use_unwarping
            else None
        )
        self.layout_model = LayoutDetection(
            model_name="PP-DocLayoutV4",
            device=device,
            engine=engine,
            threshold=0.5,
            layout_nms=True,
            layout_merge_bboxes_mode="large",
        )

    def process_page(
        self,
        img_bgr: np.ndarray,
        page_name: str,
        file_output_dir: str | Path,
        save_crops: bool = True,
        skip_labels: set[str] | None = None,
    ) -> list[dict]:
        doc_dir = Path(file_output_dir)
        doc_dir.mkdir(parents=True, exist_ok=True)
        skip_labels = skip_labels or {"header", "footer", "page_number"}

        # 1. Document Orientation Correction (0°, 90°, 180°, 270°)
        detected_angle = 0
        if self.ori_model is not None:
            ori_res = next(iter(self.ori_model.predict(img_bgr)))
            detected_angle = int(ori_res["label_names"][0])
            img_bgr = rotate_image(img_bgr, detected_angle)

        # 2. Optional Page Unwarping
        if self.unwarp_model is not None:
            unwarp_res = next(iter(self.unwarp_model.predict(img_bgr)))
            img_bgr = unwarp_res["doctr_img"]

        h, w = img_bgr.shape[:2]

        # 3. Layout Analysis with PP-DocLayoutV4
        layout_res = next(iter(self.layout_model.predict(img_bgr)))

        # Use Paddle's built-in visualization renderer directly
        vis_path = doc_dir / f"{page_name}_layout_annotated.png"
        layout_res.save_to_img(save_path=str(vis_path))

        boxes = layout_res["boxes"]
        crop_dir = doc_dir / f"{page_name}_crops"
        if save_crops:
            crop_dir.mkdir(parents=True, exist_ok=True)

        extracted_regions: list[dict] = []

        for idx, box in enumerate(boxes):
            label: str = box["label"]
            score: float = float(box["score"])
            raw_coord: list[float] = box["coordinate"]  # [xmin, ymin, xmax, ymax]
            polygon = box.get("polygon_points")

            x1, y1, x2, y2 = unclip_bbox(raw_coord, w, h, ratio=self.unclip_ratio)

            crop_path = None
            if (
                save_crops
                and label not in skip_labels
                and (x2 - x1) > 10
                and (y2 - y1) > 10
            ):
                crop = img_bgr[y1:y2, x1:x2]
                crop_path = str(crop_dir / f"{idx:02d}_{label}.png")
                cv2.imwrite(crop_path, crop)

            extracted_regions.append(
                {
                    "reading_order": idx,
                    "label": label,
                    "score": round(score, 4),
                    "raw_bbox": [round(v, 1) for v in raw_coord],
                    "unclipped_bbox": [x1, y1, x2, y2],
                    "polygon_points": polygon,
                    "page_size": [w, h],
                    "orientation_applied": detected_angle,
                    "crop_path": crop_path,
                }
            )

        return extracted_regions

    def run(
        self,
        input_path: str | Path,
        output_dir: str | Path = "./layout_output",
        dpi: int = 300,
        save_crops: bool = True,
    ) -> dict[str, list[dict]]:
        in_path = Path(input_path)
        file_output_dir = Path(output_dir) / in_path.stem
        file_output_dir.mkdir(parents=True, exist_ok=True)

        pages = load_pages(in_path, dpi=dpi)
        all_results: dict[str, list[dict]] = {}
        for page_name, img_bgr in pages:
            all_results[page_name] = self.process_page(
                img_bgr=img_bgr,
                page_name=page_name,
                file_output_dir=file_output_dir,
                save_crops=save_crops,
            )
        return all_results


if __name__ == "__main__":
    detector = LayoutPreprocessorAndDetector(
        device="gpu:0",
        engine=None,  # uses paddle_static by default; or set "transformers" / "onnxruntime"
        use_orientation=True,
        use_unwarping=False,
        unclip_ratio=(1.10, 1.15),
    )

    results = detector.run(
        input_path="Docs/Acc Opening Form.pdf",
        output_dir="./layout_output",
        dpi=300,
        save_crops=True,
    )

    for page, regions in results.items():
        print(f"\n=== {page} ({len(regions)} regions) ===")
        for r in regions:
            print(
                f"  [{r['reading_order']:02d}] {r['label']:<16} "
                f"score={r['score']:.2f} bbox={r['unclipped_bbox']} "
                f"crop={r['crop_path']}"
            )
