import os
import time

os.environ["PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK"] = "True"

from pathlib import Path

from paddleocr import PaddleOCRVL

INPUT_PATH = Path("OCR-Live/pan2.pdf")
BASE_OUTPUT_DIR = Path("./Output")
VLLM_SERVER_URL = "http://213.173.99.7:16833/v1"
VLLM_MODEL_NAME = "PaddlePaddle/PaddleOCR-VL-1.6"


def build_pipeline() -> PaddleOCRVL:
    return PaddleOCRVL(
        pipeline_version="v1.6",
        device="gpu:0",
        # Keep orientation & unwarping ON to straighten tilted/angled photos
        use_doc_orientation_classify=True,
        use_doc_unwarping=True,
        # DISABLE layout detection for ID cards / small bilingual forms so no Hindi labels are missed
        use_layout_detection=False,
        # Prevent headers/footers/numbers from being stripped if layout detection is ever toggled on
        markdown_ignore_labels=[],
        use_seal_recognition=False,
        use_chart_recognition=False,
        # Remote vLLM VLM Recognition Service
        vl_rec_backend="vllm-server",
        vl_rec_server_url=VLLM_SERVER_URL,
        vl_rec_api_model_name=VLLM_MODEL_NAME,
        vl_rec_api_key="EMPTY",
        vl_rec_max_concurrency=32,
        use_queues=True,
    )


def run_ocr(input_path: Path, base_output_dir: Path) -> None:
    if not input_path.exists():
        raise FileNotFoundError(f"Input path not found: {input_path}")

    doc_output_dir = base_output_dir / input_path.stem
    doc_output_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    pipeline = build_pipeline()
    print(f"[INFO] Pipeline initialized in {time.perf_counter() - t0:.2f}s")

    t1 = time.perf_counter()
    results = list(
        pipeline.predict(
            input=str(input_path),
            # Takes effect when use_layout_detection=False ("ocr", "table", "formula", or "chart")
            prompt_label="spotting",
            temperature=0.0,
            top_p=1.0,
            repetition_penalty=1.05,
            max_new_tokens=4096,
            # High resolution so small Devanagari matras stay sharp across the full card
            min_pixels=1024 * 28 * 28,
            max_pixels=3072 * 28 * 28,
        )
    )

    for res in results:
        res.save_to_json(save_path=str(doc_output_dir), ensure_ascii=False)
        res.save_to_markdown(save_path=str(doc_output_dir), pretty=True)

    t_infer = time.perf_counter() - t1
    print(
        f"[INFO] Processed {len(results)} page(s) in {t_infer:.2f}s -> {doc_output_dir}"
    )


if __name__ == "__main__":
    run_ocr(INPUT_PATH, BASE_OUTPUT_DIR)
