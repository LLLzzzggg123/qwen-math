"""VisualMath-RL 的固定目录入口；原始资源路径与下载清单保持一致。"""

from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DATA_ROOT = PROJECT_ROOT / "datasets/raw/visualmath"
PROCESSED_DATA_ROOT = PROJECT_ROOT / "datasets/processed/visualmath"
EXTRACTED_IMAGE_ROOT = PROJECT_ROOT / "datasets/images/visualmath"
CONFIG_ROOT = PROJECT_ROOT / "configs/visualmath"
RESULT_ROOT = PROJECT_ROOT / "results/visualmath"
MANIFEST_ROOT = PROJECT_ROOT / "manifests"
