import csv
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import pandas as pd

DEFAULT_THRESHOLD = 0.22


def _parse_threshold(val: Any, default: float = DEFAULT_THRESHOLD) -> float:
    if val is None or (isinstance(val, float) and pd.isna(val)):
        return default
    try:
        num = float(str(val).strip())
        if 0.0 <= num <= 1.0:
            return num
    except ValueError:
        pass
    return default


def load_faq_file(file_path: Path) -> Tuple[List[Dict[str, Any]], float, Optional[str]]:
    """
    Load FAQs, threshold, and optional fallback_message directly from a .json, .csv, or .xlsx data file.
    """
    if not file_path.exists():
        raise FileNotFoundError(f"FAQ data file not found: {file_path}")

    ext = file_path.suffix.lower()

    if ext == ".json":
        raw = json.loads(file_path.read_text(encoding="utf-8"))
        if isinstance(raw, list):
            return raw, DEFAULT_THRESHOLD, None
        if isinstance(raw, dict) and isinstance(raw.get("faqs"), list):
            threshold = _parse_threshold(raw.get("threshold"), DEFAULT_THRESHOLD)
            fallback = raw.get("fallback_message")
            return raw["faqs"], threshold, str(fallback) if fallback else None
        raise ValueError("JSON file must be a list of FAQ objects or an object with 'threshold' and 'faqs'.")

    if ext == ".csv":
        threshold = DEFAULT_THRESHOLD
        fallback: Optional[str] = None
        lines = file_path.read_text(encoding="utf-8").splitlines()
        data_lines: List[str] = []

        for line in lines:
            stripped = line.strip()
            if stripped.startswith("#"):
                m_thresh = re.match(r"^#\s*threshold\s*[:=]\s*([0-9]*\.?[0-9]+)", stripped, re.IGNORECASE)
                m_fb = re.match(r"^#\s*fallback_message\s*[:=]\s*(.+)$", stripped, re.IGNORECASE)
                if m_thresh:
                    threshold = _parse_threshold(m_thresh.group(1), threshold)
                elif m_fb:
                    fallback = m_fb.group(1).strip()
            elif stripped:
                data_lines.append(line)

        reader = csv.DictReader(data_lines)
        faqs = [dict(row) for row in reader if row.get("question") and row.get("answer")]
        return faqs, threshold, fallback

    if ext in {".xlsx", ".xls"}:
        threshold = DEFAULT_THRESHOLD
        fallback = None
        excel_file = pd.ExcelFile(file_path)

        if "Config" in excel_file.sheet_names:
            cfg_df = excel_file.parse("Config")
            for _, row in cfg_df.iterrows():
                key = str(row.iloc[0]).strip().lower() if len(row) >= 1 and pd.notna(row.iloc[0]) else ""
                val = row.iloc[1] if len(row) >= 2 else None
                if key == "threshold":
                    threshold = _parse_threshold(val, threshold)
                elif key == "fallback_message" and pd.notna(val):
                    fallback = str(val).strip()

        sheet_name = "FAQs" if "FAQs" in excel_file.sheet_names else excel_file.sheet_names[0]
        faqs_df = excel_file.parse(sheet_name)
        faqs_df = faqs_df.dropna(subset=["question", "answer"])
        faqs = faqs_df.to_dict(orient="records")
        return faqs, threshold, fallback

    raise ValueError(f"Unsupported FAQ file format '{ext}'. Use .json, .csv, or .xlsx.")
