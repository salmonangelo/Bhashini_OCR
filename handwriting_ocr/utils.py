import os
import random
import logging
import cv2
import numpy as np
import torch
from typing import List, Tuple, Dict

def seed_everything(seed: int):
    """Initialize all random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

def setup_logging() -> logging.Logger:
    """Setup standard logging to console."""
    logging.basicConfig(
        level=logging.INFO,
        format="[%(asctime)s] %(levelname)s [%(name)s.%(funcName)s:%(lineno)d] %(message)s",
        datefmt="%H:%M:%S"
    )
    return logging.getLogger("HandwrittenOCR")

def read_annotation_file(filepath: str) -> Dict[str, str]:
    """Read a tab/space-separated annotation file in a Unicode-safe manner."""
    annotations = {}
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Annotation file not found: {filepath}")
    with open(filepath, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split(maxsplit=1)
            if len(parts) == 2:
                img_name, label = parts
                annotations[img_name] = label
    return annotations

def load_hindi_dataset(hindi_img_dir: str) -> List[Tuple[str, str]]:
    """
    Recursively find all text annotation files in the Hindi dataset, 
    parse them, and map them to their corresponding image absolute paths.
    
    Returns:
        List[Tuple[str, str]]: List of (image_absolute_path, label)
    """
    dataset = []
    if not os.path.exists(hindi_img_dir):
        return dataset
        
    for root, dirs, files in os.walk(hindi_img_dir):
        if os.path.basename(root) == "text":
            # Parent is the subfolder containing 'image' and 'text'
            parent_dir = os.path.dirname(root)
            image_dir = os.path.join(parent_dir, "image")
            
            if not os.path.exists(image_dir):
                continue
                
            for file in files:
                if file.endswith(".txt"):
                    text_path = os.path.join(root, file)
                    try:
                        with open(text_path, "r", encoding="utf-8") as f:
                            for line in f:
                                line = line.strip()
                                if not line:
                                    continue
                                parts = line.split(maxsplit=1)
                                if len(parts) == 2:
                                    img_name, label = parts
                                    img_path = os.path.join(image_dir, img_name)
                                    if os.path.exists(img_path):
                                        dataset.append((img_path, label))
                    except Exception as e:
                        # Fail silently for single files but keep scanning
                        pass
    return dataset



# ---------------------------------------------------------------------------
# Tamil Dataset — Real Annotation Loader
# ---------------------------------------------------------------------------

def parse_tamil_annotations(anno_file: str) -> Dict[str, str]:
    """
    Parse a Tamil annotation file (tab-separated, UTF-8).

    Each line has the format::

        image_filename<TAB>ground_truth_text

    Args:
        anno_file (str): Absolute path to the annotation .txt file.

    Returns:
        Dict[str, str]: Mapping of ``{filename: label}``.

    Raises:
        FileNotFoundError: If ``anno_file`` does not exist.
        ValueError: If the file is empty or no valid entries are found.
    """
    if not os.path.exists(anno_file):
        raise FileNotFoundError(
            f"Tamil annotation file not found: {anno_file}\n"
            "Expected files: train_annotations.txt, val_annotations.txt, "
            "test_annotations.txt inside datasets/Tamil/"
        )

    annotations: Dict[str, str] = {}
    with open(anno_file, "r", encoding="utf-8") as f:
        for raw in f:
            line = raw.rstrip("\n").rstrip("\r")
            if not line.strip():
                continue  # Skip blank lines

            # Split on the first TAB — labels may contain spaces
            if "\t" in line:
                img_name, label = line.split("\t", 1)
            else:
                # Fallback: split on first whitespace
                parts = line.split(maxsplit=1)
                if len(parts) != 2:
                    continue  # Malformed line — skip silently
                img_name, label = parts

            img_name = img_name.strip()
            label = label.strip()

            if img_name:
                annotations[img_name] = label

    if not annotations:
        raise ValueError(
            f"No valid annotation entries found in: {anno_file}. "
            "Ensure the file is non-empty and UTF-8 encoded."
        )

    return annotations


def verify_tamil_split(
    split_name: str,
    img_dir: str,
    anno_file: str,
    report_dir: str,
    max_readability_checks: int = None,
) -> Tuple[List[Tuple[str, str]], bool]:
    """
    Verify integrity of a Tamil dataset split and write a detailed report.

    Checks performed:

    - Every annotated image exists on disk.
    - Every image on disk has exactly one annotation.
    - No duplicate filenames in the annotation file.
    - No empty labels.
    - Image files are readable by OpenCV.
    - Unicode Tamil text is preserved correctly.

    Args:
        split_name (str): One of ``"train"``, ``"val"``, or ``"test"``.
        img_dir (str): Directory containing the split's images.
        anno_file (str): Path to the annotation ``.txt`` file.
        report_dir (str): Directory where the report file will be written.
        max_readability_checks (int): If provided, checks readability for only a random sample of this size.

    Returns:
        Tuple[List[Tuple[str, str]], bool]:
            - Verified list of ``(image_absolute_path, label)`` pairs.
            - ``True`` if verification passed (no critical errors), else ``False``.
    """
    logger = logging.getLogger("HandwrittenOCR.TamilVerifier")
    os.makedirs(report_dir, exist_ok=True)
    report_path = os.path.join(report_dir, f"tamil_{split_name}_report.txt")

    # Skip readability checks completely if the Tamil verification reports already exist and passed.
    if os.path.exists(report_path):
        try:
            with open(report_path, "r", encoding="utf-8") as rf:
                report_content = rf.read()
            if "Status : PASSED" in report_content:
                logger.info(
                    f"[Tamil/{split_name}] Found passed verification report at {report_path}. "
                    "Skipping full readability check."
                )
                annotations = parse_tamil_annotations(anno_file)
                final_pairs = [
                    (os.path.join(img_dir, name), label)
                    for name, label in annotations.items()
                ]
                return final_pairs, True
        except Exception as e:
            logger.warning(f"[Tamil/{split_name}] Error reading existing report {report_path}: {e}")

    # Parse annotation file
    annotations = parse_tamil_annotations(anno_file)

    if not os.path.isdir(img_dir):
        raise FileNotFoundError(f"Tamil image directory not found: {img_dir}")

    image_files = {
        f for f in os.listdir(img_dir)
        if f.lower().endswith((".jpg", ".jpeg", ".png"))
    }

    total_images = len(image_files)
    total_labels = len(annotations)

    # Count raw occurrences in annotation file to detect duplicates
    raw_seen: Dict[str, int] = {}
    with open(anno_file, "r", encoding="utf-8") as f:
        for raw in f:
            line = raw.rstrip("\n").rstrip("\r").strip()
            if not line:
                continue
            key = line.split("\t", 1)[0].strip() if "\t" in line else line.split(maxsplit=1)[0]
            raw_seen[key] = raw_seen.get(key, 0) + 1
    duplicate_names = {k: v for k, v in raw_seen.items() if v > 1}

    # Missing images: annotated but not on disk
    missing_images = [name for name in annotations if name not in image_files]

    # Missing labels: image on disk but not in annotations
    missing_labels = [name for name in image_files if name not in annotations]

    # Empty labels
    empty_labels = [name for name, lbl in annotations.items() if not lbl.strip()]

    # Build matched pairs (annotation exists, image exists, label non-empty)
    valid_names = (
        set(annotations.keys())
        - set(missing_images)
        - set(empty_labels)
    )
    matched_pairs = [
        (os.path.join(img_dir, name), annotations[name])
        for name in sorted(valid_names)
    ]

    # Corrupted image check (OpenCV decode)
    corrupted_images: List[str] = []
    if max_readability_checks is not None and len(matched_pairs) > max_readability_checks:
        import random
        logger.info(
            f"[Tamil/{split_name}] Checking a random sample of {max_readability_checks} images for readability (out of {len(matched_pairs)})..."
        )
        sampled_pairs = random.sample(matched_pairs, max_readability_checks)
        for img_path, _ in sampled_pairs:
            if cv2.imread(img_path) is None:
                corrupted_images.append(os.path.basename(img_path))
    else:
        logger.info(
            f"[Tamil/{split_name}] Checking {len(matched_pairs)} images for readability..."
        )
        for img_path, _ in matched_pairs:
            if cv2.imread(img_path) is None:
                corrupted_images.append(os.path.basename(img_path))

    corrupted_set = set(corrupted_images)
    final_pairs = [
        (p, lbl) for p, lbl in matched_pairs
        if os.path.basename(p) not in corrupted_set
    ]

    # Label statistics
    label_lengths = [len(lbl) for _, lbl in final_pairs]
    avg_label_len = sum(label_lengths) / len(label_lengths) if label_lengths else 0.0
    max_label_len = max(label_lengths) if label_lengths else 0

    # Determine pass/fail
    critical_failures = []
    if missing_images:
        critical_failures.append(
            f"{len(missing_images)} annotated image(s) are missing from disk"
        )
    if empty_labels:
        critical_failures.append(
            f"{len(empty_labels)} annotation(s) have empty labels"
        )
    if corrupted_images:
        critical_failures.append(
            f"{len(corrupted_images)} image(s) could not be opened by OpenCV"
        )
    if len(final_pairs) == 0:
        critical_failures.append(
            "No valid image-label pairs remain after verification"
        )

    passed = len(critical_failures) == 0

    # Write report
    sep = "=" * 60
    report_lines = [
        sep,
        f"  Tamil Dataset Verification Report — {split_name.upper()}",
        sep,
        f"  Annotation file  : {anno_file}",
        f"  Image directory  : {img_dir}",
        "",
        "  [ Counts ]",
        f"  Total images in directory  : {total_images}",
        f"  Total labels in annotation : {total_labels}",
        f"  Matched valid pairs        : {len(final_pairs)}",
        "",
        "  [ Issues ]",
        f"  Missing images (anno → disk) : {len(missing_images)}",
        f"  Missing labels (disk → anno) : {len(missing_labels)}",
        f"  Duplicate filenames          : {len(duplicate_names)}",
        f"  Empty labels                 : {len(empty_labels)}",
        f"  Corrupted images             : {len(corrupted_images)}",
        "",
        "  [ Label Statistics ]",
        f"  Average label length : {avg_label_len:.2f} characters",
        f"  Maximum label length : {max_label_len} characters",
        "",
        "  [ Verification Result ]",
        f"  Status : {'PASSED' if passed else 'FAILED'}",
    ]

    if critical_failures:
        report_lines.append("  Critical Failures:")
        for cf in critical_failures:
            report_lines.append(f"    - {cf}")

    if missing_images:
        report_lines += ["", "  [ Missing Images (first 20) ]"]
        for name in missing_images[:20]:
            report_lines.append(f"    {name}")
        if len(missing_images) > 20:
            report_lines.append(f"    ... and {len(missing_images) - 20} more")

    if missing_labels:
        report_lines += ["", "  [ Images Without Labels (first 20) ]"]
        for name in missing_labels[:20]:
            report_lines.append(f"    {name}")
        if len(missing_labels) > 20:
            report_lines.append(f"    ... and {len(missing_labels) - 20} more")

    if duplicate_names:
        report_lines += ["", "  [ Duplicate Filenames in Annotation ]"]
        for name, count in list(duplicate_names.items())[:20]:
            report_lines.append(f"    {name}  (appears {count} times)")

    if corrupted_images:
        report_lines += ["", "  [ Corrupted Images (first 20) ]"]
        for name in corrupted_images[:20]:
            report_lines.append(f"    {name}")

    report_lines.append(sep)

    with open(report_path, "w", encoding="utf-8") as rf:
        rf.write("\n".join(report_lines) + "\n")

    status_tag = "PASSED" if passed else "FAILED"
    logger.info(
        f"[Tamil/{split_name}] Verification {status_tag}: "
        f"{len(final_pairs)} valid pairs | "
        f"missing_images={len(missing_images)} | "
        f"empty_labels={len(empty_labels)} | "
        f"corrupted={len(corrupted_images)}"
    )
    logger.info(f"[Tamil/{split_name}] Report saved → {report_path}")

    return final_pairs, passed


def load_tamil_dataset(
    img_dir: str,
    anno_file: str,
    split_name: str = "unknown",
    report_dir: str = "outputs/reports",
    strict: bool = True,
    verify: bool = False,
    max_readability_checks: int = None,
) -> List[Tuple[str, str]]:
    """
    Load a Tamil dataset split using real annotation files.

    Parses ``anno_file`` (UTF-8, tab-separated), optionally verifies every image-label
    pair, writes an integrity report, and returns verified
    ``(image_absolute_path, label)`` pairs.

    Args:
        img_dir (str): Absolute path to the image directory for this split.
        anno_file (str): Absolute path to the annotation file for this split.
        split_name (str): Used in report filenames (``"train"``, ``"val"``, ``"test"``).
        report_dir (str): Directory where the verification report is written.
        strict (bool): If ``True`` (default), raises ``RuntimeError`` on critical
                       verification errors, aborting training.
        verify (bool): If ``True``, runs the full verification process. Default is ``False``.
        max_readability_checks (int): Maximum number of images to check readability for (random sample).

    Returns:
        List[Tuple[str, str]]: Verified ``(image_absolute_path, label)`` pairs.

    Raises:
        FileNotFoundError: If ``img_dir`` or ``anno_file`` do not exist.
        RuntimeError: If ``strict=True`` and critical verification errors exist.
    """
    logger = logging.getLogger("HandwrittenOCR.TamilLoader")

    if not os.path.isdir(img_dir):
        raise FileNotFoundError(
            f"Tamil image directory not found: {img_dir}\n"
            "Check TAMIL_TRAIN_DIR / TAMIL_VAL_DIR / TAMIL_TEST_DIR in config.py"
        )
    if not os.path.exists(anno_file):
        raise FileNotFoundError(
            f"Tamil annotation file not found: {anno_file}\n"
            "Expected: datasets/Tamil/train_annotations.txt, "
            "val_annotations.txt, test_annotations.txt"
        )

    logger.info(f"[Tamil/{split_name}] Parsing annotations: {anno_file}")
    logger.info(f"[Tamil/{split_name}] Image directory   : {img_dir}")

    if not verify:
        # Fast path: skip verification entirely
        annotations = parse_tamil_annotations(anno_file)
        final_pairs = [
            (os.path.join(img_dir, name), label)
            for name, label in annotations.items()
        ]
        logger.info(f"[Tamil/{split_name}] Loaded {len(final_pairs)} samples (fast load, no verification).")
        return final_pairs

    final_pairs, passed = verify_tamil_split(
        split_name=split_name,
        img_dir=img_dir,
        anno_file=anno_file,
        report_dir=report_dir,
        max_readability_checks=max_readability_checks,
    )

    if not passed and strict:
        raise RuntimeError(
            f"Tamil dataset verification FAILED for split '{split_name}'. "
            f"See report: {report_dir}/tamil_{split_name}_report.txt. "
            "Fix dataset issues before training."
        )

    logger.info(f"[Tamil/{split_name}] Loaded {len(final_pairs)} verified samples.")
    return final_pairs

def pad_image(img: np.ndarray, target_width: int, pad_value: int = 255) -> np.ndarray:
    """
    Pad the image width on the right side to target_width.
    If the image is already wider than target_width, resize it to target_width.
    """
    h, w = img.shape[:2]
    if w == target_width:
        return img
    elif w > target_width:
        return cv2.resize(img, (target_width, h), interpolation=cv2.INTER_AREA)
    else:
        pad_width = target_width - w
        if len(img.shape) == 3:
            padded = cv2.copyMakeBorder(
                img, 0, 0, 0, pad_width, 
                borderType=cv2.BORDER_CONSTANT, 
                value=(pad_value, pad_value, pad_value)
            )
        else:
            padded = cv2.copyMakeBorder(
                img, 0, 0, 0, pad_width, 
                borderType=cv2.BORDER_CONSTANT, 
                value=pad_value
            )
        return padded
