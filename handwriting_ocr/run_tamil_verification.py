"""
Standalone script to run Tamil dataset verification for all 3 splits
and generate reports in outputs/reports/.

Run from project root:
    python -m handwriting_ocr.run_tamil_verification
"""
import os
import sys
import logging

# Add parent directory so handwriting_ocr package is importable
sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

from handwriting_ocr import config
from handwriting_ocr.utils import setup_logging, load_tamil_dataset


def main():
    setup_logging()
    logger = logging.getLogger("HandwrittenOCR.TamilVerification")

    logger.info("=" * 60)
    logger.info("    Tamil Dataset Verification — All Splits")
    logger.info("=" * 60)

    os.makedirs(config.REPORT_DIR, exist_ok=True)

    splits = [
        ("train", config.TAMIL_TRAIN_DIR, config.TAMIL_TRAIN_ANNO),
        ("val",   config.TAMIL_VAL_DIR,   config.TAMIL_VAL_ANNO),
        ("test",  config.TAMIL_TEST_DIR,  config.TAMIL_TEST_ANNO),
    ]

    all_passed = True
    results = {}

    for split_name, img_dir, anno_file in splits:
        try:
            pairs = load_tamil_dataset(
                img_dir=img_dir,
                anno_file=anno_file,
                split_name=split_name,
                report_dir=config.REPORT_DIR,
                strict=False,  # Don't abort — collect all results first
                verify=True,
            )
            results[split_name] = (len(pairs), True)
        except Exception as exc:
            logger.error(f"[Tamil/{split_name}] ERROR: {exc}")
            results[split_name] = (0, False)
            all_passed = False

    # Final summary
    print("\n" + "=" * 60)
    print("         Tamil Verification Summary")
    print("=" * 60)
    for split_name, (n_pairs, passed) in results.items():
        status = "PASSED" if passed else "FAILED"
        print(f"  {split_name:<8} : {n_pairs:>6} verified pairs  [{status}]")
    print("-" * 60)
    print(f"  Reports written to: {config.REPORT_DIR}")
    print(f"  Overall result    : {'ALL PASSED' if all_passed else 'SOME FAILED'}")
    print("=" * 60)

    if not all_passed:
        sys.exit(1)


if __name__ == "__main__":
    main()
