"""Offline checks for final-report data preparation and download failures."""
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import download_public_assets
from prepare_milestone_eval import install_subset
from prepare_upstream_eval import normalize_question_paths, ocr_eval_paths
import verify_upstream_eval
from verify_upstream_eval import check_jsonl


class FinalDataProtocolTests(unittest.TestCase):
    def test_final_subset_coexists_with_legacy_and_rejects_conflicts(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {"LORASCULPT_FINAL_OCR": "1"}):
            root = Path(tmp)
            final, images = ocr_eval_paths(root)
            images.mkdir(parents=True)
            (images / "book.jpg").touch()
            legacy = root / "ocrvqa/sampled_ocrvqa_test.jsonl"
            legacy.write_bytes(b"historical subset")
            rows = [{"image": "book.jpg"}]
            content = (json.dumps(rows[0]) + "\n").encode()
            for _ in range(2):
                self.assertEqual(install_subset(root, rows, content), final)
                self.assertEqual(check_jsonl(final, images), 1)
            self.assertEqual(legacy.read_bytes(), b"historical subset")
            with self.assertRaises(FileExistsError):
                install_subset(root, rows, b"different")
            self.assertEqual(final.read_bytes(), content)
            with patch.dict(os.environ, {"LORASCULPT_FINAL_OCR": "0"}):
                self.assertEqual(ocr_eval_paths(root), (legacy, legacy.parent / "sampled_images"))

    def test_missing_raw_image_never_publishes_final_annotations(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {"LORASCULPT_FINAL_OCR": "1"}):
            root = Path(tmp)
            with self.assertRaises(FileNotFoundError):
                install_subset(root, [{"image": "missing.jpg"}], b"some data")
            self.assertFalse(ocr_eval_paths(root)[0].exists())

    def test_nested_question_archive_normalization(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for dataset, name in (("gqa", "llava_gqa_testdev_balanced.jsonl"),
                                  ("textvqa", "llava_textvqa_val_v051_ocr.jsonl")):
                folder = root / "nested" / dataset
                folder.mkdir(parents=True)
                (folder / name).write_text(dataset)
            normalize_question_paths(root)
            normalize_question_paths(root)
            self.assertEqual((root / "gqa/llava_gqa_testdev_balanced.jsonl").read_text(), "gqa")
            self.assertEqual((root / "textvqa/llava_textvqa_val_v051_ocr.jsonl").read_text(), "textvqa")

    def test_final_verification_checks_counts_and_fingerprint(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {"LORASCULPT_FINAL_OCR": "1"}):
            root = Path(tmp)
            path = root / "gqa/llava_gqa_testdev_balanced.jsonl"
            path.parent.mkdir(parents=True)
            path.write_bytes(b"")
            with patch.object(sys, "argv", ["verify_upstream_eval.py", "--eval-root", tmp]):
                with self.assertRaisesRegex(ValueError, "expected 12578 rows, got 0"):
                    verify_upstream_eval.main()
                questions, _ = ocr_eval_paths(root)
                questions.parent.mkdir(parents=True)
                questions.write_bytes(b"incorrect metadata")
                with patch.object(verify_upstream_eval, "check_jsonl", side_effect=[12578, 5000, 5046, 2000]):
                    with self.assertRaisesRegex(ValueError, "checksum mismatch"):
                        verify_upstream_eval.main()

    def test_failed_download_stops_before_preparation(self):
        with tempfile.TemporaryDirectory() as tmp:
            log = Path(tmp)
            with patch.object(download_public_assets, "LOG", log), \
                 patch.object(download_public_assets, "JOBS", []), \
                 patch.object(download_public_assets, "model", side_effect=OSError("offline")), \
                 patch.object(download_public_assets, "normalize_question_paths") as normalize, \
                 patch.object(sys, "argv", ["download_public_assets.py", "--protocol", "final"]):
                with self.assertRaises(SystemExit):
                    download_public_assets.main()
                normalize.assert_not_called()
                self.assertIn("offline", json.loads((log / "status.json").read_text())["errors"])


if __name__ == "__main__":
    unittest.main()
