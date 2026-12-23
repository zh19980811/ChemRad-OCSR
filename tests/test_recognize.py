"""CPU checks for the two single-image inference protocols."""

import os
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from inference.fit640 import resize_image
from inference.recognize import TRANSCRIBE, main


class TestRecognize(unittest.TestCase):
    def test_dimensions_and_color(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "sample.png"
            for before, after in [
                ((40, 20), (640, 320)), ((500, 1000), (320, 640)),
                ((84, 84), (640, 640)), ((1, 1024), (8, 640)),
            ]:
                with self.subTest(size=before):
                    Image.new("L", before, 128).save(path)
                    result = resize_image(path)
                    self.assertEqual(result.mode, "RGB")
                    self.assertEqual(result.size, after)
                    self.assertEqual(result.getpixel((0, 0)), (128, 128, 128))

    def test_exif_orientation_before_resize(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "rotated.jpg"
            exif = Image.Exif()
            exif[274] = 6
            Image.new("RGB", (20, 10)).save(path, exif=exif)
            self.assertEqual(resize_image(path).size, (320, 640))

    @patch("inference.recognize.load_engine")
    @patch("inference.fit640.transcribe")
    def test_default_preserves_ordinary_lora(self, fit, load):
        load.return_value.generate.return_value = ({"text": "CC"}, None)
        with patch("sys.argv", ["recognize", "sample.png"]), redirect_stdout(StringIO()) as out:
            main()
        fit.assert_not_called()
        messages, mode, cap = load.return_value.generate.call_args.args
        self.assertEqual((mode, cap), ("ordinary", 384))
        self.assertEqual(messages[0]["content"][0]["image"], str(Path("sample.png").resolve()))
        self.assertEqual(messages[0]["content"][1]["text"], TRANSCRIBE)
        self.assertEqual(out.getvalue(), "CC\n")

    @patch("inference.recognize.load_engine")
    @patch("inference.fit640.transcribe", return_value="CO")
    def test_opt_in(self, fit, load):
        with patch.dict(os.environ, CHEMRAD_BASE="base", CHEMRAD_ADAPTER="adapter"):
            with patch("sys.argv", ["recognize", "sample.png", "--fit640"]), redirect_stdout(StringIO()) as out:
                main()
        load.assert_not_called()
        fit.assert_called_once_with("sample.png", TRANSCRIBE, "base", "adapter")
        self.assertEqual(out.getvalue(), "CO\n")
