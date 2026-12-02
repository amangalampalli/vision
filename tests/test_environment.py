"""Local dotenv precedence and startup loading without credentials or model calls."""

import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from vision.environment import load_environment


class EnvironmentTests(unittest.TestCase):
    def test_loads_local_values_without_overriding_exports(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / ".env"
            path.write_text(
                'META_MODEL_API_KEY="fake-${TOKEN}-key"\nMETA_MODEL_NAME=example\n'
            )
            with patch.dict(os.environ, {}, clear=True):
                self.assertTrue(load_environment(path))
                self.assertEqual(os.environ["META_MODEL_API_KEY"], "fake-${TOKEN}-key")
            with patch.dict(os.environ, {"META_MODEL_API_KEY": "exported"}, clear=True):
                load_environment(path)
                self.assertEqual(os.environ["META_MODEL_API_KEY"], "exported")
                self.assertEqual(os.environ["META_MODEL_NAME"], "example")

    def test_missing_or_disabled_file_is_harmless(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / ".env"
            with patch.dict(os.environ, {}, clear=True):
                self.assertFalse(load_environment(path))
            path.write_text("META_MODEL_API_KEY=fake-key\n")
            with patch.dict(os.environ, {"PYTHON_DOTENV_DISABLED": "1"}, clear=True):
                self.assertFalse(load_environment(path))
                self.assertNotIn("META_MODEL_API_KEY", os.environ)

    def test_package_startup_selects_checkout_env_from_another_directory(self) -> None:
        script = """
from pathlib import Path
from unittest.mock import patch
with patch('dotenv.load_dotenv', return_value=False) as loader:
    import vision
    assert loader.call_count == 1
    args = loader.call_args.kwargs
    assert args['dotenv_path'] == Path(vision.__file__).resolve().parents[2] / '.env'
    assert args['override'] is False
"""
        with tempfile.TemporaryDirectory() as directory:
            result = subprocess.run(
                [sys.executable, "-c", script],
                cwd=directory,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
