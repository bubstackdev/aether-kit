"""Export packaging checks without converting graphs or reading checkpoint weights.

    Forge/.venv/bin/python -I Forge/krea2/test_export_krea2.py
"""

from contextlib import redirect_stderr, redirect_stdout
import hashlib
from io import StringIO
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import export_krea2 as export
from export_krea2 import sample_manifest


class PrecisionMetadataTests(unittest.TestCase):
    def test_default_manifest_is_unchanged(self):
        fixture = Path(__file__).resolve().parents[2] / 'Tests/AetherCoreTests/Fixtures/krea2/realism-masked-256.json'
        self.assertEqual(sample_manifest('realism', text_rows=256), json.loads(fixture.read_text()))

    def test_fp16_decoder_is_distinguished_without_changing_encoder(self):
        old = sample_manifest('realism')
        new = sample_manifest('realism', vae_compute='float16')
        self.assertEqual(new['precision']['components']['vaeDecoder'], 'fp16 weights, fp16 compute')
        self.assertEqual(new['precision']['components']['vaeEncoder'], 'fp16 weights, fp32 compute')
        new['precision']['components']['vaeDecoder'] = old['precision']['components']['vaeDecoder']
        self.assertEqual(new, old)


class BaseBundleTests(unittest.TestCase):
    @staticmethod
    def write(path, data):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)

    @staticmethod
    def checksums(bundle):
        return {
            file.relative_to(bundle).as_posix(): hashlib.sha256(file.read_bytes()).hexdigest()
            for file in bundle.rglob("*")
            if file.is_file() and file.name not in {"SHA256SUMS", "forge-log.jsonl"}
        }

    def assert_checksums(self, bundle):
        recorded = {
            relative: digest
            for digest, relative in (line.split("  ", 1) for line in (bundle / "SHA256SUMS").read_text().splitlines())
        }
        self.assertEqual(recorded, self.checksums(bundle))

    def test_chained_base_exports_leave_previous_checksums_and_own_their_files(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            snapshot = root / "snapshot"
            base, first, second = [root / name for name in ("base", "first", "second")]
            manifest = sample_manifest("vanilla")
            for file in manifest["assets"]["main"]["files"]:
                self.write(base / file["path"], b"original graph")
            self.write(base / export.MANIFEST_PATH, json.dumps(manifest).encode())
            self.write(base / "export-report.json", b'{"exportedAt": "original"}\n')
            self.write(base / "base-export-report.json", b'{"exportedAt": "older"}\n')
            (root / "old-report.json").hardlink_to(base / "base-export-report.json")
            self.write(base / "check-report.json", b"old qualification data")
            for name in export.TOKENIZER_FILES:
                self.write(base / "tokenizer" / name, b"original tokenizer")
            self.write(snapshot / "LICENSE.pdf", b"test license")
            for name in ("KREA-2-LICENSE.pdf", "KREA-2-LICENSE.txt", "krea-2-use-policy.txt"):
                self.write(snapshot / name, b"test license")
            (base / "SHA256SUMS").write_text("".join(
                f"{digest}  {relative}\n" for relative, digest in self.checksums(base).items()
            ))

            def fake_convert(module, example, dynamic, inputs, outputs, entry, path):
                self.write(path / "weights.bin", path.parent.name.encode())
                return {}

            graph = Mock()
            graph.eval.return_value = graph
            graph.example.return_value = ((), None)
            run = export.subprocess.run

            def fake_run(command, **kwargs):
                if command == ["sysctl", "-n", "hw.memsize"]:
                    return export.subprocess.CompletedProcess(command, 0, stdout=str(16 << 30))
                return run(command, **kwargs)

            with (
                patch.object(export.kg, "load_vae"),
                patch.object(export.kg, "VAEDecoderGraph", return_value=graph),
                patch.object(export, "convert", side_effect=fake_convert),
                patch.object(export.subprocess, "run", side_effect=fake_run),
                patch.object(export.torch, "set_grad_enabled"),
                redirect_stdout(StringIO()),
                redirect_stderr(StringIO()),
            ):
                for parent, child in ((base, first), (first, second)):
                    with patch.object(sys, "argv", [
                        "export_krea2.py", "--variant", "vanilla", "--only", "vaeDecoder", "--replace",
                        "--allow-unpinned", "--snapshot", str(snapshot), "--license-dir", str(snapshot),
                        "--base-bundle", str(parent), "--output", str(child),
                    ]):
                        export.main()

            self.assert_checksums(base)
            self.assert_checksums(first)
            self.assert_checksums(second)
            self.assertEqual((root / "old-report.json").read_bytes(), b'{"exportedAt": "older"}\n')
            for parent, child in ((base, first), (first, second)):
                self.assertEqual((child / "base-export-report.json").read_bytes(),
                                 (parent / "export-report.json").read_bytes())
                self.assertFalse((child / "check-report.json").exists())
                for file in child.rglob("*"):
                    if file.is_file():
                        self.assertEqual(file.stat().st_nlink, 1, file)
                self.assertEqual(
                    (child / "krea2_turbo-vae.aimodel" / "weights.bin").read_bytes(), child.name.encode()
                )


if __name__ == '__main__':
    unittest.main()
