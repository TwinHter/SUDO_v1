"""Run the real V3.1 dependency cells with pip/version mocks; no installs or GPU."""
import contextlib
import io
import json
from importlib.metadata import PackageNotFoundError
from pathlib import Path
import subprocess
import sys
from types import ModuleType
import unittest
from unittest.mock import patch


EXPERIMENTS = Path(__file__).resolve().parents[1] / 'experiments' / 'training'
NOTEBOOKS = tuple(EXPERIMENTS / f'SUDO_Student_{name}_V3_1.ipynb'
                  for name in ('Rationale', 'LabelFirst'))
ROOTS = ('transformers', 'tokenizers', 'huggingface_hub', 'accelerate',
         'peft', 'datasets', 'scipy', 'numpy', 'bitsandbytes')
CURRENT = {'transformers': '4.56.2', 'tokenizers': '0.22.1',
           'huggingface_hub': '0.36.2', 'datasets': '3.6.0', 'peft': '0.17.1',
           'accelerate': '1.10.1', 'scipy': '1.16.3', 'numpy': '2.3.4',
           'bitsandbytes': '0.50.2'}
KAGGLE = dict(CURRENT, transformers='5.16.1', accelerate='1.14.0',
              huggingface_hub='1.23.0')
KAGGLE.pop('bitsandbytes')


class V31DependencyTests(unittest.TestCase):
    def run_setup(self, notebook, versions=None, loaded=None, after=None,
                  quant=True, install=True, pip_error=False, repeat=False):
        versions = dict(KAGGLE if versions is None else versions)
        before = dict(versions)
        loaded = {} if loaded is None else loaded
        source = ''.join(json.loads(notebook.read_text())['cells'][6]['source'])
        # Execute the notebook cell verbatim through dependency checks, stopping
        # before the first training import/model/dataset access.
        source = source.split('import re,gc,json,math,hashlib,random,time,unicodedata', 1)[0]
        calls = []

        def fake_version(name):
            if name not in versions:
                raise PackageNotFoundError(name)
            return versions[name]

        def fake_pip(command):
            calls.append(command)
            if pip_error:
                raise subprocess.CalledProcessError(1, command)
            versions.update(CURRENT if after is None else after)
            return 0

        ns = {'QUANT_4BIT': quant, 'INSTALL_DEPS': install}
        output = io.StringIO()
        with patch.dict(sys.modules):
            for name in ROOTS:
                sys.modules.pop(name, None)
            modules = {}
            for name, version in loaded.items():
                module = ModuleType(name)
                if version is not None:
                    module.__version__ = version
                modules[name] = module
                sys.modules[name] = module
            with patch('importlib.metadata.version', side_effect=fake_version), \
                 patch('subprocess.check_call', side_effect=fake_pip), \
                 contextlib.redirect_stdout(output):
                exec(compile(source, str(notebook) + ':dependencies', 'exec'), ns)
                if repeat:
                    exec(compile(source, str(notebook) + ':dependencies-repeat', 'exec'), ns)
            for name, module in modules.items():
                self.assertIs(sys.modules[name], module, 'Do not reload/unload live modules')
        return ns, calls, before, versions, output.getvalue()

    def test_save_version_numpy_preloaded_and_unchanged_continues(self):
        # Regression: the previous cell always raised after installing the stack
        # when Kaggle had already imported NumPy, even if pip never changed it.
        for notebook in NOTEBOOKS:
            with self.subTest(notebook=notebook.name):
                ns, calls, before, after, _ = self.run_setup(
                    notebook, loaded={'numpy': CURRENT['numpy']}, repeat=True)
                self.assertEqual(before['numpy'], after['numpy'])
                self.assertEqual(ns['stale_loaded'], [])
                self.assertEqual(len(calls), 1, 'A rerun must not reinstall a correct stack')
                self.assertIn('transformers==4.56.2', calls[0])
                self.assertIn('accelerate==1.10.1', calls[0])
                self.assertIn('bitsandbytes>=0.46.1,<1', calls[0])

    def test_unchanged_numpy_without_runtime_version_can_continue(self):
        for notebook in NOTEBOOKS:
            with self.subTest(notebook=notebook.name):
                ns, calls, *_ = self.run_setup(notebook, loaded={'numpy': None})
                self.assertEqual(ns['stale_loaded'], [])
                self.assertEqual(len(calls), 1)

    def test_changed_loaded_packages_still_require_restart(self):
        cases = (
            ('numpy', CURRENT['numpy'], dict(CURRENT, numpy='2.4.0')),
            ('transformers', '5.16.1', CURRENT),
            ('huggingface_hub', '1.23.0', CURRENT),
            ('peft', '0.16.0', CURRENT),
        )
        for notebook in NOTEBOOKS:
            for name, runtime_version, after in cases:
                with self.subTest(notebook=notebook.name, package=name):
                    initial = dict(KAGGLE, **{name: runtime_version})
                    with self.assertRaisesRegex(RuntimeError, name + r'.*Restart kernel'):
                        self.run_setup(notebook, versions=initial,
                                       loaded={name: runtime_version}, after=after)

    def test_stale_runtime_detected_even_without_install(self):
        for notebook in NOTEBOOKS:
            with self.subTest(notebook=notebook.name):
                with self.assertRaisesRegex(RuntimeError, r'numpy.*2\.2\.0.*2\.3\.4.*Restart kernel'):
                    self.run_setup(notebook, versions=CURRENT, loaded={'numpy': '2.2.0'})

    def test_correct_stack_does_not_install_or_require_restart(self):
        for notebook in NOTEBOOKS:
            with self.subTest(notebook=notebook.name):
                ns, calls, *_ = self.run_setup(notebook, versions=CURRENT, loaded=CURRENT)
                self.assertEqual(ns['stale_loaded'], [])
                self.assertEqual(calls, [])

    def test_installer_disabled_pip_failure_and_wrong_version_stop(self):
        for notebook in NOTEBOOKS:
            with self.subTest(notebook=notebook.name, case='install-disabled'):
                with self.assertRaisesRegex(RuntimeError, 'Bật INSTALL_DEPS=True'):
                    self.run_setup(notebook, install=False)
            with self.subTest(notebook=notebook.name, case='pip-failure'):
                with self.assertRaisesRegex(RuntimeError, 'Không cài được dependencies'):
                    self.run_setup(notebook, pip_error=True)
            with self.subTest(notebook=notebook.name, case='wrong-installed-version'):
                with self.assertRaisesRegex(RuntimeError, r'Cần transformers==4\.56\.2'):
                    self.run_setup(notebook, after=KAGGLE)

    def test_nonquantized_run_does_not_install_bitsandbytes(self):
        for notebook in NOTEBOOKS:
            with self.subTest(notebook=notebook.name):
                ns, calls, *_ = self.run_setup(notebook, quant=False)
                self.assertEqual(len(calls), 1)
                self.assertFalse(any(arg.startswith('bitsandbytes') for arg in calls[0]))
                self.assertNotIn('bitsandbytes', dict(ns['REQUIRED_PACKAGES']))


if __name__ == '__main__':
    unittest.main()
