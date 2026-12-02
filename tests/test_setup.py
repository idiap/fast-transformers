#
# Copyright (c) 2020 Idiap Research Institute, http://www.idiap.ch/
#

import importlib.util
from pathlib import Path
import sys
import types
import unittest
from unittest.mock import patch


def _load_setup_module():
    setup_path = Path(__file__).resolve().parent.parent / "setup.py"
    stubs = {}
    for mod_name in ("setuptools", "torch", "torch.utils",
                     "torch.utils.cpp_extension"):
        try:
            importlib.import_module(mod_name)
        except ImportError:
            stubs[mod_name] = types.ModuleType(mod_name)

    if "setuptools" in stubs:
        stubs["setuptools"].find_packages = lambda *a, **kw: []
        stubs["setuptools"].setup = lambda *a, **kw: None
    if "torch" in stubs:
        stubs["torch"].utils = stubs.get(
            "torch.utils", types.ModuleType("torch.utils")
        )
    if "torch.utils.cpp_extension" in stubs:
        stubs["torch.utils.cpp_extension"].BuildExtension = object
        stubs["torch.utils.cpp_extension"].CppExtension = object
        stubs["torch.utils"].cpp_extension = (
            stubs["torch.utils.cpp_extension"]
        )

    spec = importlib.util.spec_from_file_location(
        "_fast_transformers_setup", setup_path
    )
    module = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, stubs):
        spec.loader.exec_module(module)
    return module


class TestSetup(unittest.TestCase):
    def test_cuda_toolkit_available_handles_missing_and_permission_error(self):
        setup_mod = _load_setup_module()

        setup_mod.cuda_toolkit_available.cache_clear()
        with patch.object(setup_mod, "call", side_effect=PermissionError):
            self.assertFalse(setup_mod.cuda_toolkit_available())

        setup_mod.cuda_toolkit_available.cache_clear()
        with patch.object(setup_mod, "call", side_effect=FileNotFoundError):
            self.assertFalse(setup_mod.cuda_toolkit_available())

        setup_mod.cuda_toolkit_available.cache_clear()
        with patch.object(setup_mod, "call", return_value=0):
            self.assertTrue(setup_mod.cuda_toolkit_available())


if __name__ == "__main__":
    unittest.main()
