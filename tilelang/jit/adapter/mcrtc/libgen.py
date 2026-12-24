from __future__ import annotations

import importlib.util
import logging
import shlex
import tempfile
from types import ModuleType
from typing import Any

from tvm.target import Target

from tilelang.contrib.mcrtc import compile_maca
from tilelang.jit.adapter.libgen import LibraryGenerator
from tilelang.jit.adapter.mcrtc import check_mcrtc_available
from tilelang.jit.adapter.mcrtc.driver import load_module, unload_module

logger = logging.getLogger(__name__)


def _replace_suffix(path: str, old_suffix: str, new_suffix: str) -> str:
    """Replace only the trailing filename suffix without mutating parent directories."""
    if not path.endswith(old_suffix):
        raise ValueError(f"Expected path ending with '{old_suffix}', got: {path}")
    return path[: -len(old_suffix)] + new_suffix


class MCRTCLibraryGenerator(LibraryGenerator):
    """Runtime compiler and loader for MCRTC-compiled MACA kernels."""

    host_func: str | None = None
    module: Any = None
    pymodule: ModuleType | None = None
    pypath: str | None = None

    def __init__(self, target: Target, verbose: bool = False):
        check_mcrtc_available()
        super().__init__(target, verbose)

    @staticmethod
    def import_from_file(module_name: str, file_path: str) -> ModuleType:
        spec = importlib.util.spec_from_file_location(module_name, file_path)
        if spec is None or spec.loader is None:
            raise ImportError(f"Failed to create module spec from {file_path}")
        module = importlib.util.module_from_spec(spec)
        # Cached launchers may live in a read-only cache root where writing
        # __pycache__ bytecode fails.
        source = spec.loader.get_source(module_name)
        if source is None:
            raise ImportError(f"Failed to read source from {file_path}")
        exec(compile(source, file_path, "exec", dont_inherit=True), module.__dict__)
        return module

    def update_host_func(self, host_func: str):
        self.host_func = host_func

    def load_lib(self, lib_path: str | None = None):
        target_lib_path = self.libpath if lib_path is None else lib_path
        if target_lib_path is None:
            raise RuntimeError("Library path is not set, please call compile_lib() first.")

        pypath = _replace_suffix(target_lib_path, ".mcbin", ".py")
        pymodule = self.import_from_file("kernel", pypath)

        with open(target_lib_path, "rb") as f:
            bitcode = f.read()

        new_module = load_module(bitcode)
        previous_module = self.module
        self.module = new_module
        self.libpath = target_lib_path
        self.pypath = pypath
        self.pymodule = pymodule

        if previous_module is not None:
            try:
                unload_module(previous_module)
            except Exception as e:
                logger.warning(f"Failed to unload previous MACA module: {e}")

    def compile_lib(self, timeout: float | None = None):
        if self.host_func is None:
            raise RuntimeError("Host function is not set, please call update_host_func() first.")
        if self.lib_code is None:
            raise RuntimeError("Library code is not set, please call update_lib_code() first.")

        with tempfile.NamedTemporaryFile(mode="w", suffix=".maca", delete=False) as src:
            src.write(self.lib_code)
            srcpath = src.name

        libpath = _replace_suffix(srcpath, ".maca", ".mcbin")
        pypath = _replace_suffix(srcpath, ".maca", ".py")
        options: list[str] = []
        if self.compile_flags:
            flags = [self.compile_flags] if isinstance(self.compile_flags, str) else self.compile_flags
            for flag in flags:
                options.extend(shlex.split(flag) if isinstance(flag, str) else [str(flag)])
        bitcode = compile_maca(self.lib_code, options=options, verbose=self.verbose)

        with open(libpath, "wb") as f:
            f.write(bitcode)

        with open(pypath, "w") as f:
            f.write(self.host_func)

        self.srcpath = srcpath
        self.libpath = libpath
        self.pypath = pypath

    def __del__(self):
        if self.module is not None:
            try:
                unload_module(self.module)
            except Exception as e:
                logger.debug(f"Failed to unload MACA module: {e}")
            self.module = None
