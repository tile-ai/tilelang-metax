"""Host-only unit tests for the MCRTC compiler, library generator, cache, adapter, and wrapper.

Runs deterministically without MACA GPU hardware or ``libmcruntime.so`` by
injecting a fake ``ctypes.CDLL`` backend where needed.
"""

from __future__ import annotations

import ctypes
import importlib
import os
import pathlib
import stat
import subprocess
import sys
import tempfile
import types
from typing import Any

import pytest
import torch

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]


class _FakeMCRTCLib:
    """In-memory mock of libmcruntime.so MCRTC + module driver entry points."""

    def __init__(self) -> None:
        self.version_rc = 0
        self.version = (3, 10)
        self.create_rc = 0
        self.compile_rc = 0
        self.log_size_rc = 0
        self.log_rc = 0
        self.log_bytes = b"mock compile error log"
        self.bitcode_size_rc = 0
        self.bitcode_rc = 0
        self.bitcode_bytes = b"MOCK_MCBIN_PAYLOAD"
        self.destroy_rc = 0

        self.created_handles: list[int] = []
        self.destroyed_handles: list[int] = []
        self.last_compile_options: list[str] = []
        self.log_calls = 0

        self.loaded_modules: list[int] = []
        self.unloaded_modules: list[int] = []
        self.load_module_rc = 0
        self._next_handle = 0x1000

    def _alloc_handle(self) -> int:
        handle = self._next_handle
        self._next_handle += 0x10
        return handle

    def _unwrap_ptr(self, arg: Any) -> Any:
        return getattr(arg, "_obj", arg)

    def mcrtcGetErrorString(self, rc: int) -> bytes:
        return f"MCRTC_ERR_{rc}".encode()

    def mcrtcVersion(self, major_ptr: Any, minor_ptr: Any) -> int:
        if self.version_rc != 0:
            return self.version_rc
        self._unwrap_ptr(major_ptr).value = self.version[0]
        self._unwrap_ptr(minor_ptr).value = self.version[1]
        return 0

    def mcrtcCreateProgram(self, prog_ptr: Any, code: bytes, name: bytes, num_headers: int, headers: Any, names: Any) -> int:
        del code, name, num_headers, headers, names
        if self.create_rc != 0:
            return self.create_rc
        handle = self._alloc_handle()
        self.created_handles.append(handle)
        self._unwrap_ptr(prog_ptr).value = handle
        return 0

    def mcrtcCompileProgram(self, prog: ctypes.c_void_p, num_opts: int, opts: Any) -> int:
        assert prog.value, "mcrtcCompileProgram called with NULL program handle"
        self.last_compile_options = [opts[i].decode("utf-8") for i in range(num_opts)] if opts else []
        return self.compile_rc

    def mcrtcGetProgramLogSize(self, prog: ctypes.c_void_p, size_ptr: Any) -> int:
        assert prog.value
        if self.log_size_rc != 0:
            return self.log_size_rc
        self._unwrap_ptr(size_ptr).value = len(self.log_bytes)
        return 0

    def mcrtcGetProgramLog(self, prog: ctypes.c_void_p, buf: Any) -> int:
        assert prog.value
        self.log_calls += 1
        if self.log_rc != 0:
            return self.log_rc
        ctypes.memmove(buf, self.log_bytes, len(self.log_bytes))
        return 0

    def mcrtcGetBitcodeSize(self, prog: ctypes.c_void_p, size_ptr: Any) -> int:
        assert prog.value
        if self.bitcode_size_rc != 0:
            return self.bitcode_size_rc
        self._unwrap_ptr(size_ptr).value = len(self.bitcode_bytes)
        return 0

    def mcrtcGetBitcode(self, prog: ctypes.c_void_p, buf: Any) -> int:
        assert prog.value
        if self.bitcode_rc != 0:
            return self.bitcode_rc
        ctypes.memmove(buf, self.bitcode_bytes, len(self.bitcode_bytes))
        return 0

    def mcrtcDestroyProgram(self, prog_ptr: Any) -> int:
        handle = self._unwrap_ptr(prog_ptr).value
        if handle:
            self.destroyed_handles.append(handle)
        return self.destroy_rc

    def mcGetErrorName(self, rc: int) -> bytes:
        return f"mcError_{rc}".encode()

    def mcGetErrorString(self, rc: int) -> bytes:
        return f"mock error {rc}".encode()

    def mcModuleLoadData(self, mod_ptr: Any, data: Any) -> int:
        del data
        if self.load_module_rc != 0:
            return self.load_module_rc
        handle = self._alloc_handle()
        self.loaded_modules.append(handle)
        self._unwrap_ptr(mod_ptr).value = handle
        return 0

    def mcModuleGetFunction(self, fn_ptr: Any, mod: ctypes.c_void_p, name: bytes) -> int:
        del mod, name
        self._unwrap_ptr(fn_ptr).value = self._alloc_handle()
        return 0

    def mcModuleUnload(self, mod: ctypes.c_void_p) -> int:
        self.unloaded_modules.append(mod.value)
        return 0

    def mcModuleLaunchKernel(self, *args: Any) -> int:
        del args
        return 0


class _BindableMethod:
    """Wrapper allowing ctypes-style ``.argtypes``/``.restype`` attribute writes."""

    def __init__(self, fn: Any) -> None:
        self._fn = fn
        self.argtypes: list[Any] = []
        self.restype: Any = None

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        return self._fn(*args, **kwargs)


class _FakeCDLL:
    def __init__(self, impl: _FakeMCRTCLib) -> None:
        self._impl = impl

    def __getattr__(self, name: str) -> _BindableMethod:
        wrapper = _BindableMethod(getattr(self._impl, name))
        setattr(self, name, wrapper)
        return wrapper


_MISSING = object()


@pytest.fixture
def fake_mcrtc_env(monkeypatch: pytest.MonkeyPatch):
    """Load ``tilelang.contrib.mcrtc`` and MCRTC adapter modules against ``_FakeCDLL``.

    Initializes ``tilelang`` and ``tilelang.jit.adapter`` before patching
    ``ctypes.CDLL``, intercepts only ``libmcruntime.so``, and snapshots/restores
    both ``sys.modules`` entries and parent package attributes so no fake
    modules leak to subsequent tests in the same pytest worker.
    """
    # Ensure core packages and native libraries (libz3, libtvm, libtilelang)
    # initialize against the real ctypes.CDLL before intercepting libmcruntime.
    importlib.import_module("tilelang.contrib")
    importlib.import_module("tilelang.jit.adapter")

    impl = _FakeMCRTCLib()
    cdll = _FakeCDLL(impl)
    real_cdll = ctypes.CDLL

    def _fake_cdll(name: Any, *args: Any, **kwargs: Any) -> Any:
        if isinstance(name, (str, os.PathLike)) and os.fspath(name).endswith("libmcruntime.so"):
            return cdll
        return real_cdll(name, *args, **kwargs)

    monkeypatch.setattr(ctypes, "CDLL", _fake_cdll)

    mcrtc_mod_names = [
        "tilelang.contrib.mcrtc",
        "tilelang.jit.adapter.mcrtc",
        "tilelang.jit.adapter.mcrtc.driver",
        "tilelang.jit.adapter.mcrtc.libgen",
        "tilelang.jit.adapter.mcrtc.adapter",
        "tilelang.jit.adapter.mcrtc.wrapper",
        "tilelang.jit.adapter.mcrtc.kernel_cache",
    ]
    parent_attrs = [
        ("tilelang.contrib", "mcrtc"),
        ("tilelang.jit.adapter", "mcrtc"),
        ("tilelang.jit.adapter", "MCRTCKernelAdapter"),
    ]

    saved_modules = {name: sys.modules.get(name, _MISSING) for name in mcrtc_mod_names}
    saved_parent_attrs: list[tuple[str, str, Any]] = []
    for pkg_name, attr in parent_attrs:
        pkg = sys.modules.get(pkg_name)
        saved_parent_attrs.append((pkg_name, attr, getattr(pkg, attr, _MISSING) if pkg is not None else _MISSING))

    for mod_name in mcrtc_mod_names:
        sys.modules.pop(mod_name, None)

    try:
        mcrtc_mod = importlib.import_module("tilelang.contrib.mcrtc")
        yield impl, mcrtc_mod
    finally:
        for mod_name, original in saved_modules.items():
            if original is _MISSING:
                sys.modules.pop(mod_name, None)
            else:
                sys.modules[mod_name] = original
        for pkg_name, attr, original_attr in saved_parent_attrs:
            pkg = sys.modules.get(pkg_name)
            if pkg is None:
                continue
            if original_attr is _MISSING:
                if hasattr(pkg, attr):
                    delattr(pkg, attr)
            else:
                setattr(pkg, attr, original_attr)


def test_mcrtc_include_resolution_wheel_env_and_maca_home(
    fake_mcrtc_env: tuple[_FakeMCRTCLib, types.ModuleType],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: pathlib.Path,
):
    impl, mcrtc_mod = fake_mcrtc_env

    # 1. Explicit TL_TEMPLATE_PATH + MACA_HOME fallback (when MACA_PATH unset)
    custom_tpl = tmp_path / "custom_tpl_src"
    custom_tpl.mkdir()
    maca_home = tmp_path / "custom_maca_home"
    monkeypatch.setenv("TL_TEMPLATE_PATH", str(custom_tpl))
    monkeypatch.delenv("MACA_PATH", raising=False)
    monkeypatch.setenv("MACA_HOME", str(maca_home))

    bitcode = mcrtc_mod.compile_maca('extern "C" __global__ void k() {}')
    assert bitcode == impl.bitcode_bytes
    assert f"-I{custom_tpl}" in impl.last_compile_options
    assert f"-I{maca_home / 'include'}" in impl.last_compile_options
    assert impl.created_handles == impl.destroyed_handles

    # 2. Wheel layout: site-packages/tilelang/src (parents[1] / "src")
    monkeypatch.delenv("TL_TEMPLATE_PATH", raising=False)
    fake_pkg_file = tmp_path / "site-packages" / "tilelang" / "contrib" / "mcrtc.py"
    fake_pkg_file.parent.mkdir(parents=True)
    fake_pkg_file.write_text("", encoding="utf-8")
    wheel_src = tmp_path / "site-packages" / "tilelang" / "src"
    (wheel_src / "tl_templates").mkdir(parents=True)
    monkeypatch.setattr(mcrtc_mod, "__file__", str(fake_pkg_file))
    assert mcrtc_mod._resolve_tilelang_include() == wheel_src.resolve()


def test_mcrtc_error_handling_and_destroy_does_not_mask_compile_error(
    fake_mcrtc_env: tuple[_FakeMCRTCLib, types.ModuleType],
):
    impl, mcrtc_mod = fake_mcrtc_env

    # Version check
    assert mcrtc_mod.get_mcrtc_version() == (3, 10)
    impl.version_rc = 7
    with pytest.raises(RuntimeError, match="Failed to get MCRTC version"):
        mcrtc_mod.get_mcrtc_version()
    impl.version_rc = 0

    # Create failure
    impl.create_rc = 2
    with pytest.raises(RuntimeError, match="Failed to create program"):
        mcrtc_mod.compile_maca("void k() {}")
    assert impl.destroyed_handles == []
    impl.create_rc = 0

    # Compile failure + non-UTF-8 log + destroy failure must NOT mask compile RuntimeError
    impl.compile_rc = 5
    impl.log_bytes = b"error: invalid token \xff\xfe"
    impl.destroy_rc = 9
    with pytest.raises(RuntimeError, match=r"(?s)Compilation error.*invalid token"):
        mcrtc_mod.compile_maca("bad code", verbose=True)
    assert len(impl.destroyed_handles) == 1

    # Compile failure with log_size == 0 must skip mcrtcGetProgramLog
    impl.log_calls = 0
    impl.log_bytes = b""
    impl.destroy_rc = 0
    with pytest.raises(RuntimeError, match="Compilation error"):
        mcrtc_mod.compile_maca("bad code", verbose=True)
    assert impl.log_calls == 0

    # Compile failure with failing log-size fetch must STILL surface original compile error
    impl.log_size_rc = 8
    impl.destroy_rc = 0
    with pytest.raises(RuntimeError, match=r"(?s)Compilation error \(MCRTC_ERR_5\).*failed to get program log size"):
        mcrtc_mod.compile_maca("bad code", verbose=True)
    impl.log_size_rc = 0

    # Empty bitcode must raise RuntimeError
    impl.compile_rc = 0
    impl.bitcode_bytes = b""
    with pytest.raises(RuntimeError, match="empty bitcode"):
        mcrtc_mod.compile_maca("void k() {}")
    impl.bitcode_bytes = b"OK_BITCODE"

    # Destroy failure on successful compile raises RuntimeError even inside a caller's except block
    impl.destroy_rc = 11
    try:
        raise ValueError("outer caller exception")
    except ValueError:
        with pytest.raises(RuntimeError, match="Failed to destroy program"):
            mcrtc_mod.compile_maca("void k() {}")


def test_mcrtc_checks_remain_enforced_under_python_dash_o():
    """Verify ``python -O`` does not strip MCRTC error checks (previously ``assert``)."""
    script = f"""
import ctypes, importlib.util, pathlib, sys

class _FailFn:
    def __init__(self, rc):
        self._rc = rc
        self.argtypes = []
        self.restype = None
    def __call__(self, *args):
        return self._rc

class _FailCDLL:
    def __init__(self):
        self.mcrtcGetErrorString = _FailFn(b"BOOM")
        self.mcrtcVersion = _FailFn(3)
        self.mcrtcCreateProgram = _FailFn(4)
        self.mcrtcCompileProgram = _FailFn(0)
        self.mcrtcGetProgramLogSize = _FailFn(0)
        self.mcrtcGetProgramLog = _FailFn(0)
        self.mcrtcGetBitcodeSize = _FailFn(0)
        self.mcrtcGetBitcode = _FailFn(0)
        self.mcrtcDestroyProgram = _FailFn(0)

ctypes.CDLL = lambda _p: _FailCDLL()
spec = importlib.util.spec_from_file_location("mcrtc_under_test", {str(REPO_ROOT / "tilelang" / "contrib" / "mcrtc.py")!r})
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

assert not __debug__, "expected python -O"
for fn in (mod.get_mcrtc_version, lambda: mod.compile_maca("void k() {{}}")):
    try:
        fn()
    except RuntimeError:
        pass
    else:
        raise SystemExit("Expected RuntimeError under python -O")
"""
    proc = subprocess.run([sys.executable, "-O", "-c", script], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"python -O check failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"


def test_mcrtc_libgen_suffix_readonly_cache_flags_and_reload(
    fake_mcrtc_env: tuple[_FakeMCRTCLib, types.ModuleType],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: pathlib.Path,
):
    impl, _ = fake_mcrtc_env
    libgen_mod = importlib.import_module("tilelang.jit.adapter.mcrtc.libgen")

    # Parent directory intentionally contains both ".maca" and ".mcbin" substrings
    tricky_dir = tmp_path / "work.maca.mcbin.dir"
    tricky_dir.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(tricky_dir))

    gen = libgen_mod.MCRTCLibraryGenerator(target=None, verbose=False)
    gen.update_lib_code('extern "C" __global__ void k() {}')
    gen.update_host_func("_function_names = ['k']\ndef call(kernels, stream=0):\n    return 42\n")
    gen.assign_compile_flags(['-DMACRO=1 -I"/tmp/path with spaces"'])

    seen_verbose: list[bool] = []
    seen_options: list[list[str]] = []
    orig_compile_maca = libgen_mod.compile_maca

    def spy_compile_maca(code: str, options: list[str] | None = None, verbose: bool = False) -> bytes:
        seen_verbose.append(verbose)
        seen_options.append(list(options or []))
        return orig_compile_maca(code, options=options, verbose=verbose)

    monkeypatch.setattr(libgen_mod, "compile_maca", spy_compile_maca)
    gen.compile_lib()

    assert seen_verbose == [False]
    assert seen_options == [["-DMACRO=1", "-I/tmp/path with spaces"]]
    assert pathlib.Path(gen.srcpath).parent == tricky_dir
    assert pathlib.Path(gen.libpath).parent == tricky_dir
    assert pathlib.Path(gen.pypath).parent == tricky_dir
    assert gen.libpath.endswith(".mcbin")
    assert gen.pypath.endswith(".py")

    # Load from a read-only cache directory (no __pycache__ write allowed)
    ro_dir = tmp_path / "cache.mcbin.ro"
    ro_dir.mkdir()
    ro_lib = ro_dir / "kernel.mcbin"
    ro_py = ro_dir / "kernel.py"
    ro_lib.write_bytes(pathlib.Path(gen.libpath).read_bytes())
    ro_py.write_text(pathlib.Path(gen.pypath).read_text(encoding="utf-8"), encoding="utf-8")
    os.chmod(ro_dir, stat.S_IRUSR | stat.S_IXUSR | stat.S_IRGRP | stat.S_IXGRP | stat.S_IROTH | stat.S_IXOTH)
    try:
        gen.load_lib(str(ro_lib))
        first_handle = gen.module.value
        assert gen.pymodule.call({}) == 42
        assert not (ro_dir / "__pycache__").exists()

        # Reloading must unload the previously loaded GPU module handle
        gen.load_lib(str(ro_lib))
        second_handle = gen.module.value
        assert first_handle in impl.unloaded_modules
        assert second_handle != first_handle

        # Failed reload must leave previous module, libpath, and pymodule intact
        impl.load_module_rc = 42
        with pytest.raises(RuntimeError, match="mcModuleLoadData failed"):
            gen.load_lib(str(ro_lib))
        impl.load_module_rc = 0
        assert gen.module.value == second_handle
        assert gen.libpath == str(ro_lib)
        assert gen.pymodule.call({}) == 42
    finally:
        os.chmod(ro_dir, stat.S_IRWXU)
        gen.__del__()


def test_mcrtc_kernel_cache_suffix_only_replacement(
    fake_mcrtc_env: tuple[_FakeMCRTCLib, types.ModuleType],
    tmp_path: pathlib.Path,
):
    del fake_mcrtc_env
    cache_mod = importlib.import_module("tilelang.jit.adapter.mcrtc.kernel_cache")

    src_dir = tmp_path / "build.mcbin.stage"
    src_dir.mkdir()
    src_lib = src_dir / "temp_kernel.mcbin"
    src_py = src_dir / "temp_kernel.py"
    src_lib.write_bytes(b"MCBIN_BYTES")
    src_py.write_text("_function_names = ['k']\n", encoding="utf-8")

    cache_dir = tmp_path / "cache_entry"
    cache_dir.mkdir()

    cache = cache_mod.MCRTCKernelCache.__new__(cache_mod.MCRTCKernelCache)
    cache.logger = types.SimpleNamespace(debug=lambda *_a, **_k: None)
    fake_kernel = types.SimpleNamespace(adapter=types.SimpleNamespace(libpath=str(src_lib)))
    cache._save_so_cubin_to_disk(fake_kernel, str(cache_dir), verbose=False)

    assert (cache_dir / "kernel.py").read_text(encoding="utf-8") == "_function_names = ['k']\n"
    assert (cache_dir / "kernel.mcbin").read_bytes() == b"MCBIN_BYTES"

    bad_kernel = types.SimpleNamespace(adapter=types.SimpleNamespace(libpath=str(src_dir / "kernel.so")))
    with pytest.raises(ValueError, match=r"\.mcbin"):
        cache._save_so_cubin_to_disk(bad_kernel, str(cache_dir), verbose=False)


def test_mcrtc_adapter_from_database_dynamic_symbols_and_device_stream(
    fake_mcrtc_env: tuple[_FakeMCRTCLib, types.ModuleType],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: pathlib.Path,
):
    del fake_mcrtc_env
    from tvm import tirx

    adapter_mod = importlib.import_module("tilelang.jit.adapter.mcrtc.adapter")

    # 1. from_database must accept plain str and None for host_kernel_source
    cache_dir = tmp_path / "db.mcbin.dir"
    cache_dir.mkdir()
    lib_file = cache_dir / "kernel.mcbin"
    py_file = cache_dir / "kernel.py"
    lib_file.write_bytes(b"MCBIN")
    py_file.write_text("_function_names = ['k']\ndef call(kernels, *args, stream=0):\n    return None\n", encoding="utf-8")

    a_param = tirx.Var("A", "handle")
    m1 = tirx.Var("M", "int32")
    m2 = tirx.Var("M", "int32")
    b_param = tirx.Var("B", "handle")
    dtype_f32 = types.SimpleNamespace(bits=32, lanes=1)
    buf_a = types.SimpleNamespace(data=tirx.Var("A_data", "handle"), shape=[m1], strides=[], dtype=dtype_f32)
    buf_b = types.SimpleNamespace(data=tirx.Var("B_data", "handle"), shape=[m2], strides=[], dtype=dtype_f32)
    prim_func = types.SimpleNamespace(
        params=[a_param, b_param],
        buffer_map={a_param: buf_a, b_param: buf_b},
        attrs={"global_symbol": "main"},
    )
    fake_params = [
        types.SimpleNamespace(shape=[m1], torch_dtype=lambda: torch.float32),
        types.SimpleNamespace(shape=[m2], torch_dtype=lambda: torch.float32),
    ]
    monkeypatch.setattr(adapter_mod, "retrieve_func_from_module", lambda _mod: prim_func)
    monkeypatch.setattr(adapter_mod, "determine_target", lambda t: t)
    monkeypatch.setattr(adapter_mod, "Target", lambda t: t)

    for host_src in ("def call(): pass", None):
        adapter = adapter_mod.MCRTCKernelAdapter.from_database(
            params=fake_params,
            result_idx=[],
            target="maca",
            func_or_mod=types.SimpleNamespace(),
            host_kernel_source=host_src,
            device_kernel_source="void k() {}",
            kernel_lib_path=str(lib_file),
        )
        assert adapter.host_kernel_source == host_src
        # Both distinct Vars named "M" must be preserved in dynamic_symbolic_map
        assert m1 in adapter.dynamic_symbolic_map
        assert m2 in adapter.dynamic_symbolic_map
        assert adapter._resolve_dynamic_symbolic_value(m1, [torch.empty(5), torch.empty(9)]) == 5
        assert adapter._resolve_dynamic_symbolic_value(m2, [torch.empty(5), torch.empty(9)]) == 9
        # Name-only lookup with an unrelated Var("M") must raise KeyError on ambiguity
        with pytest.raises(KeyError, match="ambiguous"):
            adapter._lookup_dynamic_symbolic_candidates(tirx.Var("M", "int32"))

    # 2. _wrap_forward_from_prebuild_lib passes input tensor's CUDA device to current_stream
    seen_stream_devices: list[Any] = []
    forwarded_calls: list[tuple[tuple[Any, ...], int]] = []
    adapter._forward_from_prebuild_lib = lambda *args, stream: forwarded_calls.append((args, stream))

    class _FakeCudaTensor(torch.Tensor):
        @property
        def device(self) -> torch.device:
            return fake_cuda_dev

    fake_cuda_dev = torch.device("cuda", 1)
    t_a = torch.Tensor._make_subclass(_FakeCudaTensor, torch.empty(5))
    t_b = torch.Tensor._make_subclass(_FakeCudaTensor, torch.empty(9))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(
        torch.cuda,
        "current_stream",
        lambda dev=None: (seen_stream_devices.append(dev), types.SimpleNamespace(cuda_stream=0xBEEF))[1],
    )

    adapter._wrap_forward_from_prebuild_lib(t_a, t_b)
    assert seen_stream_devices == [fake_cuda_dev]
    assert len(forwarded_calls) == 1
    args, stream = forwarded_calls[0]
    assert args[2:] == (5, 9)
    assert stream == 0xBEEF

    # 3. Scalar-as-shape deduplication + sub-byte int4 stride scaling + result_idx output allocation
    out_param = tirx.Var("Out", "handle")
    in_param = tirx.Var("In", "handle")
    n_scalar = tirx.Var("N", "int32")
    s_dyn = tirx.Var("S", "int32")
    dtype_i4 = types.SimpleNamespace(bits=4, lanes=1)
    buf_out = types.SimpleNamespace(data=tirx.Var("Out_d", "handle"), shape=[n_scalar], strides=[], dtype=dtype_f32)
    buf_in = types.SimpleNamespace(data=tirx.Var("In_d", "handle"), shape=[n_scalar], strides=[s_dyn], dtype=dtype_i4)
    prim_func_strided = types.SimpleNamespace(
        params=[out_param, in_param, n_scalar],
        buffer_map={out_param: buf_out, in_param: buf_in},
        attrs={"global_symbol": "main"},
    )
    monkeypatch.setattr(adapter_mod, "retrieve_func_from_module", lambda _mod: prim_func_strided)

    adapter2 = adapter_mod.MCRTCKernelAdapter.__new__(adapter_mod.MCRTCKernelAdapter)
    adapter2.ir_module = types.SimpleNamespace()
    adapter2.params = [
        types.SimpleNamespace(shape=[n_scalar], torch_dtype=lambda: torch.float32),
        types.SimpleNamespace(shape=[n_scalar], torch_dtype=lambda: torch.int8),
        types.SimpleNamespace(shape=[], torch_dtype=lambda: None),
    ]
    adapter2.result_idx = [0]
    adapter2.param_dtypes = [torch.float32, torch.int8, None]
    adapter2.param_shapes = [[n_scalar], [n_scalar], []]
    adapter2.dynamic_symbolic_map = adapter2._process_dynamic_symbolic()
    forwarded2: list[tuple[tuple[Any, ...], int]] = []
    adapter2._forward_from_prebuild_lib = lambda *a, stream: forwarded2.append((a, stream))

    strided_in = torch.empty_strided((6,), (3,), dtype=torch.int8)
    out_tensor = adapter2._wrap_forward_from_prebuild_lib(strided_in, 6, stream=0)
    assert out_tensor.shape == (6,)
    assert len(forwarded2) == 1
    # Positional ABI: [out_tensor, strided_in, n_scalar=6, scaled_int4_stride=3*(8//4)=6]
    # Note n_scalar is NOT duplicated after primary args because it is an explicit scalar param.
    assert forwarded2[0][0][0] is out_tensor
    assert forwarded2[0][0][1] is strided_in
    assert forwarded2[0][0][2:] == (6, 6)
    assert forwarded2[0][1] == 0

    # 4. Disk-cache reload with detached deserialized KernelParam Vars on an output
    # whose shape shares a duplicate name ("M") with two distinct input Vars.
    c_param = tirx.Var("C", "handle")
    buf_c = types.SimpleNamespace(data=tirx.Var("C_data", "handle"), shape=[m1], strides=[], dtype=dtype_f32)
    prim_func_cached_out = types.SimpleNamespace(
        params=[a_param, b_param, c_param],
        buffer_map={a_param: buf_a, b_param: buf_b, c_param: buf_c},
        attrs={"global_symbol": "main"},
    )
    monkeypatch.setattr(adapter_mod, "retrieve_func_from_module", lambda _mod: prim_func_cached_out)
    deserialized_params = [
        types.SimpleNamespace(shape=[tirx.Var("M", "int32")], torch_dtype=lambda: torch.float32),
        types.SimpleNamespace(shape=[tirx.Var("M", "int32")], torch_dtype=lambda: torch.float32),
        types.SimpleNamespace(shape=[tirx.Var("M", "int32")], torch_dtype=lambda: torch.float32),
    ]
    adapter_cached = adapter_mod.MCRTCKernelAdapter.from_database(
        params=deserialized_params,
        result_idx=[2],
        target="maca",
        func_or_mod=types.SimpleNamespace(),
        host_kernel_source="def call(): pass",
        device_kernel_source="void k() {}",
        kernel_lib_path=str(lib_file),
    )
    assert adapter_cached.param_shapes[2][0] is m1
    forwarded_cached: list[tuple[tuple[Any, ...], int]] = []
    adapter_cached._forward_from_prebuild_lib = lambda *a, stream: forwarded_cached.append((a, stream))
    out_c = adapter_cached._wrap_forward_from_prebuild_lib(torch.empty(5), torch.empty(9), stream=0)
    assert out_c.shape == (5,)
    assert forwarded_cached[0][0][2] is out_c
    assert forwarded_cached[0][0][3:] == (5, 9)


def test_mcrtc_wrapper_var_identity_host_func_property_and_select(
    fake_mcrtc_env: tuple[_FakeMCRTCLib, types.ModuleType],
    monkeypatch: pytest.MonkeyPatch,
):
    del fake_mcrtc_env
    from tvm import tirx

    wrapper_mod = importlib.import_module("tilelang.jit.adapter.mcrtc.wrapper")
    driver_mod = importlib.import_module("tilelang.jit.adapter.mcrtc.driver")

    # Build a synthetic wrapper instance with colliding parameter names ("stream", "kernels")
    # and duplicate dynamic Var names ("M", "M") plus a Select expression in grid dim.
    a_param = tirx.Var("kernels", "handle")
    b_param = tirx.Var("stream", "handle")
    a_data = tirx.Var("kernels", "handle")
    b_data = tirx.Var("stream", "handle")
    flag_param = tirx.Var("ctypes", "int32")
    m1 = tirx.Var("M", "int32")
    m2 = tirx.Var("M", "int32")
    dev_m1 = tirx.Var("M_dev", "int32")

    buf_a = types.SimpleNamespace(data=a_data, shape=[m1], strides=[])
    buf_b = types.SimpleNamespace(data=b_data, shape=[m2], strides=[])
    prim_func = types.SimpleNamespace(
        params=[a_param, b_param, flag_param],
        buffer_map={a_param: buf_a, b_param: buf_b},
    )
    device_func = types.SimpleNamespace(params=[a_data, b_data, flag_param, dev_m1, m2])

    class _FakeIRModule(dict):
        def get_global_vars(self):
            return list(self.keys())

    wrapper = wrapper_mod.TLMCRTCSourceWrapper.__new__(wrapper_mod.TLMCRTCSourceWrapper)
    wrapper.mod = _FakeIRModule({"main": prim_func})
    wrapper.device_mod = {"k_main": device_func}
    wrapper._launched_function_names = ["k_main"]

    grid_x = tirx.Select(tirx.GT(flag_param, tirx.IntImm("int32", 0)), dev_m1, tirx.IntImm("int32", 1))
    smem_expr = tirx.Mul(m2, tirx.IntImm("int32", 4))
    func_infos = {
        "k_main": {
            "function_name": "k_main",
            "block_info": [tirx.IntImm("int32", 64), tirx.IntImm("int32", 1), tirx.IntImm("int32", 1)],
            "grid_info": [grid_x, tirx.IntImm("int32", 1), tirx.IntImm("int32", 1)],
            "dynamic_smem_buf": smem_expr,
            "function_params": [a_data, b_data, flag_param, m1, m2],
        }
    }

    py_src = wrapper.create_dispatch_func("", func_infos)
    wrapper.host_func = py_src
    assert getattr(wrapper, "host_func", None) == py_src
    assert wrapper.wrap() == {"host_func": py_src, "function_names": ["k_main"]}
    assert "T.Select" not in py_src
    assert "stream=0" in py_src

    # Verify update_lib_code can be called repeatedly without tripping over the str host_func property
    from tvm import ir as tvm_ir

    packed_call = tirx.Call(
        "int32",
        tvm_ir.Op.get("tirx.tvm_call_packed"),
        ["k_main", a_data, b_data, flag_param, m1, m2],
    )
    tir_host_func = types.SimpleNamespace(body=packed_call)
    wrapper.host_mod = _FakeIRModule({"main": tir_host_func})
    wrapper.function_names = ["k_main", "unused_helper"]
    wrapper.block_info = {"k_main": func_infos["k_main"]["block_info"]}
    wrapper.grid_info = {"k_main": func_infos["k_main"]["grid_info"]}
    wrapper.dynamic_smem_buf = {"k_main": smem_expr}
    wrapper.update_lib_code("/* src v1 */")
    first_generated = wrapper.host_func
    assert isinstance(first_generated, str)
    assert wrapper.wrap()["function_names"] == ["k_main"]
    wrapper.update_lib_code("/* src v2 */")
    assert wrapper.host_func == first_generated

    # Compile and execute the generated dispatcher to verify runtime launch arguments
    launched: list[tuple[Any, ...]] = []
    monkeypatch.setattr(
        driver_mod,
        "launch_kernel",
        lambda fn, grid, block, smem, stream, args: launched.append((fn, grid, block, smem, stream, [a.value for a in args])),
    )
    ns: dict[str, Any] = {}
    exec(compile(py_src, "<mcrtc_test>", "exec"), ns)

    fake_a = types.SimpleNamespace(data_ptr=lambda: 0x1110)
    fake_b = types.SimpleNamespace(data_ptr=lambda: 0x2220)
    ns["call"]({"k_main": "FN_HANDLE"}, fake_a, fake_b, 1, 7, 13)
    assert launched == [("FN_HANDLE", (7, 1, 1), (64, 1, 1), 52, 0, [0x1110, 0x2220, 1, 7, 13])]

    # Verify flag == 0 selects the else branch in grid_x and explicit stream passes through
    launched.clear()
    ns["call"]({"k_main": "FN_HANDLE"}, fake_a, fake_b, 0, 7, 13, stream=0xCAFE)
    assert launched == [("FN_HANDLE", (1, 1, 1), (64, 1, 1), 52, 0xCAFE, [0x1110, 0x2220, 0, 7, 13])]
