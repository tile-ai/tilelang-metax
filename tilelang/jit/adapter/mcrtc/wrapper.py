"""MCRTC Source Wrapper for TileLang.

Generates Python runtime code for launching MACA kernels compiled via MCRTC.
"""

from __future__ import annotations

import textwrap
from typing import Any, ClassVar

from tvm import IRModule
from tvm.target import Target
from tvm.tirx.stmt_functor import post_order_visit

from tilelang import tvm as tvm
from tilelang.jit.adapter.utils import pythonic_expr
from tilelang.jit.adapter.wrapper import TLCUDASourceWrapper


PREDEFINED_HOST_FUNC_PY = """from tilelang.jit.adapter.mcrtc.driver import launch_kernel
import ctypes

_function_names = {0}

def call({1}):
{2}
"""


KERNEL_LAUNCH_FUNC_PY = """launch_kernel(
    kernels['{0}'],
    ({1}, {2}, {3}),
    ({4}, {5}, {6}),
    {7},
    stream,
    [{8}],
)
"""


class TLMCRTCSourceWrapper(TLCUDASourceWrapper):
    """MCRTC backend wrapper that generates Python kernel launch code."""

    _TYPE_MAP: ClassVar[dict[str, str]] = {
        "float32": "ctypes.c_float",
        "float16": "ctypes.c_uint16",
        "bfloat16": "ctypes.c_uint16",
        "float8_e4m3": "ctypes.c_uint8",
        "float8_e4m3fn": "ctypes.c_uint8",
        "float8_e5m2": "ctypes.c_uint8",
        "float64": "ctypes.c_double",
        "int64": "ctypes.c_int64",
        "uint64": "ctypes.c_uint64",
        "int32": "ctypes.c_int32",
        "uint32": "ctypes.c_uint32",
        "bool": "ctypes.c_bool",
        "int8": "ctypes.c_int8",
        "uint8": "ctypes.c_uint8",
        "int16": "ctypes.c_int16",
        "uint16": "ctypes.c_uint16",
        "uchar": "ctypes.c_uint8",
    }

    _generated_host_func: str | None = None

    def __init__(
        self,
        scheduled_ir_module: IRModule,
        source: str,
        target: Target,
        device_mod: IRModule | None = None,
        host_mod: IRModule | None = None,
        pass_configs: dict[str, Any] | None = None,
    ):
        self._launched_function_names: list[str] = []
        super().__init__(scheduled_ir_module, source, target, device_mod, host_mod, pass_configs)

    @property
    def host_func(self):
        """Override parent's host_func to return generated Python launch code."""
        if self._generated_host_func is not None:
            return self._generated_host_func
        return super().host_func

    @host_func.setter
    def host_func(self, value):
        """Store generated Python launch code."""
        self._generated_host_func = value

    def _pythonic_expr(
        self,
        expr: tvm.tirx.PrimExpr,
        var_name_map: dict[tvm.tirx.Var, str] | None = None,
    ) -> str:
        active_map = var_name_map if var_name_map is not None else getattr(self, "_argument_names", None)
        return pythonic_expr(
            expr,
            self._TYPE_MAP,
            ignore_cast=True,
            floor_div_op="//",
            expression_style="python",
            var_name_map=active_map,
        )

    def _collect_function_args(self) -> list[dict[str, Any]]:
        """Keep the adapter's positional ABI, naming inputs by Var identity."""
        self._argument_names: dict[tvm.tirx.Var, str] = {}
        function_args: list[dict[str, Any]] = []

        def append(var: tvm.tirx.Var, arg_type: str):
            if var in self._argument_names:
                return
            # Avoid user parameter names that can collide with wrapper locals
            # (kernels, stream, ctypes) or duplicate Var name hints.
            name = f"_tl_arg_{len(function_args)}"
            self._argument_names[var] = name
            function_args.append({"name": name, "type": arg_type, "var": var})

        for param in self.prim_func.params:
            if param in self.prim_func.buffer_map:
                append(self.prim_func.buffer_map[param].data, "ctypes.c_void_p")
            elif isinstance(param, tvm.tirx.Var):
                append(param, self._lookup_type(param.dtype))
            else:
                raise ValueError(f"Parameter {param} is not in the buffer map of the primary function.")

        # Shapes precede strides, matching MCRTCKernelAdapter's runtime ABI.
        for field in ("shape", "strides"):
            for param in self.prim_func.params:
                if param in self.prim_func.buffer_map:
                    for value in getattr(self.prim_func.buffer_map[param], field):
                        if isinstance(value, tvm.tirx.Var):
                            append(value, self._lookup_type(value.dtype))
        return function_args

    def _collect_kernel_call_args(
        self,
        function_params: list[Any],
        function_args: list[dict[str, Any]],
    ) -> list[tuple[str, str]]:
        """Resolve call-site arguments by Var identity instead of regex parsing."""
        by_var = {arg["var"]: arg for arg in function_args}
        call_args: list[tuple[str, str]] = []
        for param in function_params:
            if param in by_var:
                arg = by_var[param]
                value = arg["name"]
                if arg["type"] == "ctypes.c_void_p":
                    value += ".data_ptr()"
                call_args.append((value, arg["type"]))
            elif str(param.dtype) != "handle":
                call_args.append((self._pythonic_expr(param), self._lookup_type(param.dtype)))
            else:
                raise ValueError(f"Cannot resolve MCRTC kernel argument by identity: {param}")
        return call_args

    def create_dispatch_func(self, code: str, function_informations: dict[str, dict]) -> str:
        """Generate a Python function that packs arguments and launches MACA kernels."""
        del code
        function_args = self._collect_function_args()
        def_args = ", ".join(["kernels", *[arg["name"] for arg in function_args], self.get_stream_type()["name"]])
        kernel_launch_code = ""

        for function_name, function_info in function_informations.items():
            block_info = function_info["block_info"]
            grid_info = function_info["grid_info"]
            dynamic_smem_buf = function_info["dynamic_smem_buf"]
            function_params = function_info["function_params"]

            call_args = self._collect_kernel_call_args(function_params, function_args)
            # Launch extents may reference device Vars whose identities differ
            # from host Vars; bind them for this call site without mutating
            # sibling kernels' bindings.
            kernel_var_map = dict(self._argument_names)
            if self.device_mod is not None and function_name in self.device_mod:
                for device_param, host_param in zip(self.device_mod[function_name].params, function_params, strict=True):
                    if str(device_param.dtype) != "handle":
                        kernel_var_map[device_param] = f"({self._pythonic_expr(host_param)})"

            arg_values = ", ".join(f"{arg_type}({arg_name})" for arg_name, arg_type in call_args)
            shared_mem = self._pythonic_expr(dynamic_smem_buf, kernel_var_map) if dynamic_smem_buf is not None else "0"

            kernel_launch_code += KERNEL_LAUNCH_FUNC_PY.format(
                function_name,
                self._pythonic_expr(grid_info[0], kernel_var_map),
                self._pythonic_expr(grid_info[1], kernel_var_map),
                self._pythonic_expr(grid_info[2], kernel_var_map),
                self._pythonic_expr(block_info[0], kernel_var_map),
                self._pythonic_expr(block_info[1], kernel_var_map),
                self._pythonic_expr(block_info[2], kernel_var_map),
                shared_mem,
                arg_values,
            )

        body = kernel_launch_code.strip() or "pass"
        return PREDEFINED_HOST_FUNC_PY.format(
            repr(list(function_informations.keys())),
            def_args,
            textwrap.indent(body, "    "),
        )

    def update_lib_code(self, code: str):
        """Update MACA source code and generate the Python host dispatcher."""
        self.lib_code = code
        function_informations = {}
        tir_host_func = super().host_func

        for function_name in self.function_names:
            if function_name not in self.block_info or function_name not in self.grid_info:
                continue
            if self.device_mod is None:
                raise RuntimeError("Device IRModule is required to generate MCRTC launch code.")
            if function_name not in self.device_mod:
                raise ValueError(f"Function {function_name} was not found in the device module.")

            device_func = self.device_mod[function_name]
            kernel_params_count = len(device_func.params)
            function_params = None

            def visitor(node, fn=function_name, param_count=kernel_params_count):
                nonlocal function_params
                if not isinstance(node, tvm.tirx.Call):
                    return
                if not (hasattr(node, "op") and node.op == tvm.ir.Op.get("tirx.tvm_call_packed")):
                    return

                args = node.args
                if not args or args[0] != fn:
                    return
                if len(args) < 1 + param_count:
                    raise RuntimeError(f"Kernel call for {fn} requires {param_count} arguments, but only {len(args) - 1} were found.")
                function_params = args[1 : 1 + param_count]

            post_order_visit(tir_host_func.body, visitor)
            if function_params is None:
                raise ValueError(f"Cannot find packed call arguments for kernel {function_name}.")

            function_informations[function_name] = {
                "function_name": function_name,
                "block_info": self.block_info[function_name],
                "grid_info": self.grid_info[function_name],
                "dynamic_smem_buf": self.dynamic_smem_buf[function_name],
                "function_params": function_params,
            }

        self._launched_function_names = list(function_informations.keys())
        self.function_names = list(self._launched_function_names)
        self.host_func = self.create_dispatch_func(code, function_informations)
        return self.lib_code

    def wrap(self):
        return {
            "host_func": self.host_func,
            "function_names": list(self._launched_function_names),
        }

    def get_stream_type(self) -> dict[str, str]:
        return {"name": "stream=0", "type": "int"}
