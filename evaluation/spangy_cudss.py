# cuDSS bindings for double-precision sparse solves on CUDA tensors.

import ctypes as ct
import os
from pathlib import Path
import sys

import torch


class CuDSS:
    def __init__(self, path=None):
        filename = "cudss64_0.dll" if os.name == "nt" else "libcudss.so.0"
        path = path or os.getenv("CUDSS_LIBRARY")
        if path is None:
            subdir = "bin" if os.name == "nt" else "lib"
            roots = (Path(__file__).parent / ".spangy_cuda", *sys.path)
            candidates = (Path(root) / "nvidia" / "cu13" / subdir / filename for root in roots)
            path = next((p for p in candidates if p.is_file()), filename)
        self.path = Path(path)
        try:
            self.lib = ct.CDLL(str(path))
        except OSError as exc:
            raise RuntimeError(
                "Install nvidia-cudss-cu13==0.8.0.10 or pass --cudss-library."
            ) from exc

        pointer, integer, long = ct.c_void_p, ct.c_int, ct.c_int64
        size, out = ct.c_size_t, ct.POINTER(pointer)
        signatures = {
            "Create": [out],
            "Destroy": [pointer],
            "ConfigCreate": [out],
            "ConfigDestroy": [pointer],
            "DataCreate": [pointer, out],
            "DataDestroy": [pointer, pointer],
            "DataGet": [pointer, pointer, integer, pointer, size, ct.POINTER(size)],
            "MatrixCreateCsr": [
                out,
                long,
                long,
                long,
                pointer,
                pointer,
                pointer,
                pointer,
                integer,
                integer,
                integer,
                integer,
                integer,
                integer,
            ],
            "MatrixCreateDn": [out, long, long, long, pointer, integer, integer],
            "MatrixDestroy": [pointer],
            "SetStream": [pointer, pointer],
            "Execute": [pointer, integer, pointer, pointer, pointer, pointer, pointer],
        }
        for name, args in signatures.items():
            function = getattr(self.lib, "cudss" + name)
            function.argtypes = args
            function.restype = integer

    def call(self, name, *args):
        status = getattr(self.lib, "cudss" + name)(*args)
        if status:
            raise RuntimeError(f"cuDSS {name} returned status {status}")


class SparseSolver:
    def __init__(self, api, rows, cols, *, complex_values=False):
        # Keep the sparse pattern fixed so later factorizations can reuse its analysis.
        if rows.device.type != "cuda" or cols.device != rows.device:
            raise ValueError("cuDSS requires CUDA CSR indices on one device")
        if rows.dtype != torch.int32 or cols.dtype != torch.int32:
            raise ValueError("This cuDSS binding uses int32 CSR indices")
        self.api, self.rows, self.cols = api, rows, cols
        self.stream = torch.cuda.current_stream(rows.device)
        self.handle = self.config = self.data = self.a = self.x = self.b = None
        self.n = n = rows.numel() - 1
        data_type = 5 if complex_values else 1  # CUDA_C_64F, CUDA_R_64F
        dtype = torch.complex128 if complex_values else torch.float64
        self.values = torch.empty(cols.numel(), device=rows.device, dtype=dtype)
        self.rhs = torch.empty(n, device=rows.device, dtype=dtype)
        self.solution = torch.empty_like(self.rhs)
        try:
            self.handle = self._create("Create")
            api.call("SetStream", self.handle, self.stream.cuda_stream)
            self.config = self._create("ConfigCreate")
            self.data = self._create("DataCreate", self.handle, output_last=True)
            # Use symmetric factorization for real matrices.
            self.a = self._create(
                "MatrixCreateCsr",
                n,
                n,
                cols.numel(),
                rows.data_ptr(),
                None,
                cols.data_ptr(),
                self.values.data_ptr(),
                10,
                10,
                data_type,
                0 if complex_values else 1,
                0,
                0,
            )
            self.x = self._create("MatrixCreateDn", n, 1, n, self.solution.data_ptr(), data_type, 0)
            self.b = self._create("MatrixCreateDn", n, 1, n, self.rhs.data_ptr(), data_type, 0)
            self.analyzed = False
        except Exception:
            self.close()
            raise

    def _create(self, name, *args, output_last=False):
        # cuDSS creation calls differ in where they expect the output pointer.
        ptr = ct.c_void_p()
        args = (*args, ct.byref(ptr)) if output_last else (ct.byref(ptr), *args)
        self.api.call(name, *args)
        return ptr

    def _execute(self, phase):
        self.api.call("Execute", self.handle, phase, self.config, self.data, self.a, self.x, self.b)

    def factor(self, values):
        # Analyze the sparsity pattern once, then refactor when the values change.
        self.values.copy_(values)
        if not self.analyzed:
            self._execute(3)  # analysis
            self.analyzed = True
        self._execute(4)  # numerical factorization

    def info(self):
        result = ct.c_int()
        written = ct.c_size_t()
        self.api.call(
            "DataGet",
            self.handle,
            self.data,
            0,
            ct.byref(result),
            ct.sizeof(result),
            ct.byref(written),
        )
        if result.value:
            raise RuntimeError(f"cuDSS factorization reported pivot {result.value}")

    def negative_eigenvalues(self):
        # The real symmetric factorization gives the number of negative eigenvalues.
        counts = (ct.c_int * 2)()
        written = ct.c_size_t()
        self.api.call(
            "DataGet", self.handle, self.data, 3, counts, ct.sizeof(counts), ct.byref(written)
        )
        if sum(counts) != self.n:
            raise RuntimeError("Singular shifted Laplace–Beltrami operator")
        return counts[1]

    def solve(self, rhs):
        # The next solve overwrites this output buffer; copy it if it must be kept.
        self.rhs.copy_(rhs)
        self._execute(1008)  # all six solve phases
        return self.solution

    def close(self):
        # Wait for CUDA work to finish before releasing the native handles.
        self.stream.synchronize()
        for matrix in (self.b, self.x, self.a):
            if matrix is not None:
                self.api.call("MatrixDestroy", matrix)
        if self.data is not None:
            self.api.call("DataDestroy", self.handle, self.data)
        if self.config is not None:
            self.api.call("ConfigDestroy", self.config)
        if self.handle is not None:
            self.api.call("Destroy", self.handle)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
