"""Where the networks run: the CPU (the default) or an NVIDIA GPU (onnxruntime's CUDA provider).

    pip install onnxruntime-gpu onnx          # in place of onnxruntime; CUDA 12 and cuDNN 9, e.g. PyTorch's own
    python -m depth_registration FOLDER --out placements.json --device cuda

The coordinate network is shipped with its linear layers quantized to 8 bits (a third of the file size, and faster
on a CPU). The CUDA provider has no kernels for those operators, so the first GPU run writes a float copy of the
graph beside the model (float_stage_a.onnx: the same 8-bit weights as floats, weight x its scale, activations left
unquantized) and runs that. Nothing is downloaded or retrained. The float copy's coordinates differ from the CPU
file's by a few micrometers per cell (the activations' 8-bit rounding is gone), so GPU and CPU placements agree
closely but not to the last bit. The placement's "depth" record names the device.

`device`: "cpu", "cuda" (an error if the GPU cannot be used) or "auto" (the GPU when it can be used, else the CPU).
"""
from __future__ import annotations

import collections
import os
import threading
from pathlib import Path

DEVICES = ("cpu", "cuda", "auto")
_LOCK = threading.Lock()
_CUDA = {}                     # gpu id -> None (usable) or the reason it is not
_PRELOADED = [False]


def _ort():
    import onnxruntime as ort
    if not _PRELOADED[0]:
        _PRELOADED[0] = True
        if "CUDAExecutionProvider" in ort.get_available_providers() and hasattr(ort, "preload_dlls"):
            try:                # CUDA / cuDNN from the nvidia-* wheels or an installed PyTorch
                import contextlib
                import io
                with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                    ort.preload_dlls()
            except Exception:
                pass
    return ort


def gpu_id() -> int:
    return int(os.environ.get("DEPTH_GPU", "0"))


def float_graph(src) -> Path:
    """The float copy of a quantized graph (see the module's text), made once and kept beside it."""
    src = Path(src)
    dst = src.with_name("float_" + src.name)
    if dst.exists() and dst.stat().st_mtime >= src.stat().st_mtime:
        return dst
    try:
        import onnx
        from onnx import helper, numpy_helper
    except ImportError as e:
        raise RuntimeError("DEPTH on a GPU needs the onnx package once, to write the float copy of the network: "
                           "pip install onnx") from e
    import numpy as np
    m = onnx.load(str(src))
    g = m.graph
    init = {i.name: i for i in g.initializer}
    made = {o: n for n in g.node for o in n.output}
    used = collections.defaultdict(list)
    for n in g.node:
        for i in n.input:
            used[i].append(n)
    drop, swap, new_init = set(), {}, []
    for k, n in enumerate([n for n in g.node if n.op_type == "MatMulInteger"]):
        # DynamicQuantizeLinear(x) -> MatMulInteger(xq, W8, zp, 0) -> Cast -> Mul(x_scale * w_scale)  =>  MatMul(x, W8 * w_scale)
        a, b, _, bzp = n.input
        dq, cast = made[a], used[n.output[0]][0]
        mul = used[cast.output[0]][0]
        smul = made[[i for i in mul.input if i != cast.output[0]][0]]
        if not (dq.op_type == "DynamicQuantizeLinear" and cast.op_type == "Cast" and mul.op_type == "Mul"
                and smul.op_type == "Mul" and len(used[n.output[0]]) == 1 and len(used[cast.output[0]]) == 1
                and int(numpy_helper.to_array(init[bzp])) == 0):
            raise RuntimeError(f"{src.name}: a quantized layer of an unexpected form ({n.name})")
        wsc = numpy_helper.to_array(init[[i for i in smul.input if i != dq.output[1]][0]]).astype(np.float32)
        W = numpy_helper.to_array(init[b]).astype(np.float32) * wsc
        new_init.append(numpy_helper.from_array(W.astype(np.float32), f"float{k}_W"))
        swap[id(n)] = helper.make_node("MatMul", [dq.input[0], f"float{k}_W"], [mul.output[0]], name=f"float{k}_MatMul")
        drop |= {id(dq), id(cast), id(mul), id(smul)}
    nodes = [swap.get(id(n), n) for n in g.node if id(n) not in drop]
    del g.node[:]
    g.node.extend(nodes)
    need = {i for n in g.node for i in n.input}
    keep = [i for i in g.initializer if i.name in need]
    del g.initializer[:]
    g.initializer.extend(keep + new_init)
    left = {n.op_type for n in g.node} & {"DynamicQuantizeLinear", "MatMulInteger", "ConvInteger", "QLinearConv",
                                           "QLinearMatMul"}
    if left:
        raise RuntimeError(f"{src.name}: quantized operators left after conversion: {sorted(left)}")
    onnx.checker.check_model(m)
    try:
        part = dst.with_name(dst.name + f".{os.getpid()}.part")
        onnx.save(m, str(part))
    except OSError:             # a models folder not to be written in: kept with the user's temporary files instead
        import tempfile
        dst = Path(tempfile.gettempdir()) / f"depth_float_{src.stat().st_size}_{int(src.stat().st_mtime)}_{src.name}"
        if dst.exists():
            return dst
        part = dst.with_name(dst.name + f".{os.getpid()}.part")
        onnx.save(m, str(part))
    os.replace(part, dst)       # whole or not at all (worker processes may write it at the same time)
    return dst


def _try_cuda(ort):
    """None if a CUDA session can be made here, else the reason."""
    gid = gpu_id()
    with _LOCK:
        if gid in _CUDA:
            return _CUDA[gid]
        why = None
        if "CUDAExecutionProvider" not in ort.get_available_providers():
            why = ("this onnxruntime has no CUDA provider (install onnxruntime-gpu in place of onnxruntime; "
                   "it needs CUDA 12 and cuDNN 9)")
        else:
            try:
                import numpy as np
                from onnx import TensorProto, helper
                x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1])
                y = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1])
                m = helper.make_model(helper.make_graph([helper.make_node("Relu", ["x"], ["y"])], "t", [x], [y]),
                                      opset_imports=[helper.make_opsetid("", 13)], ir_version=8)
                so = ort.SessionOptions()
                so.log_severity_level = 4
                s = ort.InferenceSession(m.SerializeToString(), so,
                                         providers=[("CUDAExecutionProvider", {"device_id": str(gid)})])
                if s.get_providers()[0] != "CUDAExecutionProvider":
                    why = "onnxruntime could not start its CUDA provider (CUDA 12 / cuDNN 9 libraries not found?)"
                else:
                    s.run(None, {"x": np.zeros(1, np.float32)})
            except ImportError:
                why = "the onnx package is missing (pip install onnx)"
            except Exception as e:      # no driver, no such GPU, libraries of another CUDA version, ...
                why = f"onnxruntime could not start its CUDA provider: {str(e).splitlines()[0][:200]}"
        _CUDA[gid] = why
        return why


def resolve(device: str) -> str:
    """"cpu" or "cuda" for a device setting; "cuda" raises if the GPU cannot be used, "auto" falls back."""
    device = (device or "cpu").lower()
    if device not in DEVICES:
        raise ValueError(f"device must be one of {DEVICES}, not {device!r}")
    if device == "cpu":
        return "cpu"
    why = _try_cuda(_ort())
    if why is None:
        return "cuda"
    if device == "cuda":
        raise RuntimeError("DEPTH cannot run on the GPU: " + why)
    return "cpu"


def likely(device: str) -> str:
    """resolve() without starting the GPU: "cuda" when asked for, or when "auto" finds a CUDA provider installed
    (for choosing the number of processes before any network is loaded)."""
    device = (device or "cpu").lower()
    if device == "auto":
        import onnxruntime as ort
        return "cuda" if "CUDAExecutionProvider" in ort.get_available_providers() else "cpu"
    return "cuda" if device == "cuda" else "cpu"


def cuda_available() -> bool:
    return resolve("auto") == "cuda"


def session(path, threads: int = 0, device: str = "cpu", fixed_shape: bool = True, quantized: bool = False):
    """An onnxruntime session for a model file on the device (already resolved: "cpu" or "cuda"). `quantized`: the
    file holds 8-bit layers, so the GPU runs its float copy. `fixed_shape`: every input has the same shape, so
    cuDNN's fastest convolution is searched for once (else chosen by rule: a search per new shape costs more than
    it saves)."""
    ort = _ort()
    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    so.inter_op_num_threads = 1
    if device != "cuda":
        return ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])
    if quantized:
        path = float_graph(path)
    so.intra_op_num_threads = 1         # the GPU does the work; idle CPU threads only spin
    so.log_severity_level = 3
    opts = {"device_id": str(gpu_id()), "cudnn_conv_algo_search": "HEURISTIC"}
    s = ort.InferenceSession(str(path), so, providers=[("CUDAExecutionProvider", opts), "CPUExecutionProvider"])
    if s.get_providers()[0] != "CUDAExecutionProvider":
        raise RuntimeError("DEPTH cannot run on the GPU: onnxruntime fell back to the CPU")
    return s
