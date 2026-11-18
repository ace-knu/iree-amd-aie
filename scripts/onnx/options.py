"""iree-compile options for running an ONNX model on amd-aie, grouped by function.

DEVICES holds, per device, the `compile` flags (iree-compile) that declare it
and the `run` flags (iree-run-module) that open it; `{symbol}` is filled with
the device symbol (`d<index>_` + the name with '-' as '_'). A model is placed on the devices
picked with --devices, in that order. The CPU (local-host) comes first: it
runs the host code and is the default (lead) device; the accelerators after it
take contraction/conv dispatches (and max pooling with --pool accel)
round-robin in the listed order.
Every OPTIONS group holds either fixed `flags` (always passed) or user options,
each a map of choice -> flags. To add, remove or change a device or an option,
edit this file only. A flag that only works around a current gap is marked with
a `# workaround:` comment; remove it once the gap is fixed.
"""

import os

PEANO_INSTALL_DIR = os.environ.get("PEANO_INSTALL_DIR", "/workspace/llvm-aie")

# Device names are <driver>-<target>, so another NPU or GPU gets its own entry.
DEVICES = {
    "amdxdna-npu4": {
        "compile": [
            "--iree-hal-target-device={symbol}=amdxdna",
            "--iree-amdaie-target-device=npu4",
            f"--iree-amd-aie-peano-install-dir={PEANO_INSTALL_DIR}",
            # Core stack: 1 KB (the default) is too small for a contraction
            # whose epilogue calls helpers (GELU, two requantizations).
            "--iree-amdaie-stack-size=2048",
        ],
        "run": [
            "--device=amdxdna",
        ],
    },
    "vulkan-gfx1150": {
        "compile": [
            "--iree-hal-target-device={symbol}=vulkan",
            # Required: without it iree-compile silently targets a generic
            # baseline instead of gfx1150.
            "--iree-vulkan-target=gfx1150",
        ],
        "run": [
            "--device=vulkan",
        ],
    },
    "local-host": {
        "compile": [
            "--iree-hal-target-device={symbol}=local",
            "--iree-hal-local-target-device-backends=llvm-cpu",
            "--iree-llvmcpu-target-cpu=host",
        ],
        "run": [
            "--device=local-task",
        ],
    },
}

# Devices of a model by default, and of its accuracy reference (which uses the
# same options otherwise, with numeric f32).
DEFAULT_DEVICES = ["local-host", "amdxdna-npu4"]
REFERENCE_DEVICES = ["local-host"]

OPTIONS = {
    # Model-level transforms before dispatch formation.
    "graph": {
        "flags": [
            "--iree-preprocessing-pass-pipeline="
            "builtin.module(iree-preprocessing-convert-conv-to-channels-last)",
            "--iree-global-opt-use-im2col-for-convs",
            # Fold a transpose into the consumer contraction's indexing map
            # (upstream -O3 default) instead of into the producer's store.
            "--iree-opt-aggressively-propagate-transposes",
            # NHWC max pooling, like the convs, so the transposes around each
            # pool cancel (an NCHW pool on the CPU reads through one).
            "--iree-amdaie-pooling-channels-last",
        ],
    },
    # How ops are grouped into dispatches.
    "dispatch": {
        "flags": [
            # workaround: address_patch cannot carry a runtime weight offset.
            "--iree-flow-enable-executable-deduplication=false",
        ],
    },
    # User choice: ukernel and vectorization.
    "vector": {
        "ukernel": {
            "none": [
                "--iree-amdaie-enable-ukernels=none",
            ],
            "all": [
                "--iree-amdaie-enable-ukernels=all",
            ],
            # Only the quantized GELU epilogue (int8 FC1) as a ukernel.
            "gelu": [
                "--iree-amdaie-enable-ukernels=gelu",
            ],
        },
        "vectorize": {
            "off": [
                "--iree-amdaie-enable-vectorization-passes=false",
            ],
            "on": [
                "--iree-amdaie-enable-vectorization-passes=true",
            ],
        },
    },
    # User choice: what f32 contraction inputs are converted to.
    "numeric": {
        "numeric": {
            "f32": [],
            "bf16": [
                "--iree-amdaie-demote-contraction-inputs-to-bf16",
            ],
        },
    },
    # User choice: whether max pooling runs on the CPU or, like contractions,
    # round-robin on the accelerators. On an accelerator each pooling is its own
    # dispatch, which costs more than the pooling itself on the CPU.
    "placement": {
        # User choice: root placement. `contraction`: before dispatch
        # formation, a contraction with a matmul instruction on the NPU is
        # placed there (the rest stays on the CPU), and its dispatch takes the
        # elementwise ops the NPU can run. `off`: dispatches with a
        # contraction/conv go to the accelerators after dispatch formation.
        "root": {
            "contraction": [
                "--iree-amdaie-root-placement=contraction",
                # A bias in a contraction's accumulator (an im2col conv)
                # becomes an elementwise add, which the root K-fold folds
                # into K. The Flow-phase fold of `off` takes named matmuls
                # only, and root placement leaves generic contractions.
                "--iree-global-opt-detach-elementwise-through-reshape",
                # A reshape of parallel dims between a contraction and its
                # epilogue moves through the contraction, so they share one
                # dispatch. It turns named matmuls into generics, which the
                # Flow-phase fold of `off` does not take, so only here.
                "--iree-dispatch-creation-parallel-dim-reshape-movement",
            ],
            "off": [],
        },
        # User choice, with --root contraction: which elementwise ops an NPU
        # contraction dispatch takes. `elementwise`: all of them. `cheap`: not
        # those with a transcendental math op (erf, exp, tanh, ...), which the
        # NPU runs as scalar code: a GELU after FC1 then runs on the CPU.
        "epilogue": {
            "elementwise": [
                "--iree-amdaie-root-placement-npu-fusion=elementwise",
            ],
            "cheap": [
                "--iree-amdaie-root-placement-npu-fusion=cheap-elementwise",
            ],
        },
        "pool": {
            "cpu": [],
            "accel": [
                "--iree-amdaie-accelerate-pooling",
            ],
        },
    },
}

# Default choice of each user option.
DEFAULTS = {
    "ukernel": "all",
    "vectorize": "off",
    "numeric": "f32",
    "pool": "cpu",
    "root": "contraction",
    "epilogue": "elementwise",
}


def user_options():
    """Returns {option name: [choices]} over all groups."""
    return {name: list(choices)
            for group in OPTIONS.values()
            for name, choices in group.items() if name != "flags"}


def check(selected, devices):
    """Returns an error message for an unsupported combination, else None."""
    if devices[0] != "local-host":
        return ("local-host must be the first device: the CPU runs the host "
                "code and is the lead device")
    # workaround: bf16 contractions fail to compile for the GPU; use f32.
    if selected.get("numeric") == "bf16" and any(d.startswith("vulkan-") for d in devices):
        return "--numeric bf16 is not supported with a vulkan device; use f32"
    if selected.get("pool") == "accel" and devices == ["local-host"]:
        return "--pool accel needs an accelerator device"
    # Root placement puts only contractions on the NPU.
    if selected.get("pool") == "accel" and selected.get("root") != "off":
        return "--pool accel needs --root off"
    if selected.get("epilogue") == "cheap" and selected.get("root") != "contraction":
        return "--epilogue cheap needs --root contraction"
    return None


def device_symbol(index, device):
    # iree-compile orders named devices by symbol name, and the placement
    # round-robin follows that order, so the index prefix keeps it equal to the
    # --devices order (a single digit: at most 10 devices).
    return f"d{index}_" + device.replace("-", "_")


def compile_flags(selected, devices):
    """Returns the iree-compile flags for `selected` ({option name: choice})
    on `devices` (names in DEVICES; the first is the default device)."""
    flags = []
    for index, device in enumerate(devices):
        flags += [f.format(symbol=device_symbol(index, device))
                  for f in DEVICES[device]["compile"]]
    flags.append(f"--iree-hal-default-device={device_symbol(0, devices[0])}")
    for group in OPTIONS.values():
        for name, value in group.items():
            flags += value if name == "flags" else value[selected[name]]
    return flags


def run_flags(devices):
    """Returns the iree-run-module flags that open `devices`, in order."""
    return [f for device in devices for f in DEVICES[device]["run"]]
