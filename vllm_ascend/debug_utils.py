#
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# This file is a part of the vllm-ascend project.

import os
import logging
from collections import defaultdict
from contextlib import contextmanager
import threading

import torch

_debug_loggers: dict[int, logging.Logger] = {}
_logging_lock = threading.Lock()

_base_dir = os.path.join(os.getcwd(), "debug")
if not os.path.exists(_base_dir):
    os.makedirs(_base_dir, exist_ok=True)


def get_rank_debug_logger(rank: int | None = None) -> logging.Logger:
    if rank is None:
        rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
    if rank not in _debug_loggers:
        with _logging_lock:
            if rank not in _debug_loggers:
                lg = logging.getLogger(f"vllm_ascend.debug.rank{rank}")
                lg.setLevel(logging.INFO)
                log_filepath = os.path.join(_base_dir, f"vllm_debug_rank_{rank}.log")
                handler = logging.FileHandler(log_filepath, mode="a")
                handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s", datefmt="%m-%d %H:%M:%S"))
                lg.addHandler(handler)
                lg.propagate = False
                _debug_loggers[rank] = lg
    return _debug_loggers[rank]


def _build_vllm_custom_logger() -> logging.Logger:
    lg = logging.getLogger("vllm_ascend.debug.custom")
    lg.setLevel(logging.INFO)
    log_filepath = os.path.join(os.getcwd(), f"vllm_custom.log")
    handler = logging.FileHandler(log_filepath, mode="a")
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s", datefmt="%m-%d %H:%M:%S"))
    lg.addHandler(handler)
    lg.propagate = False
    return lg


_vllm_custom_logger = _build_vllm_custom_logger()


def get_vllm_custom_logger() -> logging.Logger:
    global _vllm_custom_logger, _logging_lock
    if _vllm_custom_logger is None:
        with _logging_lock:
            if _vllm_custom_logger is None:
                _vllm_custom_logger = _build_vllm_custom_logger()
    return _vllm_custom_logger



# added by taotianyi at 2026-06-22, for debug purpose
def is_section_profile_enabled() -> bool:
    # return os.getenv("VLLM_ASCEND_DEBUG_PROFILE", "0") == "1" and hasattr(torch, "npu")
    return True


# Per-section NPU timing profiler.
class _SectionProfiler:
    def __init__(self) -> None:
        # name -> list of (start_event, end_event)
        self._events: dict[str, list[tuple]] = defaultdict(list)

    @contextmanager
    def section(self, name: str):
        # No-op when disabled, or while torch.compile is tracing (recording an
        # NPU event there would force a graph break).
        if not is_section_profile_enabled() or torch.compiler.is_compiling():
            yield
            return
        start = torch.npu.Event(enable_timing=True)
        end = torch.npu.Event(enable_timing=True)
        start.record()
        try:
            yield
        finally:
            end.record()
            self._events[name].append((start, end))

    def reset(self) -> None:
        self._events.clear()

    def summarize(self) -> dict[str, tuple[float, int]]:
        if not self._events:
            return {}
        torch.npu.synchronize()
        result: dict[str, tuple[float, int]] = {}
        for name, pairs in self._events.items():
            total_ms = 0.0
            for start_event, end_event in pairs:
                total_ms += start_event.elapsed_time(end_event)
            result[name] = (total_ms, len(pairs))
        return result


_section_profiler = _SectionProfiler()


def profile_section(name: str):
    """Context manager that accumulates NPU time for `name` until summarized."""
    return _section_profiler.section(name)


def log_section_profile(prefix: str = "", rank: int | None = None) -> None:
    """Synchronize, log accumulated per-section timing, then reset.

    Should be called once per forward step. Safe to call unconditionally; it is
    a no-op when profiling is disabled or nothing was recorded.
    """
    if not is_section_profile_enabled():
        return
    if rank is None:
        return
    summary = _section_profiler.summarize()
    _section_profiler.reset()
    if not summary:
        return
    parts = [
        f"{name}={total_ms:.2f}ms(n={count})"
        for name, (total_ms, count) in sorted(summary.items(), key=lambda kv: -kv[1][0])
    ]
    get_rank_debug_logger(rank).debug("section profile %s: %s", prefix, " ".join(parts))
