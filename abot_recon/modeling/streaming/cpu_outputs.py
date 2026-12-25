"""Stream single-frame predictions to ordinary CPU tensors via a pinned ring."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import torch


@torch.inference_mode()
def _store(ready, transfers):
    # Do not touch pinned memory until the D2H DMA has finished.
    ready.synchronize()
    for target, staging in transfers:
        target.copy_(staging)


class AsyncCPUOutputs:
    """Bound GPU and pinned storage independently of sequence length.

    Use as a context manager. Slots are reused only after the CPU writer
    completes. The writer receives no GPU tensor references.
    """

    def __init__(self, frames: int, dense_indices: list[int] | None):
        self.frames = frames
        self.dense = frames if dense_indices is None else len(set(dense_indices))
        self.result = {}
        self.counts = {}
        self.stream = None
        self.slots = [{} for _ in range(4)]
        self.pending = [None] * len(self.slots)
        self.index = 0

    def __enter__(self):
        self.writer = ThreadPoolExecutor(max_workers=1, thread_name_prefix="abot-output")
        return self

    def __exit__(self, *exc):
        self.writer.shutdown(wait=True)

    def append(self, pred):
        slot = self.index % len(self.slots)
        self.index += 1
        if self.pending[slot] is not None:
            self.pending[slot].result()
        buffers = self.slots[slot]
        transfers = []
        sources = []
        for key, value in pred.items():
            if value is None:
                self.result.setdefault(key, None)
                continue
            if not value.is_cuda or value.shape[1] != 1:
                raise ValueError("expected a single CUDA frame per output")
            if self.stream is None:
                self.stream = torch.cuda.Stream(device=value.device)
            if key not in self.result:
                n = self.frames if key == "camera_poses" else self.dense
                self.result[key] = torch.empty(
                    (value.shape[0], n, *value.shape[2:]), dtype=value.dtype, device="cpu"
                )
                self.counts[key] = 0
            if key not in buffers:
                buffers[key] = torch.empty(
                    value.shape, dtype=value.dtype, device="cpu", pin_memory=True
                )
            dst = self.result[key].narrow(1, self.counts[key], 1)
            self.counts[key] += 1
            transfers.append((dst, buffers[key]))
            # Snapshot on the producer stream. This also handles strided world
            # points and graph outputs overwritten in-place by the next replay.
            sources.append(value.detach().clone(memory_format=torch.contiguous_format))

        if sources:
            self.stream.wait_stream(torch.cuda.current_stream(self.stream.device))
            with torch.cuda.stream(self.stream):
                for src, (_, staging) in zip(sources, transfers):
                    staging.copy_(src, non_blocking=True)
                    src.record_stream(self.stream)
                ready = self.stream.record_event()
            self.pending[slot] = self.writer.submit(_store, ready, transfers)

    def finish(self):
        for future in self.pending:
            if future is not None:
                future.result()
        for key, count in self.counts.items():
            if count != self.result[key].shape[1]:
                raise RuntimeError(f"incomplete CPU output for {key}")
        return self.result
