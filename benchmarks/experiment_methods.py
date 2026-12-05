"""Reference adapters. All device-side adaptation is inside measured operations."""
import ctypes
from pathlib import Path

import numpy as np

from shared_pipeline import Pipeline, pointer

ROOT = Path(__file__).resolve().parents[1]
NATIVE = ("full_sort", "hierarchical", "radix", "pytorch")
AVAILABLE = NATIVE + ("torch_raw", "radik_raw", "radik", "faiss_raw", "faiss")


class RadikLibrary:
    def __init__(self, path=ROOT / "build/libradik_reference.so"):
        self.lib = ctypes.CDLL(str(path))
        p, i = ctypes.c_void_p, ctypes.c_int
        self.lib.radik_workspace_bytes.argtypes = [i, i, i]
        self.lib.radik_workspace_bytes.restype = ctypes.c_size_t
        self.lib.radik_select.argtypes = [p, p, p, p, i, i, i, p]
        self.lib.radik_select.restype = i
        self.lib.radik_error.restype = ctypes.c_char_p
        self.lib.experiment_l2_bytes.argtypes = [i]
        self.lib.experiment_l2_bytes.restype = i


class RawSelector:
    def __init__(self, backend, logits, k, stream, radik_library):
        import torch
        self.backend, self.logits, self.k = backend, logits, k
        self.B, self.V = logits.shape
        self.stream = stream
        self.scores = torch.empty((self.B, k), dtype=torch.float32, device=logits.device)
        self.ids = torch.empty((self.B, k), dtype=torch.int64 if backend == "torch" else torch.int32,
                               device=logits.device)
        self.workspace_bytes = 0
        if backend == "radik":
            self.library = radik_library
            self.workspace_bytes = self.library.lib.radik_workspace_bytes(self.B, self.V, k)
            self.work = torch.empty(self.workspace_bytes, dtype=torch.uint8, device=logits.device)
        elif backend == "faiss":
            self.faiss = ctypes.CDLL(str(ROOT / "build/libfaiss_reference.so"))
            p, i = ctypes.c_void_p, ctypes.c_int
            self.faiss.faiss_select.argtypes = [p, p, p, i, i, i, p]
            self.faiss.faiss_select.restype = i

    def select(self):
        import torch
        if self.backend == "torch":
            torch.topk(self.logits, self.k, dim=1, largest=True, sorted=True,
                       out=(self.scores, self.ids))
        elif self.backend == "radik":
            status = self.library.lib.radik_select(
                pointer(self.logits), pointer(self.scores), pointer(self.ids), pointer(self.work),
                self.B, self.V, self.k, ctypes.c_void_p(self.stream.cuda_stream))
            if status:
                raise RuntimeError(self.library.lib.radik_error().decode())
        else:
            status = self.faiss.faiss_select(pointer(self.logits), pointer(self.scores),
                pointer(self.ids), self.B, self.V, self.k, ctypes.c_void_p(self.stream.cuda_stream))
            if status:
                raise RuntimeError(f"Faiss CUDA error {status}")


def validate_raw(raw, scores, ids, k, expected_scores=None):
    """Allow any boundary-tie IDs, but require exact sorted values and valid unique IDs."""
    raw, scores, ids = np.asarray(raw), np.asarray(scores), np.asarray(ids)
    if scores.shape != (len(raw), k) or ids.shape != scores.shape:
        raise ValueError("Wrong raw Top-k output shape")
    if not np.issubdtype(ids.dtype, np.integer) or np.any(ids < 0) or np.any(ids >= raw.shape[1]):
        raise ValueError("Invalid raw Top-k original IDs")
    if any(len(set(row.tolist())) != k for row in ids):
        raise ValueError("Duplicate raw Top-k IDs")
    # The runner already has an independent CPU-sort answer for this window.
    # Reuse it instead of sorting all B*V inputs again for every raw backend.
    expected = -np.sort(-raw, axis=1)[:, :k] if expected_scores is None else expected_scores
    if not np.array_equal(scores, expected):
        raise ValueError("Incorrect sorted raw Top-k scores")
    if not np.array_equal(scores, np.take_along_axis(raw, ids, axis=1)):
        raise ValueError("Raw Top-k scores do not match original IDs")


class ExperimentMethod:
    def __init__(self, name, library, radik_library, logits, randoms, k, stream, timing):
        if name not in AVAILABLE:
            raise ValueError(f"Unknown method {name}")
        if name.startswith("radik") and timing == "graph":
            raise ValueError("Official RadiK synchronizes with the host: use --timing eager for ALL compared methods")
        self.name, self.logits, self.randoms = name, logits, randoms
        self.raw_only = name.endswith("_raw")
        self.pipeline = None
        self.raw = None
        if name in NATIVE:
            self.pipeline = Pipeline(library, name, logits, randoms, k, 1., stream)
        else:
            backend = name.removesuffix("_raw")
            self.raw = RawSelector(backend, logits, k, stream, radik_library)
            if not self.raw_only:
                self.pipeline = Pipeline(library, "pytorch", logits, randoms, k, 1., stream)
                adapter = self.pipeline.selector
                raw_selector = self.raw
                raw_scores, raw_ids = adapter.raw_scores, adapter.raw_ids

                def raw_topk():
                    raw_selector.select()
                    raw_scores.copy_(raw_selector.scores)
                    raw_ids.copy_(raw_selector.ids)

                # Reuse the same boundary repair and canonicalization as PyTorch.
                adapter.raw_topk = raw_topk
        self.workspace_bytes = (self.pipeline.workspace_bytes if self.pipeline else 0)
        if self.raw is not None:
            self.workspace_bytes += self.raw.workspace_bytes
            if self.pipeline is not None:
                # External outputs are copied into the canonical adapter's buffers.
                self.workspace_bytes += sum(t.numel()*t.element_size()
                                            for t in (self.raw.scores, self.raw.ids))

    def memory_footprint(self):
        """Per-method explicit buffers, not allocator reservation or hardware traffic."""
        selected = self.raw if self.raw_only else self.pipeline
        score_bytes = selected.scores.numel()*selected.scores.element_size()
        id_bytes = selected.ids.numel()*selected.ids.element_size()
        input_bytes = self.logits.numel()*self.logits.element_size()
        sampler_bytes = 0 if self.raw_only else sum(t.numel()*t.element_size() for t in (
            self.randoms, self.pipeline.probabilities, self.pipeline.cdf, self.pipeline.sampled_ids))
        return dict(selection_score_bytes=score_bytes, selection_id_bytes=id_bytes,
                    selection_output_bytes=score_bytes+id_bytes,
                    selection_index_bytes=selected.ids.element_size(),
                    explicit_selection_bytes=input_bytes+score_bytes+id_bytes+self.workspace_bytes,
                    sampler_buffer_bytes=sampler_bytes)

    def operation(self, scope):
        if self.raw_only:
            if scope != "selection":
                raise ValueError("Raw Top-k does not satisfy the shared sampler's canonical contract")
            return self.raw.select
        return self.pipeline.select if scope == "selection" else self.pipeline.pipeline

    @property
    def scopes(self):
        return ("selection",) if self.raw_only else ("selection", "pipeline")


def reference_versions():
    return dict(radik_commit="c934b15d45655bec1cf4fdc4fcb04ba4f31511cf",
                radik_scaling=False, radik_packing=True,
                faiss_version="1.7.3", faiss_commit="19f7696deedc93615c3ee0ff4de22284b53e0243",
                faiss_algorithm="BlockSelect", faiss_threads=128)
