"""Cache conditioning and correctness shared by latency and profiler entrypoints."""
import numpy as np
from experiment_methods import validate_raw
from shared_comparison_utils import assert_unchanged, validate_output


class CacheConditioner:
    def __init__(self, device, l2_bytes, minimum_mib=64):
        import torch
        if l2_bytes <= 0:
            raise ValueError("Cannot query device L2 size; cache experiment requires a valid CUDA device")
        self.bytes = max(minimum_mib * 1024**2, 4 * l2_bytes)
        self.buffer = torch.zeros((self.bytes + 3) // 4, dtype=torch.int32, device=device)

    def prepare(self, policy, operation):
        if policy == "warm":
            operation()
        elif policy == "evict":
            self.buffer.add_(1)
        else:
            raise ValueError(f"Unknown cache policy {policy}")


def validate_method(method, expected, raw, u, stream, operation=None, scope="pipeline"):
    if method.raw_only:
        (operation or method.raw.select)()
        stream.synchronize()
        validate_raw(raw, method.raw.scores.cpu().numpy(), method.raw.ids.cpu().numpy(),
                     method.raw.k, expected["scores"])
    else:
        (operation or method.pipeline.pipeline)()
        if operation is not None and scope == "selection":
            method.pipeline.sample()
        stream.synchronize()
        validate_output(expected, method.pipeline.snapshot(), u)
    assert_unchanged(method.logits.cpu().numpy(), raw, "Input logits")
    assert_unchanged(method.randoms.cpu().numpy(), u, "Uniform inputs")


def measure(operations, stream, conditioner, policy, warmup, repetitions, calls, seed):
    import torch
    import time
    for op in operations.values():
        for _ in range(warmup):
            op()
    stream.synchronize()
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record(stream)
    end.record(stream)
    end.synchronize()
    rng = np.random.default_rng(seed)
    samples = {key: dict(event_us=[], wall_us=[]) for key in operations}
    keys = list(operations)
    for _ in range(repetitions):
        for index in rng.permutation(len(keys)):
            key = keys[index]
            op = operations[key]
            conditioner.prepare(policy, op)
            # Conditioning is excluded from both measurements. Host wall time includes
            # event overhead and final synchronization; CUDA event time is the primary metric.
            stream.synchronize()
            begin = time.perf_counter_ns()
            start.record(stream)
            op()
            end.record(stream)
            end.synchronize()
            samples[key]["wall_us"].append((time.perf_counter_ns()-begin)/1000/calls)
            samples[key]["event_us"].append(start.elapsed_time(end)*1000/calls)
    return samples
