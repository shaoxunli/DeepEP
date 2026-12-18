"""Interrupt a live EP4 Global Clos operation with torch_npu, one phase per torchrun.

Use dedicated, disposable devices. See docs/machine_backends.md for the test build,
isolation contract and external timeout. Never use the stopped EP for coordination.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
import json
import os
import sys
import time
import traceback
from typing import NamedTuple


class Window(NamedTuple):
    point: int
    sequence: int
    submitted: int
    completed: int

    def matches(self, words, *, drained=False):
        """Both complements must match. Even a partial exit invalidates the hit."""
        stamp = [self.point, self.sequence, ~self.point, ~self.sequence]
        return list(words) == stamp + (stamp if drained else [0] * 4)


# Point numbers match StopPoint in common/recovery.h. A cached or combine
# notify does not block Host submission of the following communication ticket.
PHASES = (
    "idle",
    "notify_sync",
    "notify_tail",
    "barrier",
    "cached_notify",
    "combine_notify",
    "dispatch_quiet",
    "cached_quiet",
    "combine_quiet",
    "dispatch_split",
    "dispatch_tail",
    "combine_tail",
)
REUSABLE = {"idle", "notify_tail", "dispatch_tail", "combine_tail"}


def window_for(phase, rank, base):
    first, second = base + 1, base + 2
    if phase == "idle":
        return Window(5, second, second, second)
    if phase == "notify_sync":
        return Window(1, first, first, base)
    if phase == "notify_tail":
        return Window(2, first, first, first)
    if phase in ("barrier", "cached_notify", "combine_notify"):
        return Window(8 if rank == 0 else 9, first, first if phase == "barrier" else second, base)
    if phase in ("dispatch_quiet", "cached_quiet"):
        return Window(3, second, second, first)
    if phase == "dispatch_split" and rank == 0:
        return Window(4, second, second, first)
    if phase in ("dispatch_split", "dispatch_tail"):
        return Window(5, second, second, second)
    if phase == "combine_quiet":
        return Window(6, second, second, first)
    if phase == "combine_tail":
        return Window(7, second, second, second)
    raise ValueError(phase)


def stop_and_restart(npu, device, gather, emit):
    """Never restart a rank while a peer is still stopping."""
    for name in ("stop_device", "restart_device"):
        start = time.monotonic()
        try:
            if name == "stop_device":
                result = npu.stop_device(device)
                ok = type(result) is int and result == 0
            else:
                result = npu.restart_device(device, rebuild_all_resources=False)
                ok = result is None or (type(result) is int and result == 0)
            outcome = dict(ok=ok, result=repr(result))
        except Exception as exc:
            outcome = dict(ok=False, error=repr(exc))
        emit(name, elapsed_ms=1000 * (time.monotonic() - start), **outcome)
        outcomes = gather(outcome)
        if not all(item["ok"] for item in outcomes):
            raise RuntimeError(f"{name} failed or returned an unknown result: {outcomes}")


def submit_and_freeze(buf, cfg, rank, warm, phase, target, read):
    import torch
    from deep_ep.errors import NotifyWaitAborted
    import test_multi_buffer as checks

    def freeze_in_window():
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            words = read()
            if target.matches(words) or any(words[4:]):
                break
            time.sleep(0.0002)
        buf.freeze(1)

    if phase == "idle":
        # Positive control: allow the device to write BOTH stamps before stop.
        # Catch builds that cannot publish the exit marker, even on success.
        out = checks.dispatch(buf, cfg, rank, -2.0)
        checks.check_dispatch(out, cfg, rank, -2.0)
        torch.npu.synchronize()
        buf.freeze(1)
        return out
    if phase.startswith("notify_"):
        # Only this path blocks the Host in mapped notify. Freeze from a
        # second Host thread, then join before stopping the local device.
        with ThreadPoolExecutor(max_workers=1) as pool:
            callback = pool.submit(freeze_in_window)
            try:
                out = checks.dispatch(buf, cfg, rank, -2.0)
            except NotifyWaitAborted:
                out = None
            callback.result()
            return out

    if phase == "barrier":
        pending = buf.barrier()
    elif phase.startswith("combine_"):
        options = {"num_sms": cfg.num_aiv, "async_with_compute_stream": True}
        if cfg.api == "v1":
            options = {"config": checks.Config(cfg.num_aiv), "async_finish": True}
        pending = buf.combine(warm[0], warm[3], topk_weights=warm[2], **options)
    else:
        handle = warm[3] if phase.startswith("cached_") else None
        pending = checks.dispatch(buf, cfg, rank, -2.0, handle=handle)
    freeze_in_window()
    return pending


def run(args):
    import torch
    import torch.distributed as dist
    import torch_npu

    from deep_ep.errors import NotifyWaitAborted
    from ep4_fast_recovery import ep4_case
    import test_multi_buffer as checks

    rank, device = int(os.environ["RANK"]), int(os.environ["LOCAL_RANK"])
    phase = args.phase
    if not all(callable(getattr(torch_npu.npu, name, None)) for name in ("stop_device", "restart_device")):
        raise RuntimeError("this torch_npu does not expose stop_device and restart_device")

    def emit(event, **values):
        record = dict(api=args.api, phase=phase, rank=rank, device=device, event=event, time_ns=time.time_ns())
        print(json.dumps({**record, **values}), flush=True)

    torch.npu.set_device(device)
    # No HCCL or SHMEM traffic for failure detection, recovery votes or verdicts.
    dist.init_process_group("gloo", timeout=timedelta(seconds=90))
    control = dist.new_group(list(range(4)), backend="gloo", timeout=timedelta(seconds=30))

    def gather(value):
        results = [None] * 4
        dist.all_gather_object(results, value, group=control)
        return results

    def inconclusive(verdict, **details):
        emit(verdict, **details)
        dist.barrier(group=control)
        # Never finalize an untrusted domain. The disposable worker owns
        # all references until process exit.
        os._exit(2)

    cfg, create, check_pair = ep4_case(args.api, dist.group.WORLD, rank)
    buf = create(enable_fast_recovery=True, combine_notify=True)
    native = buf._native
    address, stream = native.get_workspace_ptr(), buf.get_comm_stream()
    stream_address = stream.npu_stream
    generation = buf._recovery.generation
    warm = check_pair(buf, 0.0)
    torch.npu.synchronize()
    # V2 has an additional initialization barrier. Warm-up ran three pairs.
    target = window_for(phase, rank, int(args.api == "v2") + 6)
    if not hasattr(native, "_test_stop_probe"):
        raise RuntimeError("rebuild Host and kernels with -DDEEPEP_TEST_STOP_DEVICE")
    if any(native._test_stop_probe(target.point)):
        raise RuntimeError("stop probe did not start empty")

    def read():
        return native._test_stop_probe(0)

    def hit(words):
        return target.matches(words, drained=phase == "idle")

    emit("armed", target=target._asdict(), workspace=address, stream=stream_address, generation=generation)
    dist.barrier(group=control)
    pending = submit_and_freeze(buf, cfg, rank, warm, phase, target, read)
    # Except for the idle control, never synchronize or wait on the device before stop.
    before = read()
    host_ok = not phase.startswith("notify_") or pending is None
    if not all(gather(hit(before) and host_ok)):
        inconclusive("MISSED", before=before, host_ok=host_ok)
    emit("before_stop", marker=before, notify_host_aborted=phase.startswith("notify_"))
    stop_and_restart(torch_npu.npu, device, gather, emit)
    after = read()
    emit("after_restart", marker=after)
    if not all(gather(hit(after))):
        inconclusive("MISSED", after=after)

    # Neither Gloo nor a successful restart proves that old peer writes
    # stopped, or that the original memory, queues and links survived.
    certified = all(gather(args.confirm_fenced_and_preserved))
    if not certified:
        untrusted_reuse = buf.resume(control, old_accesses_stopped=False, resources_preserved=False)
        if any(gather(untrusted_reuse)):
            raise AssertionError("untrusted device admitted to recovery")
        inconclusive("INCONCLUSIVE", reason="external guarantees unavailable", reused=False)

    torch.npu.synchronize()
    final = read()
    if not all(gather(hit(final))):
        inconclusive("MISSED", after_sync=final)
    # A stopped task may have been replayed on restart. Check the exact
    # ticket and the notify wait state before letting anyone attempt reuse.
    state = buf.get_recovery_state()
    emit("frozen", state=state, marker=final)
    valid = (
        state["rank"] == rank
        and state["size"] == 4
        and state["generation"] == generation
        and state["recovery_id"] == 1
        and state["submitted_seq"] == target.submitted
        and state["completed_seq"] == target.completed
        and state["notify_host_pending"] == phase.startswith("notify_")
        and native.get_workspace_ptr() == address
        and stream.npu_stream == stream_address
        and torch.npu.current_device() == device
    )
    # A rejection must be attributable to the expected gap, not a different
    # group, incarnation or operation order.
    signatures = gather((generation, state["order_digest"], state["submitted_seq"]) if valid else None)
    if None in signatures or len(set(signatures)) != 1:
        raise AssertionError(f"unexpected recovery state or resource identity: {signatures}")
    start = time.monotonic()
    reused = buf.resume(control, old_accesses_stopped=True, resources_preserved=True)
    emit("resume", reused=reused, elapsed_ms=1000 * (time.monotonic() - start))
    if gather(reused) != [phase in REUSABLE] * 4:
        raise AssertionError("unexpected or inconsistent EP4 reuse decision")
    if not reused:
        # Test a local guard. A broken guard must not submit an old-domain barrier.
        try:
            buf.get_comm_stream()
        except NotifyWaitAborted:
            pass
        else:
            raise AssertionError("refused Buffer is no longer frozen")
        dist.barrier(group=control)
        buf.abort_local()
        verdict = "PASS_REFUSED"
    else:
        if (
            buf._native is not native
            or native.get_workspace_ptr() != address
            or buf.get_comm_stream() is not stream
            or stream.npu_stream != stream_address
        ):
            raise AssertionError("recovery replaced the runtime, workspace or communication stream")
        try:
            checks.dispatch(buf, cfg, rank, handle=warm[3])
        except ValueError as exc:
            expected = "current V1 handle" if args.api == "v1" else "different ElasticBuffer"
            if expected not in str(exc):
                raise
        else:
            raise AssertionError("old handle accepted")
        dist.barrier(group=control)
        for delta in (4.0, 8.0):
            start = time.monotonic()
            check_pair(buf, delta)
            torch.npu.synchronize()
            emit("golden_pass", delta=delta, elapsed_ms=1000 * (time.monotonic() - start))
        dist.barrier(group=control)
        buf.destroy()
        verdict = "PASS_REUSED"

    del pending
    dist.barrier(group=control)
    dist.destroy_process_group(control)
    dist.destroy_process_group()
    emit(verdict, reused=reused)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--api", choices=("v1", "v2"), default="v2")
    parser.add_argument("--phase", choices=PHASES, required=True)
    parser.add_argument("--exclusive-devices", action="store_true", help="allow real stop on four dedicated test NPUs")
    parser.add_argument(
        "--confirm-fenced-and-preserved",
        action="store_true",
        help="platform guarantees no old access after stop and survival of original context, memory, streams and links",
    )
    args = parser.parse_args()
    if not args.exclusive_devices or os.environ.get("WORLD_SIZE") != "4" or os.environ.get("LOCAL_WORLD_SIZE") != "4":
        parser.error("requires --exclusive-devices and torchrun --standalone --nproc-per-node=4")
    if args.api == "v1" and args.phase == "barrier":
        parser.error("V1 barrier is Host blocking, use --phase combine_notify")
    os.environ["DEEPEP_CLOS_NOTIFY_HOST_POLL"] = "1"
    os.environ.pop("DEEPEP_TEST_CANCEL_NOTIFY", None)
    os.environ.pop("DEEPEP_TEST_DROP_DISPATCH_ACK", None)
    try:
        run(args)
    except Exception:
        traceback.print_exc()
        sys.stderr.flush()
        # Do not unwind into an implicit collective after a failed device call.
        os._exit(1)


if __name__ == "__main__":
    main()
