"""Interrupt a live EP4 Global Clos operation with torch_npu, one phase per torchrun.

Use dedicated, disposable devices. See docs/machine_backends.md for the test build,
isolation contract and external timeout. Never use the stopped EP for coordination.

On four isolated, restartable test devices, run outside torchrun:
    python tests/clos/source/ep4_stop_device.py --exclusive-devices --experimental-resume --suite results

This experiment supplies the two external preconditions as hypotheses to the
real resume call. A successful run cannot certify DMA isolation or link health.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
import json
import os
from pathlib import Path
import subprocess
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


def run_suite(output):
    """A separate disposable EP per window. Both idle controls must pass first."""
    output.mkdir(parents=True, exist_ok=False)
    for phase in PHASES:
        for api in ("v2", "v1"):
            if phase == "barrier" and api == "v1":
                continue
            case = output / f"{api}-{phase}"
            case.mkdir()
            print(f"Starting {case}", flush=True)
            command = [
                "timeout",
                "-k",
                "15s",
                "240s",
                sys.executable,
                "-m",
                "torch.distributed.run",
                "--standalone",
                "--nproc-per-node=4",
                "--max-restarts=0",
                str(Path(__file__).resolve()),
                "--api",
                api,
                "--phase",
                phase,
                "--exclusive-devices",
                "--experimental-resume",
                "--rank-logs",
                str(case),
            ]
            with (case / "launcher.log").open("x", encoding="utf-8") as log:
                subprocess.run(command, check=True, stdout=log, stderr=subprocess.STDOUT)

            # Check actual receipts as well as the launcher exit code. Never
            # advance on a missing rank, a skipped vote or partial golden checks.
            counts = []
            for rank in range(4):
                path = case / f"rank-{rank}.jsonl"
                events = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
                counts.append(verify_evidence(events, api, phase, rank))
            print(f"Verified {case} (submitted, completed)={counts} {events[-1]['event']}", flush=True)


def verify_evidence(events, api, phase, rank):
    expected_reuse = phase in REUSABLE
    verdict = "EXPERIMENTAL_PASS_REUSED" if expected_reuse else "EXPERIMENTAL_PASS_REFUSED"
    if (
        not events
        or events[-1]["event"] != verdict
        or any((e["api"], e["phase"], e["rank"], e["mode"]) != (api, phase, rank, "experimental") for e in events)
    ):
        raise RuntimeError(f"missing or unexpected verdict for {api} {phase} rank {rank}")
    device_calls = [(e["event"], e["ok"]) for e in events if e["event"] in ("stop_device", "restart_device")]
    if device_calls != [("stop_device", True), ("restart_device", True)]:
        raise RuntimeError(f"incomplete stop/restart for {api} {phase} rank {rank}")
    states = [e["state"] for e in events if e["event"] == "frozen"]
    votes = [e["reused"] for e in events if e["event"] == "resume"]
    handles = [e["old_handle_rejected"] for e in events if e["event"] == "reuse_checked"]
    golden = [e["delta"] for e in events if e["event"] == "golden_pass"]
    counts = [(s["submitted_seq"], s["completed_seq"]) for s in states]
    target = window_for(phase, rank, int(api == "v2") + 6)
    if (
        counts != [(target.submitted, target.completed)]
        or votes != [expected_reuse]
        or handles != ([True] if expected_reuse else [])
        or (not expected_reuse and events[-1].get("frozen") is not True)
        or golden != ([4.0, 8.0] if expected_reuse else [])
    ):
        raise RuntimeError(f"incomplete evidence for {api} {phase} rank {rank}: {counts=} {votes=} {golden=}")
    return counts[0]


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
    mode = args.mode
    if not all(callable(getattr(torch_npu.npu, name, None)) for name in ("stop_device", "restart_device")):
        raise RuntimeError("this torch_npu does not expose stop_device and restart_device")

    log = None
    if args.rank_logs is not None:
        args.rank_logs.mkdir(parents=True, exist_ok=True)
        log = (args.rank_logs / f"rank-{rank}.jsonl").open("x", encoding="utf-8")

    def emit(event, **values):
        record = dict(
            api=args.api, phase=phase, rank=rank, device=device, mode=mode, event=event, time_ns=time.time_ns()
        )
        line = json.dumps({**record, **values})
        if log is not None:
            print(line, file=log, flush=True)
        print(line, flush=True)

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

    if len(set(gather((args.api, phase, mode)))) != 1:
        raise RuntimeError("all four ranks must select the same API, stop phase and recovery mode")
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
    if mode not in ("confirmed", "experimental"):
        untrusted_reuse = buf.resume(control, old_accesses_stopped=False, resources_preserved=False)
        if any(gather(untrusted_reuse)):
            raise AssertionError("untrusted device admitted to recovery")
        inconclusive("INCONCLUSIVE", reason="external guarantees unavailable", reused=False)

    # In the explicit lab mode the two external guarantees are hypotheses.
    # All four ranks must finish local synchronization and still hit the
    # intended window before any rank reads its real recovery record.
    emit("preconditions", platform_confirmed=mode == "confirmed", experimental_assumptions=mode == "experimental")
    torch.npu.synchronize()
    final = read()
    if not all(gather(hit(final))):
        inconclusive("MISSED", after_sync=final)
    # A stopped task may have been replayed on restart. Check the exact
    # ticket and the notify wait state before letting anyone attempt reuse.
    state = buf.get_recovery_state()
    emit("frozen", state=state, marker=final, expected_reuse=phase in REUSABLE)
    slot = getattr(buf, "_slot", None)
    valid = (
        state["rank"] == rank
        and state["size"] == 4
        and state["generation"] == generation
        and state["recovery_id"] == 1
        and state["submitted_seq"] == target.submitted
        and state["completed_seq"] == target.completed
        and state["notify_host_pending"] == phase.startswith("notify_")
        and (slot is None or slot.state.value == "free")
        and getattr(buf, "_failed_event_tensors", None) is None
        and not buf._recovery.refused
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
        if mode == "experimental":
            # Do not finalize or abort an unverified, interrupted domain.
            # Leave the frozen Buffer intact until its disposable worker exits.
            emit("EXPERIMENTAL_PASS_REFUSED", reused=False, frozen=True)
            dist.barrier(group=control)
            os._exit(0)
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
        emit("reuse_checked", workspace=address, stream=stream_address, old_handle_rejected=True)
        dist.barrier(group=control)
        for delta in (4.0, 8.0):
            start = time.monotonic()
            check_pair(buf, delta)
            torch.npu.synchronize()
            emit("golden_pass", delta=delta, elapsed_ms=1000 * (time.monotonic() - start))
        dist.barrier(group=control)
        buf.destroy()
        verdict = "EXPERIMENTAL_PASS_REUSED" if mode == "experimental" else "PASS_REUSED"

    del pending
    dist.barrier(group=control)
    dist.destroy_process_group(control)
    dist.destroy_process_group()
    emit(verdict, reused=reused)
    if log is not None:
        log.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--api", choices=("v1", "v2"), help="single phase only (default v2)")
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument("--phase", choices=PHASES)
    selection.add_argument(
        "--suite", type=Path, help="run outside torchrun, both idle controls first, in a new directory"
    )
    parser.add_argument("--rank-logs", type=Path, help="write one JSONL per rank for a single phase")
    parser.add_argument("--exclusive-devices", action="store_true", help="allow real stop on four dedicated test NPUs")
    mode = parser.add_mutually_exclusive_group()
    parser.set_defaults(mode="unconfirmed")
    mode.add_argument(
        "--confirm-fenced-and-preserved",
        action="store_const",
        dest="mode",
        const="confirmed",
        help="platform guarantees no old access after stop and survival of original context, memory, streams and links",
    )
    mode.add_argument(
        "--experimental-resume",
        action="store_const",
        dest="mode",
        const="experimental",
        help="disposable isolated EP4 only: assume fencing and resource survival to exercise real resume, never certify them",
    )
    args = parser.parse_args()
    if args.suite is not None:
        if not args.exclusive_devices or args.mode != "experimental":
            parser.error("--suite requires --exclusive-devices --experimental-resume")
        if args.api or args.rank_logs or "LOCAL_RANK" in os.environ:
            parser.error("launch --suite once outside torchrun, without --api or --rank-logs")
        return run_suite(args.suite)
    args.api = args.api or "v2"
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
