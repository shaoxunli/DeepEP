"""CPU tests for progress tracking and the single EP recovery vote."""

from concurrent.futures import ThreadPoolExecutor
import inspect
import json
import os
from pathlib import Path
import runpy
import shutil
import subprocess
import sys
from threading import Barrier, Event, local
from types import SimpleNamespace

import pytest


def test_stop_windows_and_votes():
    root = Path(__file__).resolve().parents[2]
    script = runpy.run_path(str(root / "tests/clos/source/ep4_stop_device.py"))
    agree = runpy.run_path(str(root / "deep_ep/backends/direct/_recovery.py"))["_agree"]
    for phase in script["PHASES"]:
        votes = []
        for rank in range(4):
            target = script["window_for"](phase, rank, 7)
            tag, seq = target.point, target.sequence
            stamp = [tag, seq, ~tag, ~seq]
            marker = stamp + [0] * 4
            assert target.matches(marker)
            assert not target.matches(marker, drained=True)
            assert target.matches(stamp * 2, drained=True)
            assert not target.matches(stamp * 2)
            for index in range(len(marker)):
                torn = marker.copy()
                torn[index] ^= 1
                assert not target.matches(torn)
            votes.append(
                dict(
                    rank=rank,
                    size=4,
                    generation=42,
                    recovery_id=1,
                    order_digest=123,
                    submitted_seq=target.submitted,
                    completed_seq=target.completed,
                )
            )
        if phase == "dispatch_split":
            assert [s["completed_seq"] for s in votes] == [8, 9, 9, 9]
        assert bool(agree(votes, 4)) == (phase in script["REUSABLE"])


@pytest.mark.parametrize("failure", ["none", "self", "peer", "unknown", "restart"])
def test_stop_device_coordination(failure):
    script = runpy.run_path(str(Path(__file__).resolve().parents[1] / "clos/source/ep4_stop_device.py"))
    events = []

    def gather(result):
        events.append("gather")
        peer_ok = failure != "peer"
        return [result] * 3 + [dict(ok=peer_ok)]

    def restart(device, *, rebuild_all_resources):
        assert device == 3 and not rebuild_all_resources
        if failure == "restart":
            raise RuntimeError("lost context")

    npu = SimpleNamespace(stop_device=lambda _: {"self": 1, "unknown": None}.get(failure, 0), restart_device=restart)
    args = npu, 3, gather, lambda stage, **details: events.append(stage)
    if failure == "none":
        script["stop_and_restart"](*args)
    else:
        with pytest.raises(RuntimeError, match="device failed"):
            script["stop_and_restart"](*args)
    expected = ["stop_device", "gather"]
    if failure in ("none", "restart"):
        expected += ["restart_device", "gather"]
    assert events == expected


@pytest.mark.parametrize("fault", ["none", "no_counts", "wrong_count", "wrong_vote", "partial_golden", "launcher"])
def test_stop_suite_gates_on_both_idle_controls(monkeypatch, tmp_path, fault):
    script = runpy.run_path(str(Path(__file__).resolve().parents[1] / "clos/source/ep4_stop_device.py"))
    seen = []

    def launch(command, *, check, **kwargs):
        api, phase = (command[command.index(flag) + 1] for flag in ("--api", "--phase"))
        seen.append((api, phase))
        assert check and "--experimental-resume" in command and "--exclusive-devices" in command
        assert "--confirm-fenced-and-preserved" not in command
        case = Path(command[command.index("--rank-logs") + 1])
        reuse = phase in script["REUSABLE"]
        for rank in range(4):
            bad = (api, phase, rank) == ("v1", "idle", 3)
            if bad and fault == "launcher":
                raise subprocess.CalledProcessError(1, command)
            target = script["window_for"](phase, rank, 7 if api == "v2" else 6)
            state = dict(submitted_seq=target.submitted, completed_seq=target.completed)
            if bad and fault == "wrong_count":
                state["completed_seq"] -= 1
            records = [dict(event="stop_device", ok=True), dict(event="restart_device", ok=True)]
            if not bad or fault != "no_counts":
                records.append(dict(event="frozen", state=state))
            records.append(dict(event="resume", reused=False if bad and fault == "wrong_vote" else reuse))
            if reuse:
                records.append(dict(event="reuse_checked", old_handle_rejected=True))
                records.append(dict(event="golden_pass", delta=4.0))
                if not bad or fault != "partial_golden":
                    records.append(dict(event="golden_pass", delta=8.0))
            verdict = "EXPERIMENTAL_PASS_REUSED" if reuse else "EXPERIMENTAL_PASS_REFUSED"
            records.append(dict(event=verdict, frozen=not reuse))
            with (case / f"rank-{rank}.jsonl").open("x", encoding="utf-8") as log:
                for record in records:
                    print(json.dumps(dict(api=api, phase=phase, rank=rank, mode="experimental", **record)), file=log)

    monkeypatch.setattr(subprocess, "run", launch)
    if fault == "none":
        script["run_suite"](tmp_path / "suite")
        assert len(set(seen)) == len(seen) == 23 and ("v1", "barrier") not in seen
    else:
        with pytest.raises(subprocess.CalledProcessError if fault == "launcher" else RuntimeError):
            script["run_suite"](tmp_path / "suite")
        assert len(seen) == 2
    assert seen[:2] == [("v2", "idle"), ("v1", "idle")]


@pytest.mark.parametrize("probe", [False, True])
def test_native_progress(tmp_path, probe):
    compiler = os.environ.get("CXX") or shutil.which("g++") or shutil.which("clang++")
    if not compiler:
        pytest.skip("C++17 compiler required")
    binary = tmp_path / ("progress.exe" if sys.platform == "win32" else "progress")
    include = Path(__file__).resolve().parents[2] / "csrc/direct"
    source = tmp_path / "progress.cpp"
    source.write_text(r"""
#include "runtime/recovery.h"
#include "runtime/notify_host_wait.h"
#include <cassert>
using namespace ascend_deepep;
using namespace ascend_deepep::runtime;

template<class Fn>
void rejects(Fn fn) {
    try { fn(); assert(false); } catch (const std::runtime_error&) {}
}

int main() {
    RecoveryRecord record{};
    RecoveryProgress progress(42, &record);
    record = progress.Initial();
    auto issue = [&](RecoveryPhase phase) { return progress.Issue(phase, 8, 99); };
    auto publish = [&](RecoveryTicket ticket) {
        assert(CanPublishRecovery(ticket, record));
        record.completed = ticket.sequence;
        record.completed_check = ~ticket.sequence;
    };
#ifdef DEEPEP_TEST_STOP_DEVICE
    progress.ArmStopProbe(&record, static_cast<uint64_t>(StopPoint::NotifyTail));
#endif
    auto first = issue(RecoveryPhase::Notify);
#ifdef DEEPEP_TEST_STOP_DEVICE
    assert(first.probe_address == reinterpret_cast<uint64_t>(&record) && first.stop_point == 2);
#else
    static_assert(sizeof(RecoveryTicket) == 24);
#endif
    auto stale = first;
    stale.generation++;
    assert(!CanPublishRecovery(stale, record));
    publish(first);
    assert(!CanPublishRecovery(first, record));
    progress.Freeze();
    auto state = progress.Snapshot(record);
    assert(state[0] == 42 && state[1] == 1 && state[2] == 1);
    rejects([&] { issue(RecoveryPhase::Dispatch); });
    auto torn = record;
    torn.completed_check++;
    rejects([&] { progress.Snapshot(torn); });
    rejects([&] { progress.Snapshot({}); });
    progress.Open();
    auto second = issue(RecoveryPhase::Notify);
#ifdef DEEPEP_TEST_STOP_DEVICE
    assert(!second.probe_address && !second.stop_point);
#endif
    publish(second);
    issue(RecoveryPhase::Dispatch);  // interrupted before its commit
    assert(!CanPublishRecovery(issue(RecoveryPhase::Barrier), record));
    progress.Freeze();
    state = progress.Snapshot(record);
    assert(state[1] == 4 && state[2] == 2);
    progress.Open();
    rejects([&] { progress.Issue(RecoveryPhase::Combine, 8, 100); });
    NotifyHostWait wait;
    uint32_t slot = 0;
    rejects([&] { wait.Wait(&slot, 1, 1, 0, 0, nullptr, [&](auto) {wait.Abort();}); });
    rejects([&] { wait.Check(); });
    wait.ResetAfterQuiescence();
    slot = 2;
    assert(wait.Wait(&slot, 1, 1, 0, 0)[0] == 1);
}
""")
    subprocess.run(
        [
            compiler,
            "-std=c++17",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-UNDEBUG",
            *(["-DDEEPEP_TEST_STOP_DEVICE"] if probe else []),
            "-I" + str(include),
            str(source),
            "-o",
            str(binary),
        ],
        check=True,
        timeout=90,
    )
    subprocess.run([str(binary)], check=True, timeout=10)


@pytest.mark.parametrize("api", ["Buffer", "ElasticBuffer"])
def test_buffer_recovery_is_opt_in(monkeypatch, api):
    pytest.importorskip("torch")
    from deep_ep.backends.direct import api as public, buffer, elastic
    from deep_ep.errors import NotifyWaitAborted

    backend = buffer if api == "Buffer" else elastic
    ctor = getattr(public, api)
    calls = []
    waiting, cancelled = Event(), Event()
    monkeypatch.setattr(backend, "_resolve_group_or_comm", lambda group, comm: (0, 4, group))
    monkeypatch.setattr(backend, "get_global_comm_stream", lambda: SimpleNamespace(synchronize=lambda: None))
    monkeypatch.setattr(backend, "_prepare_shmem_bootstrap", lambda *a, **kw: ([1], "group"))
    monkeypatch.setattr(buffer, "_bootstrap_all_gather", lambda *args: [args[-1]] * 4)
    monkeypatch.setattr(buffer, "_is_capturing", lambda: False)
    monkeypatch.setattr(elastic, "_validate_group_consensus", lambda *args: None)
    monkeypatch.setattr(elastic.ElasticBuffer, "barrier", lambda *args, **kwargs: None)

    def freeze_and_cancel():
        calls.append("freeze")
        cancelled.set()

    def native(*args):
        return SimpleNamespace(
            _enable_fast_recovery=lambda generation: calls.append(generation),
            num_device_aiv=lambda: 64,
            destroy=lambda: None,
            abort_host_wait=lambda: calls.append("cancel"),
            _freeze=freeze_and_cancel,
            abort_local=lambda: None,
        )

    monkeypatch.setattr(backend, "get_native_class", lambda name: native)
    options = dict(num_bytes=128 << 20, transport="udma", explicitly_destroy=True)
    default = ctor(object(), **options)
    assert not default.enable_fast_recovery and not calls
    default.abort_host_wait()
    assert calls == ["cancel"] and default._host_wait_aborted
    with pytest.raises(RuntimeError, match="enable_fast_recovery"):
        default.resume(object())
    default.destroy()
    calls.clear()
    enabled = ctor(object(), **options, enable_fast_recovery=True)
    assert enabled.enable_fast_recovery and len(calls) == 1 and calls[0] > 0
    assert not hasattr(enabled, "freeze")
    assert not inspect.signature(enabled.abort_host_wait).parameters
    assert list(inspect.signature(enabled.resume).parameters) == ["control_group"]
    assert inspect.signature(enabled.resume).parameters["control_group"].default is None

    def poll():
        enabled._ensure_alive()
        waiting.set()
        assert cancelled.wait(5)

    with ThreadPoolExecutor(max_workers=1) as pool:
        waiter = pool.submit(poll)
        assert waiting.wait(5)
        enabled.abort_host_wait()
        waiter.result(timeout=5)
    enabled.abort_host_wait()
    assert calls[1:] == ["freeze"]
    assert enabled._recovery.round == 1 and enabled._recovery.frozen and enabled._host_wait_aborted
    with pytest.raises(NotifyWaitAborted):
        enabled.dispatch(None)
    with pytest.raises(RuntimeError, match="frozen"):
        enabled.reinitialize()
    enabled.abort_local()


@pytest.mark.parametrize(
    "backend,config,valid",
    [
        ("mpi", "cpu:mpi,cuda:mpi", True),
        ("undefined", "cpu:gloo,npu:hccl", True),
        ("hccl", "npu:hccl", False),
        ("nccl", "cuda:nccl", False),
        ("undefined", "cpu:hccl,npu:hccl", False),
    ],
)
def test_explicit_cpu_control_group(monkeypatch, backend, config, valid):
    dist = pytest.importorskip("torch.distributed")
    from deep_ep.backends.direct._recovery import _resolve_control_group

    ep, control = object(), object()
    buf = SimpleNamespace(group=ep, num_ranks=4)

    def selected_backend(group):
        assert group is control  # Do not query a potentially unavailable EP group.
        return backend

    monkeypatch.setattr(dist, "get_backend", selected_backend)
    monkeypatch.setattr(dist, "get_backend_config", lambda _: config)
    monkeypatch.setattr(dist, "get_world_size", lambda _: 4)
    if valid:
        assert _resolve_control_group(buf, control) is control
    else:
        with pytest.raises(ValueError, match="CPU"):
            _resolve_control_group(buf, control)


@pytest.mark.parametrize(
    "case",
    [
        "ready",
        "default_gloo",
        "explicit_ep",
        "hccl_ep",
        "gap",
        "all_gap",
        "order",
        "offset",
        "stale",
        "generation",
        "round",
        "oversized_round",
        "duplicate",
        "not_frozen",
        "freeze_error",
        "missed_and_freeze_error",
        "busy_slot",
        "failed_event",
        "other_process",
        "read_error",
        "prepare_error",
        "lost_vote",
    ],
)
def test_ep4_vote(monkeypatch, case):
    torch = pytest.importorskip("torch")
    dist = pytest.importorskip("torch.distributed")
    from deep_ep.backends.direct import buffer
    from deep_ep.backends.direct._lifecycle import BufferLifecycle

    # Four independent in-process control participants. No SHMEM or HCCL calls.
    rendezvous, worker = Barrier(4, timeout=10), local()
    messages = [None] * 4
    ep, control, wrong_size = object(), object(), object()
    expected_group = ep if case in ("default_gloo", "explicit_ep") else control
    success = case in ("ready", "default_gloo", "explicit_ep", "hccl_ep")

    def gather(out, value, group):
        assert group is expected_group and len(out) == 4
        assert value.device.type == "cpu" and value.dtype == torch.int64 and value.shape == (7,)
        worker.gathers += 1
        assert worker.gathers == 1
        assert (value[0].item() >= 0) == worker.prepared
        messages[worker.rank] = value
        rendezvous.wait()
        if case == "lost_vote":
            raise TimeoutError("missing recovery vote")
        for target, message in zip(out, messages):
            target.copy_(message)
        rendezvous.wait()

    monkeypatch.setattr(dist, "all_gather", gather)
    monkeypatch.setattr(dist, "all_gather_object", lambda *a, **kw: pytest.fail("unexpected object collective"))
    monkeypatch.setattr(dist, "get_backend", lambda group: "hccl" if case == "hccl_ep" and group is ep else "gloo")
    monkeypatch.setattr(dist, "get_backend_config", lambda _: "npu:hccl")
    monkeypatch.setattr(dist, "get_world_size", lambda group: 2 if group is wrong_size else 4)
    monkeypatch.setattr(buffer, "_is_capturing", lambda: False)

    def bootstrap(*args):
        if not worker.bootstrapped:
            worker.bootstrapped = True
            return [123, None, None, None]
        return [None] * 4

    monkeypatch.setattr(buffer, "_bootstrap_all_gather", bootstrap)

    def run(rank):
        worker.rank, worker.gathers, worker.bootstrapped, worker.prepared = rank, 0, False, False
        submitted = 9 if rank == 0 and case == "offset" else 8
        reads = []
        preparations = []
        cancellations = []

        def freeze():
            if rank == 0 and case in ("freeze_error", "missed_and_freeze_error"):
                raise RuntimeError("native freeze failed")

        def read():
            reads.append(rank)
            if rank == 0 and case == "read_error":
                raise RuntimeError("lost record")
            completed = submitted - int(case == "all_gap" or (rank == 0 and case == "gap"))
            digest = 9 + (1 << 60) if rank == 0 and case == "order" else 9
            generation = 124 if rank == 0 and case == "stale" else obj._recovery.generation
            return generation, submitted, completed, digest, True

        def prepare(generation, seq):
            preparations.append((generation, seq))
            if rank == 0 and case == "prepare_error":
                raise RuntimeError("lost context")
            worker.prepared = True

        obj = BufferLifecycle()
        obj._destroyed = False
        obj._host_wait_aborted = False
        obj.group, obj.num_ranks, obj.rank = ep, 4, rank
        commits = []
        obj._native = SimpleNamespace(
            _enable_fast_recovery=lambda _: None,
            _freeze=freeze,
            abort_host_wait=lambda: cancellations.append(rank),
            _recovery_state=read,
            _prepare_resume=prepare,
            _commit_resume=lambda: commits.append(rank),
        )
        assert not obj.enable_fast_recovery
        with pytest.raises(RuntimeError):
            obj._get_recovery_state()
        obj._enable_recovery()
        if rank == 0 and case == "generation":
            obj._recovery.generation += 1
        token = obj._handle_token
        if rank == 0 and case == "duplicate":
            obj.rank = 1
        if rank == 0 and case == "busy_slot":
            obj._slot = SimpleNamespace(state=SimpleNamespace(value="busy"))
        if rank == 0 and case == "failed_event":
            obj._failed_event_tensors = (object(),)
        if rank == 0 and case == "other_process":
            obj._recovery.pid += 1
        # No public round parameter. Inject a diverging history to exercise the vote.
        if rank == 0 and case in ("round", "oversized_round"):
            obj._recovery.round = 1 if case == "round" else (1 << 63) - 1
        missed = rank == 0 and case in ("not_frozen", "missed_and_freeze_error")
        if rank == 0 and case == "freeze_error":
            with pytest.raises(RuntimeError, match="native freeze failed"):
                obj.abort_host_wait()
        elif not missed:
            obj.abort_host_wait()
            if rank == 0:
                obj.abort_host_wait()
        if case == "hccl_ep":
            with pytest.raises(ValueError, match="explicit CPU control_group"):
                obj.resume()
            with pytest.raises(ValueError, match="CPU"):
                obj.resume(ep)
            with pytest.raises(ValueError, match="size"):
                obj.resume(wrong_size)
            assert obj._recovery.frozen and obj._host_wait_aborted and not obj._recovery.refused
            assert not reads and not preparations and not worker.gathers
        if case == "lost_vote":
            with pytest.raises(TimeoutError):
                obj.resume(control)
            assert obj._recovery.refused
        elif case == "default_gloo":
            assert obj.resume()
        else:
            assert obj.resume(control_group=expected_group) == success
        assert worker.gathers == 1
        freeze_failed = rank == 0 and case in ("freeze_error", "missed_and_freeze_error")
        assert cancellations == ([rank] if freeze_failed else [])
        if missed or freeze_failed or (rank == 0 and case in ("busy_slot", "failed_event", "other_process")):
            assert not reads
        else:
            assert reads == [rank]
        no_prepare = case == "all_gap" or (rank == 0 and case in ("read_error", "stale", "gap", "oversized_round"))
        assert preparations == ([] if not reads or no_prepare else [(obj._recovery.generation, submitted)])
        assert commits == ([rank] if success else [])
        assert obj._recovery.frozen == (not success)
        assert obj._host_wait_aborted == (not success)
        assert (obj._handle_token is token) == (not success)
        if success:
            assert obj._recovery.round == 1
            obj.abort_host_wait()
            obj.abort_host_wait()
            assert obj._get_recovery_state()["recovery_id"] == 2
        elif case == "gap":
            # A retry on the same frozen round must not re-read device state.
            obj.abort_host_wait()
            assert obj._recovery.round == 1
            worker.gathers, worker.prepared = 0, False
            assert not obj.resume(control)
            assert worker.gathers == 1 and reads == [rank] and not commits and obj._recovery.frozen

    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(run, range(4)))
