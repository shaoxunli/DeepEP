"""Collective decisions for frozen Global Clos buffers. Never use the old SHMEM group here."""

import logging
import os
import secrets

# A fixed-size CPU vote avoids the extra size exchange in all_gather_object.
# An all-negative vote cannot match a valid EP rank and group size.
_VOTE_FIELDS = ("rank", "size", "generation", "recovery_id", "submitted_seq", "completed_seq", "order_digest")


def _resolve_control_group(buffer, control_group):
    """Select a CPU vote group without probing it with an extra collective."""
    import torch.distributed as dist

    group = buffer.group if control_group is None else control_group
    backend = dist.get_backend(group)
    if backend not in ("gloo", "cpu:gloo"):
        if control_group is None:
            raise ValueError(f"resume() requires an explicit CPU control_group for a {backend} EP group")
        # An explicit group can route CPU tensors independently of its device backend.
        device_only = ("hccl", "nccl", "xccl")
        config = "" if backend in device_only else dist.get_backend_config(group)
        cpu_backend = next((item.removeprefix("cpu:") for item in config.split(",") if item.startswith("cpu:")), None)
        if not cpu_backend or cpu_backend in device_only:
            raise ValueError("control_group must support CPU int64 all_gather")
    if dist.get_world_size(group) != buffer.num_ranks:
        raise ValueError("recovery group size must match EP size")
    return group


def _agree(states, size):
    """Accept only a complete set of ordered votes at the same boundary."""
    if len(states) != size or not size:
        return False
    boundary = None
    for rank, state in enumerate(states):
        if not state or state["rank"] != rank or state["size"] != size:
            return False
        if state["submitted_seq"] != state["completed_seq"]:
            return False
        current = (state["generation"], state["recovery_id"], state["submitted_seq"], state["order_digest"])
        if boundary is not None and current != boundary:
            return False
        boundary = current
    return True


class Recovery:
    def __init__(self, buffer):
        from .buffer import _bootstrap_all_gather

        self.pid = os.getpid()
        self.round = 0
        self.frozen = False
        self.refused = False
        # Shared random incarnation, including for explicit bootstrap endpoints.
        nonce = secrets.randbits(62) + 1 if buffer.rank == 0 else None
        self.generation = _bootstrap_all_gather(buffer.group, None, buffer.num_ranks, nonce)[0]
        error = None
        try:
            buffer._native._enable_fast_recovery(self.generation)
        except Exception as exc:
            error = str(exc) or type(exc).__name__
        # No rank may enter the initial device barrier on its own.
        failures = _bootstrap_all_gather(buffer.group, None, buffer.num_ranks, error)
        if any(failures):
            try:
                buffer._native.abort_initialization()
            finally:
                buffer._destroyed = True
                buffer._native = None
            raise RuntimeError(f"fast recovery initialization failed: {failures}")

    def stop(self, buffer):
        # Called under the lifecycle lock, never the dispatch or bootstrap lock.
        if self.frozen:
            return
        buffer._host_wait_aborted = True
        self.frozen = True
        try:
            # Closes native ticket issuance and cancels mapped notify polling.
            buffer._native._freeze()
        except Exception:
            # Still interrupt the waiter, but never reuse an unconfirmed freeze.
            self.refused = True
            buffer._native.abort_host_wait()
            raise
        self.round += 1

    def snapshot(self, buffer):
        from .buffer import _is_capturing

        if not self.frozen or self.pid != os.getpid() or _is_capturing():
            raise RuntimeError("read a frozen Buffer in the original process outside graph capture")
        generation, submitted, completed, digest, pending = buffer._native._recovery_state()
        if generation != self.generation:
            raise RuntimeError("stale Buffer generation")
        return dict(
            rank=buffer.rank,
            size=buffer.num_ranks,
            generation=generation,
            recovery_id=self.round,
            submitted_seq=submitted,
            completed_seq=completed,
            order_digest=digest,
            notify_host_pending=bool(pending),
        )

    def resume(self, buffer, control_group=None):
        import torch
        import torch.distributed as dist

        if not self.frozen:
            # A missing stop callback vetoes reuse even if stopping now succeeds.
            self.refused = True
            try:
                self.stop(buffer)
            except Exception:
                logging.getLogger(__name__).exception("Failed to stop EP rank %s", buffer.rank)

        # Argument errors happen before any record read or vote. Once preparation
        # starts, only a successful commit can reopen the Buffer.
        group = _resolve_control_group(buffer, control_group)
        eligible = self.frozen and not self.refused
        self.refused = True
        size = buffer.num_ranks

        # Read and recheck the frozen record before voting. Even a failed
        # participant must join the same collective with a negative vote.
        vote = torch.full((len(_VOTE_FIELDS),), -1, dtype=torch.int64, device="cpu")
        slot = getattr(buffer, "_slot", None)
        idle = slot is None or slot.state.value == "free"
        if eligible and idle and getattr(buffer, "_failed_event_tensors", None) is None:
            try:
                state = self.snapshot(buffer)
                if state["submitted_seq"] == state["completed_seq"]:
                    candidate = torch.tensor([state[k] for k in _VOTE_FIELDS], dtype=torch.int64, device="cpu")
                    buffer._native._prepare_resume(self.generation, state["submitted_seq"])
                    vote = candidate
            except Exception:
                logging.getLogger(__name__).exception("Failed to prepare recovery on EP rank %s", buffer.rank)

        votes = torch.empty((size, len(_VOTE_FIELDS)), dtype=torch.int64, device="cpu")
        dist.all_gather(list(votes.unbind()), vote, group=group)
        if not _agree([dict(zip(_VOTE_FIELDS, row)) for row in votes.tolist()], size):
            return False

        buffer._native._commit_resume()
        buffer._handle_token = object()
        buffer._host_wait_aborted = False
        self.frozen = self.refused = False
        return True
