"""Collective decisions for frozen Global Clos buffers. Never use the old SHMEM group here."""

import logging
import os
import secrets


def _agree(states, size):
    """Return the common boundary only for a complete set of ordered EP votes."""
    if len(states) != size or not size:
        return None
    boundary = None
    for rank, state in enumerate(states):
        if not state or state["rank"] != rank or state["size"] != size:
            return None
        if state["submitted_seq"] != state["completed_seq"]:
            return None
        current = (state["generation"], state["recovery_id"], state["submitted_seq"], state["order_digest"])
        if boundary is not None and current != boundary:
            return None
        boundary = current
    return boundary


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

    def freeze(self, native, recovery_id):
        if self.frozen:
            if recovery_id is None or recovery_id == self.round:
                return
            raise RuntimeError("a recovery round is already frozen")
        if recovery_id is None:
            recovery_id = self.round + 1
        if type(recovery_id) is not int or recovery_id <= self.round:
            raise ValueError("recovery_id must increase on every freeze")
        native._freeze()
        self.round = recovery_id
        self.frozen = True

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

    def resume(self, buffer, group, stopped, preserved):
        import torch.distributed as dist

        if not self.frozen:
            # A missing freeze is a negative vote, not a local exception that
            # would strand other ranks in the first collective.
            self.freeze(buffer._native, None)
            self.refused = True
        # Fail closed even on an exception, including a failed second collective.
        eligible = not self.refused and stopped is True and preserved is True
        self.refused = True
        if group is None or group is buffer.group or dist.get_backend(group) != "gloo":
            raise ValueError("resume requires an independent EP Gloo group")
        size = buffer.num_ranks
        if dist.get_world_size(group) != size:
            raise ValueError("recovery group size must match EP size")

        def gather(value):
            votes = [None] * size
            dist.all_gather_object(votes, value, group=group)
            return votes

        # Never strand peers by raising a local snapshot/prepare error before
        # the matching vote. An untrusted device must not even be queried.
        state = None
        slot = getattr(buffer, "_slot", None)
        idle = slot is None or slot.state.value == "free"
        if eligible and idle and getattr(buffer, "_failed_event_tensors", None) is None:
            try:
                state = self.snapshot(buffer)
            except Exception:
                logging.getLogger(__name__).exception("Failed to read recovery state on EP rank %s", buffer.rank)
        boundary = _agree(gather(state), size)
        if boundary is None:
            return False

        ready = None
        try:
            buffer._native._prepare_resume(self.generation, state["submitted_seq"])
            ready = boundary
        except Exception:
            logging.getLogger(__name__).exception("Failed to prepare recovery on EP rank %s", buffer.rank)
        if any(vote != boundary for vote in gather(ready)):
            return False

        buffer._native._commit_resume()
        buffer._handle_token = object()
        buffer._host_wait_aborted = False
        self.frozen = self.refused = False
        return True
