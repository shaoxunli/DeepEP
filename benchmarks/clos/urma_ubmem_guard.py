#!/usr/bin/env python3
r"""Ascend 950DT URMA + UB Memory traffic guard. Requires torch and torch_npu only.

Single server, launch exactly eight ranks:

    python benchmarks/clos/urma_ubmem_guard.py --cards 8

512 ranks: run the same command once per server, with NODE_RANK=0..31 and
MASTER_ADDR set to the address of server 0 on every server:

    python benchmarks/clos/urma_ubmem_guard.py --cards 512 --cards-per-node 16 \
        --node-rank "$NODE_RANK" --master-addr "$MASTER_ADDR" --steps 10000 --profile

The world group requests AI_CPU/TS (HcclCommConfig mode 2) for AllToAll; one
disjoint group per host requests AIV-only (mode 4) for small AllReduces. On
950DT Clos check the actual URMA channel (e.g. UB_CTP) and UB_MEM channel in
HCCL/HCOMM diagnostics. With --profile, inspect the AllToAll and AllReduce
device task intervals in <output>/profile-rank0 for overlap. The JSONL
rank_data_pass event reports successful tensor checks on that rank.
Default UB Memory peers are on-host.
Cross-server UB Memory needs explicit support in the deployed HCCL and topology.
"""

import argparse
from contextlib import nullcontext
from datetime import timedelta
import json
import os
from pathlib import Path
import socket
import sys
import time


def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return number


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cards", type=positive_int, help="total NPUs to launch, from 2 to 512")
    parser.add_argument(
        "--cards-per-node",
        type=positive_int,
        help="ranks per node (default: largest divisor of --cards that fits locally)",
    )
    parser.add_argument("--node-rank", type=int, default=os.getenv("NODE_RANK"), help="zero-based node index")
    parser.add_argument("--master-addr", default=os.getenv("MASTER_ADDR"), help="rendezvous address on node 0")
    parser.add_argument(
        "--master-port", type=int, default=os.getenv("MASTER_PORT"), help="rendezvous port (multi-node default: 29500)"
    )
    parser.add_argument("--local-rank", "--local_rank", type=int, help=argparse.SUPPRESS)
    parser.add_argument("--mode", choices=("mixed", "urma", "ubmem"), default="mixed")
    parser.add_argument("--steps", type=positive_int, default=10000, help="checked windows after warmup")
    parser.add_argument("--payload-mib", type=positive_int, default=44, help="total AllToAll MiB per rank")
    parser.add_argument("--ubmem-bytes", type=positive_int, default=128, help="int32 bytes per AllReduce")
    parser.add_argument("--ubmem-ops", type=positive_int, default=8, help="independent AllReduces per window")
    parser.add_argument("--ubmem-group-size", type=positive_int, help="contiguous torchrun ranks (default: one host)")
    parser.add_argument("--timeout-sec", type=positive_int, default=600, help="process group timeout in seconds")
    parser.add_argument("--log-every", type=positive_int, default=100)
    parser.add_argument("--output", type=Path, default=Path("urma-ubmem-results"), help="local or shared directory")
    parser.add_argument("--profile", action="store_true", help="capture rank 0's first post-warmup window")
    args = parser.parse_args()
    if args.cards is not None and not 2 <= args.cards <= 512:
        parser.error("--cards must be in [2, 512]")
    if args.cards is None and "LOCAL_RANK" not in os.environ:
        parser.error("pass --cards N to launch N ranks, or use an existing torchrun job")
    if args.master_port is not None and not 1 <= args.master_port <= 65535:
        parser.error("--master-port must be in [1, 65535]")
    if args.ubmem_bytes % 4:
        parser.error("--ubmem-bytes must be a multiple of 4")
    return args


def ubmem_group_width(args, size, local_size):
    width = args.ubmem_group_size or local_size
    if args.mode != "urma" and not (2 <= width <= size and size % width == 0):
        raise ValueError(f"UB Memory group size ({width}) must be at least 2 and divide the total card count ({size})")
    return width


def launch_args(args, visible):
    if visible < 1:
        raise ValueError("no local NPU is visible")
    per_node = args.cards_per_node or max(n for n in range(1, min(args.cards, visible) + 1) if args.cards % n == 0)
    if per_node > visible or args.cards % per_node:
        raise ValueError(f"--cards-per-node must divide {args.cards} and fit the {visible} visible local NPUs")
    ubmem_group_width(args, args.cards, per_node)
    nodes = args.cards // per_node
    node = args.node_rank if args.node_rank is not None else (0 if nodes == 1 else None)
    if node is None or not 0 <= node < nodes:
        raise ValueError(f"set --node-rank or NODE_RANK to an index in [0, {nodes - 1}]")
    if nodes > 1 and not args.master_addr:
        raise ValueError("set --master-addr or MASTER_ADDR to the address of node 0 on every node")
    flags = [f"--nnodes={nodes}", f"--nproc-per-node={per_node}", f"--node-rank={node}", "--max-restarts=0"]
    if nodes == 1 and args.master_addr is None and args.master_port is None:
        return flags + ["--standalone"]
    return flags + [f"--master-addr={args.master_addr or '127.0.0.1'}", f"--master-port={args.master_port or 29500}"]


def torchrun_layout(args):
    try:
        rank, size, local, local_size = (
            int(os.environ[k]) for k in ("RANK", "WORLD_SIZE", "LOCAL_RANK", "LOCAL_WORLD_SIZE")
        )
    except KeyError as error:
        raise ValueError("launch with torchrun (one process per NPU)") from error
    if not (2 <= size <= 512 and 1 <= local_size <= size and size % local_size == 0):
        raise ValueError(f"expected 2..512 ranks and homogeneous nodes, got world={size}, local_world={local_size}")
    if args.cards is not None and args.cards != size:
        raise ValueError(f"requested --cards={args.cards}, torchrun provided WORLD_SIZE={size}")
    if args.cards_per_node is not None and args.cards_per_node != local_size:
        raise ValueError(
            f"requested --cards-per-node={args.cards_per_node}, torchrun provided LOCAL_WORLD_SIZE={local_size}"
        )
    if not (0 <= rank < size and local == rank % local_size):
        raise ValueError(f"expected contiguous per-node torchrun ranks, got rank={rank}, local_rank={local}")
    return rank, size, local, local_size, ubmem_group_width(args, size, local_size)


class UrmaAllToAll:
    name = "urma_all_to_all"

    def __init__(self, torch, device, rank, size, payload_mib):
        self.stream = torch.npu.Stream(device=device)
        words = payload_mib * 1024**2 // (4 * size)
        positions = torch.arange(words, dtype=torch.int32, device=device)
        peers = torch.arange(size, dtype=torch.int32, device=device).view(-1, 1)
        # Row dst on rank src arrives in row src on rank dst. Include the word
        # offset and advance the signature every window so a stale row fails.
        self.send = (rank * size + peers) * 4093 + positions
        self.expected = (peers * size + rank) * 4093 + positions
        self.recv = torch.full_like(self.send, -1)

    def prepare(self, step):
        self.send.add_(1)
        self.expected.add_(1)

    def enqueue(self, dist):
        return [dist.all_to_all_single(self.recv, self.send, async_op=True)]


class UbmemAllReduce:
    name = "ubmem_all_reduce"

    def __init__(self, torch, device, rank, ranks, group, size_bytes, ops):
        self.stream = torch.npu.Stream(device=device)
        self.group = group
        self.rank = rank
        self.size = len(ranks)
        words = size_bytes // 4
        self.pattern = torch.arange(ops * words, dtype=torch.int32, device=device).view(ops, words) % 1021
        self.sum_pattern = self.pattern * self.size + sum(ranks)
        self.recv = torch.empty_like(self.pattern)
        self.expected = torch.empty_like(self.pattern)

    def prepare(self, step):
        import torch

        tag = step % 1_000_003
        torch.add(self.pattern, self.rank + tag, out=self.recv)
        torch.add(self.sum_pattern, self.size * tag, out=self.expected)

    def enqueue(self, dist):
        return [dist.all_reduce(row, group=self.group, async_op=True) for row in self.recv.unbind(0)]


def check_output(torch, lane):
    if torch.equal(lane.recv, lane.expected):
        return
    row_width = lane.recv.shape[1]
    index = int((lane.recv != lane.expected).reshape(-1).int().argmax().item())
    row, column = divmod(index, row_width)
    got = lane.recv[row, column].item()
    expected = lane.expected[row, column].item()
    raise RuntimeError(f"{lane.name} data mismatch: row={row} word={column} expected={expected} got={got}")


def run_window(torch, dist, lanes, step, progress):
    producer = torch.npu.current_stream()
    progress["stage"] = "prepare"
    for lane in lanes:
        lane.prepare(step)
    pending = []
    for lane in lanes:
        progress["stage"] = f"enqueue_{lane.name}"
        with torch.npu.stream(lane.stream):
            lane.stream.wait_stream(producer)
            pending.append((lane, lane.enqueue(dist)))
    # Both groups have submitted before either is waited on. Keep tensor
    # storage and Work objects alive until device execution is drained.
    for lane, works in pending:
        progress["stage"] = f"wait_{lane.name}"
        with torch.npu.stream(lane.stream):
            for work in works:
                work.wait()
    progress["stage"] = "device_synchronize"
    torch.npu.synchronize()
    for lane in lanes:
        progress["stage"] = f"check_{lane.name}"
        check_output(torch, lane)


def hccl_options(torch_npu, mode):
    options = torch_npu._C._distributed_c10d.ProcessGroupHCCL.Options()
    options.hccl_config = {"hccl_op_expansion_mode": mode}
    return options


def profile_window(torch_npu, directory):
    prof = torch_npu.profiler
    return prof.profile(
        activities=[prof.ProfilerActivity.CPU, prof.ProfilerActivity.NPU],
        experimental_config=prof._ExperimentalConfig(profiler_level=prof.ProfilerLevel.Level1),
        on_trace_ready=prof.tensorboard_trace_handler(str(directory)),
    )


def main():
    args = parse_args()
    if "LOCAL_RANK" not in os.environ:
        import torch_npu
        from torch.distributed.run import main as torchrun

        flags = launch_args(args, torch_npu.npu.device_count())
        print("Launching torchrun " + " ".join(flags), flush=True)
        torchrun([*flags, str(Path(__file__).resolve()), *sys.argv[1:]])
        return

    rank, size, local, local_size, width = torchrun_layout(args)
    import torch
    import torch.distributed as dist
    import torch_npu

    host = socket.gethostname()
    args.output.mkdir(parents=True, exist_ok=True)
    log_path = args.output / f"{host}-rank{rank}-pid{os.getpid()}.jsonl"
    progress = {"step": 0, "last_checked": None, "stage": "init"}
    with log_path.open("a", encoding="utf-8", buffering=1) as logfile:

        def log(event, **fields):
            line = json.dumps({"time_ns": time.time_ns(), "rank": rank, "event": event, **progress, **fields})
            print(line, file=logfile, flush=True)
            if rank == 0 or event == "error":
                print(line, flush=True)

        try:
            first = rank // width * width
            ranks = range(first, first + width)
            log(
                "start",
                host=host,
                local_rank=local,
                world=size,
                local_world=local_size,
                mode=args.mode,
                torch_version=str(torch.__version__),
                torch_npu_version=str(torch_npu.__version__),
                visible_devices=os.getenv("ASCEND_RT_VISIBLE_DEVICES"),
                requested_urma_mode=2 if args.mode != "ubmem" else None,
                requested_ubmem_mode=4 if args.mode != "urma" else None,
                ubmem_rank_range=[ranks.start, ranks.stop - 1] if args.mode != "urma" else None,
                ubmem_crosses_nodes=(first // local_size != (ranks.stop - 1) // local_size)
                if args.mode != "urma"
                else None,
                payload_bytes=(args.payload_mib * 1024**2 // (4 * size)) * (4 * size) if args.mode != "ubmem" else None,
                ubmem_bytes=args.ubmem_bytes if args.mode != "urma" else None,
                ubmem_ops=args.ubmem_ops if args.mode != "urma" else None,
                steps=args.steps,
            )
            torch.npu.set_device(local)
            device = torch.device("npu", local)
            timeout = timedelta(seconds=args.timeout_sec)
            dist.init_process_group("hccl", timeout=timeout, pg_options=hccl_options(torch_npu, 2))
            lanes = []
            if args.mode != "ubmem":
                lanes.append(UrmaAllToAll(torch, device, rank, size, args.payload_mib))
            ub_group = None
            if args.mode != "urma":
                # All global ranks call new_group in the same order. Each NPU
                # belongs to exactly one AIV group, including in a 512-rank job.
                for start in range(0, size, width):
                    group = dist.new_group(
                        ranks=list(range(start, start + width)),
                        backend="hccl",
                        timeout=timeout,
                        pg_options=hccl_options(torch_npu, 4),
                    )
                    if start == first:
                        ub_group = group
                lanes.append(UbmemAllReduce(torch, device, rank, ranks, ub_group, args.ubmem_bytes, args.ubmem_ops))

            for step in range(args.steps + 1):
                progress.update(step=step, stage="warmup" if step == 0 else "start_window")
                profile = (
                    profile_window(torch_npu, args.output / "profile-rank0")
                    if args.profile and rank == 0 and step == 1
                    else nullcontext()
                )
                with profile:
                    run_window(torch, dist, lanes, step, progress)
                progress.update(last_checked=step, stage="checked")
                if step == 0 or step % args.log_every == 0:
                    log("progress")
            # Each rank records its result. torchrun aggregates the exit status.
            progress["stage"] = "shutdown"
            if ub_group is not None:
                dist.destroy_process_group(ub_group)
            dist.destroy_process_group()
            log("rank_data_pass", checked_steps=args.steps, warmup_steps=1)
        except Exception as error:
            log("error", reason=repr(error))
            raise


if __name__ == "__main__":
    main()
