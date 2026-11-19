"""Node-local cluster outputs and bounded checkpoint transfer between nodes."""

from contextlib import ExitStack
import hashlib
import os
from pathlib import Path

from deployment.H20.submit.environment import outside_bucket


def job_output_root(path):
    original = Path(path).expanduser().absolute()
    resolved = outside_bucket(original)
    if (not original.is_relative_to(Path("/job_data"))
            or not resolved.is_relative_to(Path("/job_data").resolve())
            or resolved.is_relative_to(Path("/jfs-public").resolve())):
        raise ValueError("Cluster output must stay under /job_data, not JFS, home or bucket")
    return resolved


def distribute_checkpoint(path, rank, local_world_size=8, chunk_bytes=16 * 1024 * 1024):
    import torch
    import torch.distributed as dist
    from juice.dataloader.common.preparation import DataPreparation

    path = outside_bucket(path)
    world = dist.get_world_size()
    if (local_world_size < 1 or world % local_world_size or not 0 <= rank < world
            or rank != dist.get_rank() or chunk_bytes < 1):
        raise ValueError("Invalid checkpoint transfer topology or chunk size")
    node = rank // local_world_size
    destination = path if node == 0 else path.parent.parent / ".resume" / f"node_{node}" / path.name
    preparation = DataPreparation(rank, world)
    metadata = [preparation.checked(lambda: {"bytes": path.stat().st_size} if rank == 0 else None)]
    dist.broadcast_object_list(metadata, src=0)
    size = metadata[0]["bytes"]
    if size <= 0:
        raise ValueError("Cannot distribute an empty checkpoint")
    leaders = list(range(0, world, local_world_size))
    group = dist.new_group(ranks=leaders, backend="gloo")

    def transfer():
        if rank not in leaders:
            return
        peers = DataPreparation(node, len(leaders), group)
        temporary = destination.with_suffix(".partial")
        with ExitStack() as resources:
            def open_stream():
                if rank == 0:
                    return resources.enter_context(path.open("rb"))
                destination.parent.mkdir(parents=True, exist_ok=True)
                if destination.exists():
                    raise FileExistsError(f"Refusing to overwrite a resume checkpoint: {destination}")
                return resources.enter_context(temporary.open("xb"))

            stream = peers.checked(open_stream)
            buffer = torch.empty(min(size, chunk_bytes), dtype=torch.uint8, device="cpu")
            view = memoryview(buffer.numpy())
            digest = hashlib.sha256()
            for offset in range(0, size, chunk_bytes):
                length = min(chunk_bytes, size - offset)

                def read_chunk():
                    if rank == 0 and stream.readinto(view[:length]) != length:
                        raise IOError("Checkpoint truncated during transfer")

                peers.checked(read_chunk)
                dist.broadcast(buffer[:length], src=0, group=group)

                def write_chunk():
                    if rank != 0 and stream.write(view[:length]) != length:
                        raise IOError("Incomplete checkpoint write")

                peers.checked(write_chunk)
                digest.update(view[:length])
            peers.agree(digest.hexdigest())

            def finish():
                if rank != 0:
                    stream.flush()
                    os.fsync(stream.fileno())
                    stream.close()
                    temporary.replace(destination)

            peers.checked(finish)

    try:
        preparation.checked(transfer)

        def verify_local_file():
            if destination.stat().st_size != size:
                raise IOError(f"Local resume checkpoint has the wrong size: {destination}")

        preparation.checked(verify_local_file)
    finally:
        if rank in leaders:
            dist.destroy_process_group(group)
    return destination
