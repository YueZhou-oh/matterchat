import os
import socket
import torch
import torch.distributed as dist
import torch_npu  # noqa: F401

rank = int(os.environ['RANK'])
local_rank = int(os.environ['LOCAL_RANK'])
world_size = int(os.environ['WORLD_SIZE'])

torch.npu.set_device(local_rank)
dist.init_process_group('hccl', init_method='env://')

# 1) Same NPU tensor collective path as the successful test_hccl.py.
x = torch.tensor([float(rank)], device=f'npu:{local_rank}')
dist.all_reduce(x)

# 2) Reproduce Lightning's object broadcast, but force NPU for serialization.
obj = [f'hello-from-{socket.gethostname()}' if rank == 0 else None]
dist.broadcast_object_list(
    obj,
    src=0,
    device=torch.device(f'npu:{local_rank}'),
)

print(
    f'host={socket.gethostname()} rank={rank}/{world_size} '
    f'all_reduce={x.item()} object={obj[0]!r}',
    flush=True,
)

dist.destroy_process_group()
