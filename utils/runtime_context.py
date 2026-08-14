from dataclasses import dataclass, field
from typing import Any, Optional


@dataclass
class DistributedContext:
    global_rank: int = 0
    local_rank: int = 0
    world_size: int = 1
    default_group: Any = None
    in_node_group: Any = None

    def first_rank_on_node(self) -> int:
        devices = min(__import__("torch").cuda.device_count(), self.world_size)
        return (self.global_rank // devices) * devices


@dataclass
class ImageLayout:
    block_x: int = 16
    block_y: int = 16
    one_dim_block_size: int = 256
    height: Optional[int] = None
    width: Optional[int] = None

    @property
    def tile_y(self) -> int:
        if self.height is None:
            raise RuntimeError("Image layout has not been initialized")
        return (self.height + self.block_y - 1) // self.block_y

    @property
    def tile_x(self) -> int:
        if self.width is None:
            raise RuntimeError("Image layout has not been initialized")
        return (self.width + self.block_x - 1) // self.block_x

    @property
    def num_pixels(self) -> int:
        if self.height is None or self.width is None:
            raise RuntimeError("Image layout has not been initialized")
        return self.height * self.width


@dataclass
class RuntimeContext:
    """The sole owner of mutable process-local runtime state."""

    args: Any = None
    distributed: DistributedContext = field(default_factory=DistributedContext)
    device: Any = None
    logger: Any = None
    timers: Any = None
    iteration: Optional[int] = None
    densify_iteration: int = 0
    image_layout: ImageLayout = field(default_factory=ImageLayout)

    def print_rank_0(self, message: str) -> None:
        if self.distributed.global_rank == 0:
            print(message)

    def python_timer_enabled(self) -> bool:
        from utils.general_utils import check_update_at_this_iter

        return bool(
            self.args
            and self.iteration is not None
            and self.args.enable_timer
            and check_update_at_this_iter(
                self.iteration, self.args.bsz, self.args.log_interval, 1
            )
        )

    def sync_for_timer(self) -> None:
        group = self.distributed.default_group
        if self.python_timer_enabled() and group.size() > 1:
            __import__("torch").distributed.barrier(group=group)
