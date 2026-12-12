"""Final SeGo-WAM attention, True entries allow attention."""

from dataclasses import dataclass
import torch


@dataclass(frozen=True)
class BlockSpec:
    name: str
    seq_len: int
    tokens_per_frame: int
    start: int = 0
    end: int = 0


def build_joint_attention_masks(
    *,
    world_blocks,
    action_seq_len,
    video_to_video_mask,
    device,
    semantic_grid=None,
    view_layout="robotwin_t",
):
    blocks = []
    cursor = 0
    for block in world_blocks:
        blocks.append(
            BlockSpec(
                block.name,
                block.seq_len,
                block.tokens_per_frame,
                cursor,
                cursor + block.seq_len,
            )
        )
        cursor += block.seq_len
    present = {block.name: block for block in blocks}
    if not {"depth", "semantic"} <= set(present):
        raise ValueError("Depth and semantic streams are required")
    action = slice(cursor, cursor + action_seq_len)
    mask = torch.zeros((cursor + action_seq_len,) * 2, dtype=torch.bool, device=device)
    for block in blocks:
        mask[block.start : block.end, block.start : block.end] = video_to_video_mask(
            video_seq_len=block.seq_len,
            video_tokens_per_frame=block.tokens_per_frame,
            device=device,
        )
    mask[action, action] = True
    depth, semantic = present["depth"], present["semantic"]
    mask[action, depth.start : depth.end] = True
    frames, height, width = map(int, semantic_grid)
    if (
        min(frames, height, width) <= 0
        or height * width != semantic.tokens_per_frame
        or frames * height * width != semantic.seq_len
    ):
        raise ValueError("Semantic token grid must align with its camera layout")
    if view_layout == "libero_horizontal":
        if width % 2:
            raise ValueError("LIBERO semantic token width must be even")
        readable = (torch.arange(width, device=device) < width // 2)[None, :].expand(
            height, width
        )
    elif view_layout == "robotwin_t":
        if height % 3:
            raise ValueError("RoboTwin semantic token height must be divisible by three")
        readable = (torch.arange(height, device=device) < height * 2 // 3)[:, None].expand(
            height, width
        )
    else:
        raise ValueError(f"Unsupported semantic camera layout: {view_layout}")
    mask[action, semantic.start : semantic.end] = readable.reshape(-1).repeat(frames)
    mask[depth.start : depth.end, semantic.start : semantic.end] = True
    mask[semantic.start : semantic.end, depth.start : depth.end] = True
    for query in blocks:
        rows = slice(
            query.start, query.start + min(query.tokens_per_frame, query.seq_len)
        )
        for key in blocks:
            mask[rows, key.start + min(key.tokens_per_frame, key.seq_len) : key.end] = (
                False
            )
        mask[rows, action] = False
    return mask
