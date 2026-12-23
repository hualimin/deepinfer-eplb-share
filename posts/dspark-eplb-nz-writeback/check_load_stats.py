"""CPU illustration of EPLB statistics packing. No checkpoint or NPU required."""

import torch


def pack_and_sum(parts):
    rows = [x.reshape(-1, x.shape[-1]) for x in parts]
    if len({x.shape[-1] for x in rows}) > 1:
        rows = [x.flatten() for x in rows]
    sizes = [x.shape[0] for x in rows]
    packed = torch.cat(rows)
    # Two identical simulated ranks, so the expected elementwise sum is 2*x.
    # A worker would use all_reduce(packed, group=group.device_group) here.
    summed = packed + packed
    restored = [p.reshape(t.shape) for p, t in zip(summed.split(sizes), parts)]
    for actual, x in zip(restored, parts):
        torch.testing.assert_close(actual, x * 2, atol=0, rtol=0)
    print("split", sizes, "packed", tuple(packed.shape), "restored",
          [tuple(t.shape) for t in restored])
    return restored


if __name__ == "__main__":
    target = torch.tensor([[[1, 2, 0, 1], [3, 0, 1, 0]]])
    draft = torch.tensor([[[4, 1]]])
    restored = pack_and_sum([target, draft])
    print("values", [x.squeeze(0).tolist() for x in restored])

    # One bucket with the model's layer/column counts.
    x = torch.arange(40 * 384).reshape(1, 40, 384)
    y = torch.arange(3 * 128).reshape(1, 3, 128)
    try:
        torch.cat([x.reshape(-1, 384), y.reshape(-1, 128)])
    except RuntimeError as error:
        print("old cat:", error)
    else:
        raise AssertionError("Expected the mixed-width concatenation to fail")
    pack_and_sum([x, y])
    # Same width and two buckets. The old 2D row packing stays in effect.
    pack_and_sum([y.expand(2, -1, -1), y.expand(2, -1, -1)])
