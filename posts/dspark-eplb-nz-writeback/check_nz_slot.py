"""Single-device BF16 NZ slice control and bounded writeback test.

Use a free device exposed as NPU 0 in an Ascend environment with the compiled
swap_blocks_batch operator. Synthetic data only. Set G72_REAL=1 to include
two model-sized tensors. Only the D2D comparisons count towards PASS.
"""
import os
import torch
import torch_npu as npu

torch.npu.set_device(0)
npu.npu.config.allow_internal_format = True
print("torch", torch.__version__, "torch_npu", getattr(npu, "__version__", "?"))
torch.set_num_threads(2)
rng = torch.Generator().manual_seed(27565)

def require(ok, msg):
    if not ok:
        raise RuntimeError(msg)

def read(t):
    # 整栈转 ND，避免用待验证的单槽复制操作读回。
    return npu.npu_format_cast(t, 2).cpu()

def vec(values):
    return torch.tensor(values, device="cpu", dtype=torch.int64)

def check(mode, fmt, pairs, old, new):
    dst = npu.npu_format_cast(old.npu(), fmt)
    src = torch.empty_like(dst)
    src.copy_(npu.npu_format_cast(new.npu(), fmt))
    torch.npu.synchronize()
    require(dst.device == src.device and dst.device.type == "npu", "device mismatch")
    require(dst.data_ptr() != src.data_ptr(), "aliased allocations")
    require(dst.stride() == src.stride(), "stride mismatch")
    e, k, n = old.shape
    require(e == 9 and k % 16 == n % 16 == 0, "unexpected dimensions")
    size = k * n * old.element_size()
    for t, expected in ((dst, old), (src, new)):
        require(t.dtype == torch.bfloat16 and t.shape == old.shape, "shape or type mismatch")
        require(int(npu.get_npu_format(t)) == fmt, "unexpected tensor format")
        require(t.is_contiguous() and t.storage_offset() == 0, "not a full contiguous stack")
        require(int(npu.get_storage_size(t)) == t.numel(), "unexpected physical padding")
        require(t.nbytes == size * e and t.stride(0) == k * n, "invalid slot stride")
        require(torch.equal(read(t), expected), "incorrect initial values")
    expected = old.clone()
    require(len(set(d for s,d in pairs)) == len(pairs), "duplicate destination")
    for s,d in pairs:
        require(0 <= s < e and 0 <= d < e, "out-of-bounds slot")
        expected[d] = new[s]

    if mode == "slice":
        i, j = pairs[0]
        require(len(pairs) == 1 and i == j, "invalid control")
        dst[j].copy_(src[i], non_blocking=True)
    else:
        # 2 是 swap_blocks_batch 的设备到设备方向代码。
        torch.ops._C_ascend.swap_blocks_batch(
            vec([src.data_ptr() + s * size for s,d in pairs]),
            vec([dst.data_ptr() + d * size for s,d in pairs]),
            vec([size] * len(pairs)), 2)
    torch.npu.synchronize()
    got = read(dst)
    bad = [j for j in range(e) if not torch.equal(got[j], expected[j])]
    intact = torch.equal(read(src), new)
    whole = torch.equal(got, new)
    print("G72", mode, (e,k,n), "fmt", fmt, "src_dst", pairs,
          "bad", bad, "whole_src", whole, "src_ok", intact)
    return not bad and intact

def run_shape(shape, mode):
    # 每槽内容不同，同一位置的新旧值域不相交。重复调用使用同一随机种子。
    rng.manual_seed(27565)
    old = torch.randint(-64, 64, shape, generator=rng, dtype=torch.int16).to(torch.bfloat16)
    new = old + 128
    if mode == "slice":
        cases = [(2, [(0,0)]), (29, [(1,1)]), (29, [(8,8)]), (29, [(0,0)])]
    else:
        cases = [(29, [(0,0)]), (29, [(1,1),(8,8)]),
                 (29, [(0,0),(2,2),(4,4)]), (29, [(0,7),(8,0),(8,2)])]
    results = [check(mode, fmt, pairs, old, new) for fmt,pairs in cases]
    return results

shapes = [(9,32,64), (9,32,32)]
if os.environ.get("G72_REAL") == "1":
    shapes += [(9,5120,4608), (9,2304,5120)]
for shape in shapes:
    run_shape(shape, "slice")

# 原始 torch-npu 对照运行完毕后才加载 Ascend 扩展。
if not hasattr(torch.ops._C_ascend, "swap_blocks_batch"):
    import vllm_ascend.vllm_ascend_C
require(hasattr(torch.ops._C_ascend, "swap_blocks_batch"), "missing swap_blocks_batch")
results = []
for shape in shapes:
    results.extend(run_shape(shape, "d2d"))
print("G72 D2D PASS", sum(results), "/", len(results))
require(all(results), "one or more D2D comparisons failed")
