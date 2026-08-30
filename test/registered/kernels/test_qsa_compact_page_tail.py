"""Regression tests for the page-aligned tail of the QSA compact K/V scratch.

``_forward_trtllm_sparse`` packs the selected K/V of every row at a fixed
page-aligned stride and hands the result to FlashInfer's paged decode kernel.
The gather only ever wrote ``valid_count`` tokens per row, so the slots between
``valid_count`` and the end of the row's final page stayed at whatever the
uninitialized scratch happened to hold. The paged kernel reads whole pages and
masks the padding multiplicatively, so a NaN left in that range survives the
mask and poisons the row's output.
"""

import pytest
import torch

from sglang.srt.layers.attention.qsa.sparse_attn import (
    qwen_sparse_kv_extraction_compact_triton,
    qwen_sparse_valid_counts_triton,
)
from sglang.srt.utils import is_sm100_supported
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=60, stage="base-b-kernel-unit", runner_config="1-gpu-large")

PAGE_SIZE = 64
TOPK = 259
KV_HEADS = 1
HEAD_DIM = 128
CONTEXT = 1024
# bfloat16 quiet NaN; the same hazard exists for any dtype whose bit patterns
# include NaN, which is why the fix does not depend on the KV dtype.
NAN_PATTERN = 0x7FC0


def _poison(tensor: torch.Tensor) -> None:
    tensor.view(torch.int16).fill_(NAN_PATTERN)


def _make_case(rows, valid_counts, device, seed=0):
    generator = torch.Generator(device="cpu").manual_seed(seed)
    slots = rows * CONTEXT
    k_buffer = (
        torch.randn(slots, KV_HEADS, HEAD_DIM, generator=generator)
        .to(device)
        .to(torch.bfloat16)
    )
    v_buffer = (
        torch.randn(slots, KV_HEADS, HEAD_DIM, generator=generator)
        .to(device)
        .to(torch.bfloat16)
    )
    req_to_token = torch.arange(slots, device=device, dtype=torch.int32).view(
        rows, CONTEXT
    )
    req_indices = torch.arange(rows, device=device, dtype=torch.int32)
    seq_lens = torch.full((rows,), CONTEXT, device=device, dtype=torch.int32)
    indices = torch.full((rows, TOPK), -1, device=device, dtype=torch.int32)
    for row, count in enumerate(valid_counts):
        if count:
            picked = torch.randperm(CONTEXT, generator=generator)[:count]
            indices[row, :count] = picked.to(device).to(torch.int32)
    return k_buffer, v_buffer, req_to_token, req_indices, seq_lens, indices


def _compact(case, rows, stride, valid_counts, *, zero_tail, poison):
    k_buffer, v_buffer, req_to_token, req_indices, seq_lens, indices = case
    packed_k = torch.empty(
        (rows * stride, KV_HEADS, HEAD_DIM),
        dtype=torch.bfloat16,
        device=k_buffer.device,
    )
    packed_v = torch.empty_like(packed_k)
    if poison:
        _poison(packed_k)
        _poison(packed_v)
    else:
        packed_k.zero_()
        packed_v.zero_()
    cu_strided = (
        torch.arange(rows + 1, device=k_buffer.device, dtype=torch.int32) * stride
    )
    tail_kwargs = (
        dict(
            row_valid_counts=valid_counts,
            packed_stride=stride,
            page_size=PAGE_SIZE,
        )
        if zero_tail
        else {}
    )
    qwen_sparse_kv_extraction_compact_triton(
        k_buffer,
        v_buffer,
        req_to_token,
        req_indices,
        indices,
        seq_lens,
        cu_strided,
        packed_k,
        packed_v,
        rows,
        TOPK,
        **tail_kwargs,
    )
    return packed_k, packed_v


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
@pytest.mark.parametrize("valid_count", [0, 1, 63, 64, 65, 128, TOPK - 1, TOPK])
def test_compact_zeroes_exactly_the_partial_page_tail(valid_count):
    """Only [valid_count, page_end) is cleared; later pages stay untouched."""
    device = torch.device("cuda")
    rows = 4
    stride = ((TOPK + PAGE_SIZE - 1) // PAGE_SIZE) * PAGE_SIZE
    counts = torch.full((rows,), valid_count, device=device, dtype=torch.int32)
    case = _make_case(rows, [valid_count] * rows, device, seed=valid_count)

    counted = torch.empty(rows, dtype=torch.int32, device=device)
    qwen_sparse_valid_counts_triton(case[4], case[5], counted, rows, TOPK)
    assert torch.equal(counted, counts)

    packed_k, packed_v = _compact(
        case, rows, stride, counts, zero_tail=True, poison=True
    )
    reference_k, reference_v = _compact(
        case, rows, stride, counts, zero_tail=False, poison=False
    )

    page_end = min(
        -(-valid_count // PAGE_SIZE) * PAGE_SIZE,
        stride,
    )
    for row in range(rows):
        base = row * stride
        gathered = slice(base, base + valid_count)
        tail = slice(base + valid_count, base + page_end)
        beyond = slice(base + page_end, base + stride)

        # selected tokens are unchanged by the tail fill
        assert torch.equal(packed_k[gathered], reference_k[gathered])
        assert torch.equal(packed_v[gathered], reference_v[gathered])
        # the partial-page tail is cleared
        assert not packed_k[tail].numel() or torch.count_nonzero(packed_k[tail]) == 0
        assert not packed_v[tail].numel() or torch.count_nonzero(packed_v[tail]) == 0
        # nothing past the row's final page is written
        assert (
            torch.isnan(packed_k[beyond]).all() if beyond.stop > beyond.start else True
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_compact_without_tail_args_keeps_varlen_behaviour():
    """The varlen consumer must keep the packed-back-to-back semantics."""
    device = torch.device("cuda")
    rows, valid_count = 4, 65
    stride = ((TOPK + PAGE_SIZE - 1) // PAGE_SIZE) * PAGE_SIZE
    counts = torch.full((rows,), valid_count, device=device, dtype=torch.int32)
    case = _make_case(rows, [valid_count] * rows, device, seed=1)
    packed_k, _ = _compact(case, rows, stride, counts, zero_tail=False, poison=True)
    tail = packed_k[valid_count:stride]
    assert torch.isnan(tail).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_compact_rejects_partial_tail_arguments():
    device = torch.device("cuda")
    rows, valid_count = 2, 3
    stride = ((TOPK + PAGE_SIZE - 1) // PAGE_SIZE) * PAGE_SIZE
    counts = torch.full((rows,), valid_count, device=device, dtype=torch.int32)
    case = _make_case(rows, [valid_count] * rows, device, seed=2)
    k_buffer = case[0]
    packed = torch.empty(
        (rows * stride, KV_HEADS, HEAD_DIM), dtype=torch.bfloat16, device=device
    )
    cu_strided = torch.arange(rows + 1, device=device, dtype=torch.int32) * stride
    with pytest.raises(ValueError):
        qwen_sparse_kv_extraction_compact_triton(
            k_buffer,
            case[1],
            case[2],
            case[3],
            case[5],
            case[4],
            cu_strided,
            packed,
            packed,
            rows,
            TOPK,
            row_valid_counts=counts,
        )
    with pytest.raises(ValueError):
        qwen_sparse_kv_extraction_compact_triton(
            k_buffer,
            case[1],
            case[2],
            case[3],
            case[5],
            case[4],
            cu_strided,
            packed,
            packed,
            rows,
            TOPK,
            row_valid_counts=counts,
            packed_stride=stride,
            page_size=PAGE_SIZE - 1,
        )


@pytest.mark.skipif(
    not torch.cuda.is_available() or not is_sm100_supported(),
    reason="trtllm-gen paged decode requires SM100",
)
@pytest.mark.parametrize("rows", [1, 64])
def test_trtllm_paged_decode_is_unaffected_by_scratch_contents(rows):
    """End to end: the decode output must not depend on the scratch's prior bytes.

    Without the tail fill this fails for every valid_count that is not a whole
    multiple of the page size, including at a single row.
    """
    from flashinfer.decode import trtllm_batch_decode_with_kv_cache

    device = torch.device("cuda")
    stride = ((TOPK + PAGE_SIZE - 1) // PAGE_SIZE) * PAGE_SIZE
    pages_per_row = stride // PAGE_SIZE
    # deliberately not a multiple of PAGE_SIZE, so every row has a partial page
    valid_count = 65
    counts = torch.full((rows,), valid_count, device=device, dtype=torch.int32)
    case = _make_case(rows, [valid_count] * rows, device, seed=rows)
    query = torch.randn(rows, 8, HEAD_DIM, device=device, dtype=torch.bfloat16)
    block_tables = (
        torch.arange(rows, device=device, dtype=torch.int32)[:, None] * pages_per_row
        + torch.arange(pages_per_row, device=device, dtype=torch.int32)[None, :]
    ).contiguous()
    workspace = torch.zeros(128 * 1024 * 1024, dtype=torch.uint8, device=device)

    def decode(packed_k, packed_v):
        kc = (
            packed_k[: rows * stride]
            .view(-1, PAGE_SIZE, KV_HEADS, HEAD_DIM)
            .permute(0, 2, 1, 3)
        )
        vc = (
            packed_v[: rows * stride]
            .view(-1, PAGE_SIZE, KV_HEADS, HEAD_DIM)
            .permute(0, 2, 1, 3)
        )
        return trtllm_batch_decode_with_kv_cache(
            query=query.contiguous(),
            kv_cache=(kc, vc),
            workspace_buffer=workspace,
            block_tables=block_tables,
            seq_lens=counts,
            max_seq_len=stride,
            bmm1_scale=HEAD_DIM**-0.5,
            bmm2_scale=1.0,
        )

    clean = decode(*_compact(case, rows, stride, counts, zero_tail=False, poison=False))
    fixed = decode(*_compact(case, rows, stride, counts, zero_tail=True, poison=True))
    assert torch.isfinite(clean).all()
    assert torch.isfinite(fixed).all()
    assert torch.equal(clean, fixed)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
