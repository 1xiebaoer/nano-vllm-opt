import torch
from torch import nn
import triton
import triton.language as tl

from flash_attn import flash_attn_varlen_func,flash_attn_with_kvcache
from nanovllm.utils.context import get_context


@triton.jit
def store_kv_cache_kernel(
        key_str,
        key_stride,
        value_str,
        value_stride,
        k_cache_ptr,
        v_cache_ptr,
        slot_mapping_ptr,
        D:tl.constexpr
):
    # 第几个进程，每个进程一个token，也就是说当前进程的编号
    idx=tl.program_id(0)
    # 当前token要读到哪个slot:slot起始位置+当前token的编号
    slot=tl.load(slot_mapping_ptr+idx)
    if slot==-1:return
    # 当前token的k/v地址范围：跳过前面idx个token,从初始位置：idx*key_stride+0到该token的末位置：idx*key_stride+D
    key_offsets=idx*key_stride+tl.arange(0,D)
    value_offsets=idx*value_stride+tl.arange(0,D)

    # 根据token的k/v地址范围读取对应的值
    key=tl.load(key_str+key_offsets)
    value=tl.load(value_str+value_offsets)

    # 计算cache里面目标行的地址，这里slot为全局编号，前面slot个token的末尾，即slot*D,再加上（0，D)
    cache_offsets=slot*D+tl.arange(0,D)
    # 存储对应的k,V
    tl.store(k_cache_ptr+cache_offsets,key)
    tl.store(v_cache_ptr+cache_offsets,value)


# 不使用triton kernel
def store_kvcache(key: torch.Tensor, value: torch.Tensor, k_cache: torch.Tensor, v_cache: torch.Tensor, slot_mapping: torch.Tensor):
    #     key:   [N, num_heads, head_dim]
#     value: [N, num_heads, head_dim]
#     k_cache, v_cache: [num_blocks, block_size, num_heads, head_dim]
# 对于kv cahce,每行就是一个槽位，如果不使用page attention，kv cahce应该是 [num_blocks * block_size, num_heads, head_dim]，第0维每行就是一个槽位，如果slot=5,没有page attention时就是直接第5个，有page attention就是【0，5】，第0块的第5行，
# slot范围应该是0~num_blocks*block_size-1
#     slot_mapping: [N]

    N,num_heads,head_dim=key.shape
    # D：一个token的kv长度
    D=num_heads*head_dim


    # 把cache前两维展平
    # k_cache, v_cache: [num_blocks, block_size, num_heads, head_dim]
    # k_cache_flat: [num_blocks * block_size, D]
    # (-1,D):保留最后一维，其余全塞进-1

    k_cache_flat=k_cache.view(-1,D)
    v_cache_flat=v_cache.view(-1,D)
    # 如果slot_mapping=-1,说明这个token不需要存，必须过滤掉
    valid= slot_mapping!=-1
    if not valid.all():
        key=key[valid]
        value=value[valid]
        slot_mapping=slot_mapping[valid]

    # 这里key,value从三维【N,num_heads,head_dim】变成二维【N，D】，然后k_cache,v_cache从四维变成二维【num_block*block_size,D】
    # 这个时候把key,value写入k_cache,v_cache,此时k_cache,v_cache的每一行就是一个key/value,所以此时一共写入N个
    key_flat=key.reshape(-1,D)
    value_flat=value.reshape(-1,D)

    k_cache_flat[slot_mapping]=key_flat
    v_cache_flat[slot_mapping]=value_flat

# 使用triton  kernel
def store_kvcache_kernel(key: torch.Tensor, value: torch.Tensor, k_cache: torch.Tensor, v_cache: torch.Tensor, slot_mapping: torch.Tensor):
    N,num_heads,head_dim=key.shape
    D=num_heads*head_dim

    # stride(-1)==1表示最后一个维度在内存里是挨着的，这样才能在内部进行线性的地址计算
    assert key.stride(-1)==1 and value.stride(-1)==1
    # key的形状是【N,num_heads,head_dim】,strid（1）是跨过一个heads走多少元素，等于head_dim说明【num_heads，head_dim】这两维是紧密排列的
    assert key.stride(1)==head_dim and value.stride(1)==head_dim

#   k_cache【num_block,block_size,num_heads,head_dim】,stride(1)是跨过一个block_size走多少元素，等于D说明一个“槽位”恰好占D个连续元素
    assert  k_cache.stride(1)==D and v_cache.stride(1)==D

    # 每个token一个slot
    assert slot_mapping.numel()==N

#     启动kernel
    store_kv_cache_kernel[(N,)](
        key,key.stride(0),
        value,value.stride(0),
        k_cache,v_cache,
        slot_mapping,
        D
    )

class Attention(nn.Module):
    def __init__(self,
                 num_heads,
                 head_dim,
                 scale,
                 num_kv_heads
                 ):
        super().__init__()
        self.num_heads=num_heads
        self.head_dim=head_dim
        self.scale=scale
        self.num_kv_heads=num_kv_heads
        self.k_cache=self.v_cache=torch.tensor([])

    def forward(self,q,k,v):
        context=get_context()
        k_cache,v_cache=self.k_cache,self.v_cache

#         传统推理里面q,k,v都是【B，heads,L,dim】，这里是【num_tokens,heads,dim】，
#         存的是同样的数据，只是形式不一样，核心区别是把batch和序列长度维合并了，就是把所有序列拼一块
#         拼成一块之后就不需要考虑不同序列长度不一样了，减少了padding的浪费，而要想区分这个合并之后的num_tokens序列，就需要靠cu_seqlens来区分

        if k_cache.numel() and v_cache.numel():
            # store_kvcache(k,v,k_cache,v_cache,context.slot_mapping)
            store_kvcache_kernel(k,v,k_cache,v_cache,context.slot_mapping)

        if context.is_prefill:
            if context.block_tables is not None:
                k,v=k_cache,v_cache

            out=flash_attn_varlen_func(q,k,v,
                                       max_seqlen_q=context.max_seqlen_q,
                                       cu_seqlens_q=context.cu_seqlens_q,
                                       max_seqlen_k=context.max_seqlen_k,
                                       cu_seqlens_k=context.cu_seqlens_k,
                                       softmax_scale=self.scale,
                                       causal=True,
                                       block_table=context.block_tables)
        else:
            # decode（含投机）：把 [num_tokens, H, D] 还原成 [batch, seqlen_q, H, D]
            # seqlen_q == 1 时（普通 decode）和原来的行为完全一致
            bs = context.context_lens.numel()
            seqlen_q = q.size(0) // bs
            out = flash_attn_with_kvcache(
                q.reshape(bs, seqlen_q, q.size(1), q.size(2)),
                k_cache, v_cache,
                cache_seqlens=context.context_lens,
                block_table=context.block_tables,
                softmax_scale=self.scale,
                causal=True,
            )
            out = out.reshape(-1, out.size(-2), out.size(-1))


        return out







