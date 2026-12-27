import torch
from torch import nn
import torch.nn.functional as F
import torch.distributed as dist

from nanovllm.utils.context import get_context

class VocabParallelEmbedding(nn.Module):

    def __init__(self,
                 num_embeddings:int,
                 embedding_dim:int):
        super().__init__()
        self.tp_size=dist.get_world_size()
        self.tp_rank=dist.get_rank()
        assert num_embeddings%self.tp_size==0
        self.num_embeddings=num_embeddings
        self.num_embeddings_per_partition=num_embeddings//self.tp_size
        self.vocab_start_idx=self.num_embeddings_per_partition*self.tp_rank
        self.vocab_end_idx=self.num_embeddings_per_partition*self.tp_rank+self.num_embeddings_per_partition
        self.weight=nn.Parameter(torch.empty(self.num_embeddings_per_partition,embedding_dim))
        self.weight.weight_loader = self.weight_loader

    def weight_loader(self,param:nn.Parameter,loaded_weight:torch.Tensor):
        param_data=param.data
        shard_size=param_data.size(0)
        start_idx=self.tp_rank*shard_size
        loaded_weight=loaded_weight.narrow(0,start_idx,shard_size)
        param_data.copy_(loaded_weight)

    def forward(self,x:torch.Tensor):
        if self.tp_size>1:
            mask=(x>=self.vocab_start_idx) & (x<self.vocab_end_idx)
            # 把全局id转换成本卡对应的索引
            x=mask*(x-self.vocab_start_idx)
        # 对于输入的token id，如果属于本卡就正常计算，不属于的话就置0，要不然下面查表会报错
        y=F.embedding(x,self.weight)
        if self.tp_size>1:
            # mask形状【batch】，unsequeeze(1)-》【batch，1】-》广播到{【batch,dim】,不属于本卡的地方*0

            y=mask.unsqueeze(1)*y
            dist.all_reduce(y)
        return y

    # 所以词表嵌入多卡并行时输入并不切分，而是全部输入，对应的token id对应的词表在该卡就正常计算，不属于就置0，最后合并

class ParallelLMHead(VocabParallelEmbedding):
    def __init__(self,
                 num_embeddings:int,
                 embedding_dim:int,
                 bias:bool=False):
        assert not bias
        super().__init__(num_embeddings,embedding_dim)


    def forward(self,x:torch.Tensor):

        context=get_context()
        if context.is_prefill:
            last_indices=context.cu_seqlens_q[1:]-1
            x=x[last_indices].contiguous()
        # 本卡权重【batch,vocab/tp_size】
        logits=F.linear(x,self.weight)
        if self.tp_size>1:
            all_logits=[torch.empty_like(logits) for _ in range(self.tp_size)] if self.tp_rank==0 else None
            # dist.gather，把每个卡里面的logits送过来拼接，最后在最后一维拼接，变成【batch,vocab】
            dist.gather(logits,all_logits,0)
            logits=torch.cat(all_logits,-1) if self.tp_rank==0 else None

        return logits