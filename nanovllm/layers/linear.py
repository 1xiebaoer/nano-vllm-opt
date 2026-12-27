import torch
from torch import nn
import torch.nn.functional as F
import torch.distributed as dist

def divide(numerator,denominator):
    assert numerator%denominator==0
    return numerator//denominator

class LinearBase(nn.Module):
    def __init__(self,in_features,out_features,
                 bias:bool=False,
                 tp_dim:int | None=None
                 ):
        # tp_dim:切分维度 ，None=不切，0=切输出，1=切输入
        super().__init__()
        self.tp_dim=tp_dim
        # 从 torch.distributed 拿到当前进程在并行组里的编号和总数
        self.tp_rank=dist.get_rank()
        # 总卡数
        self.tp_size=dist.get_world_size()

        self.weight=nn.Parameter(torch.empty(out_features,in_features))
        self.weight.weight_loader=self.weight_loader

        if bias:
            self.bias=nn.Parameter(torch.empty(out_features))
            self.bias.weight_loader=self.weight_loader
        else:
            self.register_parameter("bias",None)


    def forward(self,x:torch.Tensor)->torch.Tensor:
        raise NotImplementedError

class ReplicatedLinear(LinearBase):
    def __init__(self, input_size: int,output_size: int,
                 bias:bool=False):
        super().__init__(input_size,output_size,bias)

    def weight_loader(self,param:nn.Parameter,loader_weight:torch.Tensor):
        param.data.copy_(loader_weight)

    def forward(self,x:torch.Tensor)->torch.Tensor:
        return F.linear(x,self.weight,self.bias)


class ColumnParallelLinear(LinearBase):
    def __init__(self,input_size: int,output_size: int,bias:bool=False):
        tp_size=dist.get_world_size()
        super().__init__(input_size,divide(output_size,tp_size),bias,0)

    def weight_loader(self,param:nn.Parameter,loader_weight:torch.Tensor):
        param_data=param.data
        # param_data 是本卡已经建好的空权重（形状已切），所以 size(0) 就是每卡的行数
        share_size=param_data.size(self.tp_dim)

#         本卡在完整权重里面的起始行
        start_idx=self.tp_rank*share_size
        # 从完整权重里面的第tp_dim维的start-idx位置取出shared_size个元素
        loader_weight=loader_weight.narrow(self.tp_dim,start_idx,share_size)
        param_data.copy_(loader_weight)
    def forward(self,x):
        return F.linear(x,self.weight,self.bias)

class MergedColumnParallelLinear(ColumnParallelLinear):
    # MergedColumnParallelLinear就是把gate和up层合在一起进行计算，因为ffn(h) = down_proj( silu(gate_proj(h)) * up_proj(h) )，要是不合并需要带入h计算两次了，但是合并之后第0维就变为原来的两倍了，这个时候经过后面的silu就可以变为合并之前的形状了
    def __init__(self,input_size: int,output_sizes: list[int],bias:bool=False):
        self.output_sizes=output_sizes
        super().__init__(input_size,sum(output_sizes),bias)


    def weight_loader(self,param,loaded_weight,loaded_shard_id:int):
        param_data=param.data
        # loaded_shard_id,当前加载的是第几段
        # shard_offset:本段在本卡权重里的起始位置
        shard_offset=sum(self.output_sizes[:loaded_shard_id])//self.tp_size
        shard_size=self.output_sizes[loaded_shard_id]//self.tp_size
        param_data=param_data.narrow(self.tp_dim,shard_offset,shard_size)
        loaded_weight=loaded_weight.chunk(self.tp_size,self.tp_dim)[self.tp_rank]
        param_data.copy_(loaded_weight)

class QKVParallelLinear(ColumnParallelLinear):
    def __init__(self,hidden_size:int,head_size:int,total_num_heads:int,total_num_kv_heads:int | None=None,bias:bool=False):
        tp_size=dist.get_world_size()
        total_num_kv_heads=total_num_kv_heads or total_num_heads
        self.head_size=head_size
        self.num_heads=divide(total_num_heads,tp_size)
        self.num_kv_heads=divide(total_num_kv_heads,tp_size)
        # Q,K,V合并后的输出维
        output_size=(total_num_heads+2*total_num_kv_heads)*self.head_size
        super().__init__(hidden_size,output_size,bias)

    def weight_loader(self,param,loaded_weight,loaded_shard_id:str):
        param_data=param.data
        assert loaded_shard_id in ["q","k","v"]
        if loaded_shard_id=="q":
            shard_size=self.num_heads*self.head_size
            shard_offset=0
        elif loaded_shard_id=="k":
            shard_size=self.num_kv_heads*self.head_size
            shard_offset=self.num_heads*self.head_size
        else:
            shard_size=self.num_kv_heads*self.head_size
            shard_offset=self.num_heads*self.head_size+self.num_kv_heads*self.head_size

        param_data=param_data.narrow(self.tp_dim,shard_offset,shard_size)
        loaded_weight=loaded_weight.chunk(self.tp_size,self.tp_dim)[self.tp_rank]
        param_data.copy_(loaded_weight)

class RowParallelLinear(LinearBase):
    def __init__(self,input_size: int,output_size: int,bias:bool=False):
        tp_size=dist.get_world_size()
        super().__init__(divide(input_size,tp_size),output_size,bias,1)


    def weight_loader(self,param:nn.Parameter,loaded_weight:torch.Tensor):
        param_data=param.data
        if param.data.ndim==1:
            param_data.copy_(loaded_weight)
            return
        shard_size=param_data.size(self.tp_dim)
        start_idx=self.tp_rank*shard_size
        loaded_weight=loaded_weight.narrow(self.tp_dim,start_idx,shard_size)
        param_data.copy_(loaded_weight)

    def forward(self,x):
        y=F.linear(x,self.weight, self.bias if self.tp_rank==0  else None)
        if self.tp_size>1:
            dist.all_reduce(y)
        return y








