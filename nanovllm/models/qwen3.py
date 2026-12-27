import torch
from torch import nn
import torch.distributed as dist
from transformers import Qwen3Config

from nanovllm.layers.activation import SiluAndMul
from nanovllm.layers.attention import Attention
from nanovllm.layers.layernorm import RMSNorm
from nanovllm.layers.linear import QKVParallelLinear,MergedColumnParallelLinear,RowParallelLinear
from nanovllm.layers.rotary_embedding import get_rope
from nanovllm.layers.embed_head import VocabParallelEmbedding,ParallelLMHead

class Qwen3Attention(nn.Module):
    def __init__(
            self,
            hidden_size:int,
            num_heads:int,
            num_kv_heads:int,
            max_positions:int=4096*32,
            head_dim:int | None=None,
            rms_norm_eps:float=1e-06,
            qkv_bias:bool=False,
            rope_theta:float=10000,
            rope_scaling:dict | None=None

    )->None:
        super().__init__()
        tp_size=dist.get_world_size()
        self.total_num_heads=num_heads
        assert self.total_num_heads %tp_size==0
        self.num_heads=self.total_num_heads//tp_size
        self.total_num_kv_heads=num_kv_heads

        assert self.total_num_kv_heads %tp_size==0
        self.num_kv_heads=self.total_num_kv_heads//tp_size

        # 用户传了head_dim就用，没有就手动计算
        self.head_dim=head_dim or hidden_size//self.total_num_heads

        self.q_size=self.num_heads*self.head_dim
        self.kv_size=self.num_kv_heads*self.head_dim
        self.scaling=self.head_dim**-0.5
        self.qkv_bias=qkv_bias

        # 输入【N，hidden】，将q,k,v合并到一块的输出:【N,(num_heads+num_kv_heads*2)*head_dim=【N，q_size + 2*kv_size】
        self.qkv_proj=QKVParallelLinear(
            hidden_size,self.head_dim,
            # 传入总头数，内部会自动切分
            self.total_num_heads,self.total_num_kv_heads,
            bias=qkv_bias
        )

        self.o_proj=RowParallelLinear(
            # 总输入维
            self.total_num_heads*self.head_dim,
            # 输出维
            hidden_size,
            bias=False
        )
#         传入的是总维度，但是在Row内部会自动把输入切分，所以内部实际用的是切分之后的输入维度


        if isinstance(rope_scaling, dict):
            rope_theta = rope_scaling.get("rope_theta", rope_theta)
        self.rotary_emb=get_rope(
            self.head_dim,
            rotary_dim=self.head_dim,
            max_position=max_positions,
            base=rope_theta
        )

        self.attn=Attention(
            self.num_heads,
            self.head_dim,
            self.scaling,
            self.num_kv_heads
        )

        if not self.qkv_bias:
            # Qwen3的QK-Norm:在最后一维归一化，可以稳定Q与K转置的点积，缓解训练不稳地，改善外推性
            self.q_norm=RMSNorm(self.head_dim,eps=rms_norm_eps)
            self.k_norm=RMSNorm(self.head_dim,eps=rms_norm_eps)


    def forward(self,positions,hidden_states):
        # hidden_states:【N,hidden】
        qkv=self.qkv_proj(hidden_states)
        # qkv【N，q_size + 2*kv_size】,q_size + 2*kv_size = (num_heads + 2*num_kv_heads) * head_dim
        # q_size*tp_size=total_num_heads×head_dim
        # 如果说head_dim=hidden/num_heads时，q_size * tp_size = hidden
        q,k,v=qkv.split([self.q_size,self.kv_size,self.kv_size],dim=-1)

        # q:【N,num_heads,head_dim】，num_heads*head_dim=q_size
        q=q.view(-1,self.num_heads,self.head_dim)
        k=k.view(-1,self.num_kv_heads,self.head_dim)
        v=v.view(-1,self.num_kv_heads,self.head_dim)

        if not self.qkv_bias:
            q=self.q_norm(q)
            k=self.k_norm(k)

        q,k=self.rotary_emb(positions,q,k)
        out=self.attn(q,k,v)
        # out:【N,num_heads,head_dim】
        # out flatten之后：【N，num_heads*head_dim】,即【N,q_size】
        output=self.o_proj(out.flatten(1,-1))
        # 最后，多卡合并，输出：【N,hidden】
        return output

class Qwen3MLP(nn.Module):
    def __init__(self,hidden_size,intermediate_size,hidden_act):
        # intermediate_size:MLP中间层维度
        super().__init__()
        self.gate_up_proj=MergedColumnParallelLinear(
            hidden_size,
            [intermediate_size]*2,
            bias=False,
        )
        self.down_proj=RowParallelLinear(
            intermediate_size,
            hidden_size,
            bias=False,
        )

        assert hidden_act=="silu"
        self.act_fn=SiluAndMul()

    def forward(self,x):
        # 输入x:【N，hidden】
        # 经过gate_up_proj,进行升维，变成【N,2*intermidate_size】,2倍是因为gate+up
        gate_up=self.gate_up_proj(x)
        # 经过silu拆成【N，intermediata_size】
        x=self.act_fn(gate_up)
        # 降维【N,hidden】
        x=self.down_proj(x)
        return x
class Qwen3DecoderLayer(nn.Module):
    def __init__(self,config):
        super().__init__()
        self.self_attn=Qwen3Attention(
            hidden_size=config.hidden_size,
            num_heads=config.num_attention_heads,
            num_kv_heads=config.num_key_value_heads,
            max_positions=config.max_position_embeddings,
            rms_norm_eps=config.rms_norm_eps,
            qkv_bias=getattr(config,"attention_bias",True),
            head_dim=getattr(config,"head_dim",None),
            rope_theta=getattr(config,"rope_theta",1000000),
            rope_scaling=getattr(config,"rope_scaling",None)
        )

        self.mlp=Qwen3MLP(
            hidden_size=config.hidden_size,
            intermediate_size=config.intermediate_size,
            hidden_act=config.hidden_act,
        )
        # 进入attention前归一化
        self.input_layernorm=RMSNorm(config.hidden_size,eps=config.rms_norm_eps)

        # 进入MLP前归一化
        self.post_attention_layernorm=RMSNorm(config.hidden_size,eps=config.rms_norm_eps)


    def forward(self,positions,hidden_states,residual):
        # 第一层：norm+attention+残差
        if residual is None:
            hidden_states,residual=self.input_layernorm(hidden_states),hidden_states
        else:
            hidden_states,residual=self.input_layernorm(hidden_states,residual)
        hidden_states=self.self_attn(positions,hidden_states)

        # 第二层：norm+mlp+残差
        hidden_states,residual=self.post_attention_layernorm(hidden_states,residual)
        hidden_states=self.mlp(hidden_states)
        return hidden_states,residual

class Qwen3Model(nn.Module):
    def __init__(self,config:Qwen3Config):
        super().__init__()
        self.embed_tokens=VocabParallelEmbedding(config.vocab_size,config.hidden_size)
        self.layers=nn.ModuleList([
            Qwen3DecoderLayer(config) for _ in range(config.num_hidden_layers)
        ])
        self.norm=RMSNorm(config.hidden_size,eps=config.rms_norm_eps)

    def forward(self,input_ids,positions):
        hidden_states=self.embed_tokens(input_ids)
        residual=None
        for layer in self.layers:
            hidden_states,residual=layer(positions,hidden_states,residual)
        hidden_states,_=self.norm(hidden_states,residual)
        return hidden_states


class Qwen3ForCausalLM(nn.Module):
    packed_modules_mapping={
        "q_proj":("qkv_proj","q"),
        "k_proj":("qkv_proj","k"),
        "v_proj":("qkv_proj","v"),
        "gate_proj":("gate_up_proj",0),
        "up_proj":("gate_up_proj",1),
    }

    def __init__(self,config):
        super().__init__()
        self.model=Qwen3Model(config)
        self.lm_head=ParallelLMHead(config.vocab_size,config.hidden_size)
        # 如果 config.tie_word_embeddings = True，让输出头和输入嵌入共享同一份权重
        # 输入嵌入和输出都是【vocab,hidden】,共享可以省一份内存
        # 共享常见于小模型，大模型通常不共享
        if config.tie_word_embeddings:
            self.lm_head.weight.data=self.model.embed_tokens.weight.data

    def forward(self,input_ids,positions):
        return self.model(input_ids,positions)

    def compute_logits(self,hidden_states):
        return self.lm_head(hidden_states)
