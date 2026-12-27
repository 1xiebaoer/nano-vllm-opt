import pickle
import torch
import torch.distributed as dist
from multiprocessing.synchronize import Event
from multiprocessing.shared_memory import SharedMemory
import os
import time


from nanovllm.config import Config
from nanovllm.engine.sequence import Sequence
from nanovllm.models.qwen3 import Qwen3ForCausalLM
from nanovllm.layers.sampler import Sampler
from nanovllm.utils.context import set_context, get_context, reset_context
from nanovllm.utils.loader import load_model

from nanovllm.engine.spec_sampler import spec_sample

class ModelRunner:
    def __init__(self,config:Config,rank:int,event:Event | list[Event]):
        self.spec_enabled = os.getenv("NANOVLLM_SPEC", "0") == "1"
        # 投机专用：q_len 固定为 k+1 的 CUDA Graph（只支持 bs=1）
        self.spec_k = int(os.getenv("NANOVLLM_SPEC_K", "2"))
        self.spec_bs_list=sorted({int(x) for x in
                                  os.getenv("NANOVLLM_SPEC_BS", "1,2,4,8,16,32").split(",")})
        self.spec_graph = {}

        self.spec_n = 0
        # 诊断开关：加了 cuda.synchronize，会拖慢 e2e，只用来读 [spec] 统计
        self.profile = os.getenv("NANOVLLM_PROFILE", "0") == "1"
        # 投机路径的耗时统计（只用于诊断，不影响逻辑）
        self._t_eager = 0.0
        self._n_eager = 0
        self._t_samp = 0.0
        self._n_samp = 0
        self.config=config
        hf_config=config.hf_config
        self.dtype=getattr(hf_config,"dtype",None) or hf_config.torch_dtype

        self.block_size=config.kvcache_block_size
        # enforce_eager=True时会同时关闭CUDA Graph 和torch compile两项优化，用于调试，排错，或者避免不兼容问题
        self.enforce_eager=config.enforce_eager
        # 张量并行的总卡数
        self.world_size=config.tensor_parallel_size
        self.rank=rank
        self.event=event
        # 初始化 PyTorch 分布式通信后端（NCCL），用于多卡间的张量同步
        dist.init_process_group("nccl","tcp://localhost:2333",world_size=self.world_size,rank=rank)
#       将当前进程绑定到对应的GPU上
        torch.cuda.set_device(rank)

        default_dtype=torch.get_default_dtype()
        torch.set_default_dtype(self.dtype)
        torch.set_default_device("cuda")

        self.model=Qwen3ForCausalLM(hf_config)
        load_model(self.model,config.model)

        #W8A16权重量化
        if os.getenv("NANOVLLM_W8","0") == "1":
            from nanovllm.layers.w8a16 import quantize_model
            _t0=time.perf_counter()
            _n,_freed=quantize_model(self.model)
            print(f"[W8] 量化 {_n} 个线性层，省 {_freed / 1e9:.2f} GB，用时 {time.perf_counter() - _t0:.1f}s")





        self.sampler=Sampler()

        self.warmup_model()
        self.allocate_kv_cache()

        if not self.enforce_eager:
            self.capture_cudagraph()

        torch.set_default_device("cpu")
        torch.set_default_dtype(default_dtype)

        if self.world_size>1:
            if rank==0:
                self.shm=SharedMemory(name="nanovllm",create=True,size=2**20)
                dist.barrier()
            else:
                dist.barrier()
                self.shm=SharedMemory(name="nanovllm")
                self.loop()
    #          释放共享内存，销毁进程组
    def exit(self):
        if self.world_size>1:
            self.shm.close()
            dist.barrier()
            if self.rank==0:
                self.shm.unlink()

        if not self.enforce_eager:
            del self.graphs,self.graph_pool
        if self.profile and self._n_eager:
            print(f"[spec] 前向均值 {self._t_eager/self._n_eager*1000:.1f} ms  ({self._n_eager} 次)")
        if self.profile and self._n_samp:
            print(f"[spec] 采样均值 {self._t_samp/self._n_samp*1000:.2f} ms  ({self._n_samp} 次)")
        torch.cuda.synchronize()
        dist.destroy_process_group()
    # 不断从共享内存读取指令并执行
    def loop(self):
        while True:
            method_name,args=self.read_shm()
            self.call(method_name,*args)
            if method_name=="exit":
                break

    def read_shm(self):
        assert self.world_size>1 and self.rank>0
        self.event.wait()
        n=int.from_bytes(self.shm.buf[0:4],"little")
        method_name,*args=pickle.loads(self.shm.buf[4:n+4])
        self.event.clear()
        return method_name,args

    def write_shm(self,method_name,*args):
        assert self.world_size>1 and self.rank==0
        data=pickle.dumps([method_name,*args])
        n=len(data)
        self.shm.buf[0:4]=n.to_bytes(4,"little")
        self.shm.buf[4:n+4]=data
        for event in self.event:
            event.set()

    def call(self,method_name,*args):
        if self.world_size>1 and self.rank==0:
            self.write_shm(method_name,*args)
        method=getattr(self,method_name)
        return method(*args)

    def warmup_model(self):
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        # max_num_batched_tokens:一个 iteration 里所有请求的 token 总数上限
        # max_model_len:单请求的最大序列长度（prompt + 生成）
        max_num_batched_tokens,max_model_len=self.config.max_num_batched_tokens,self.config.max_model_len
        # 每个假序列的最小长度
        seq_len=min(max_num_batched_tokens,max_model_len)
        # 计算序列个数
        num_seqs=min(max_num_batched_tokens//seq_len,self.config.max_num_seqs)

        seqs=[Sequence([0]*seq_len) for _ in range(num_seqs)]
        for seq in seqs:
            seq.num_scheduled_tokens=seq_len
        self.run(seqs,True)
        torch.cuda.empty_cache()

    def allocate_kv_cache(self):
        config=self.config
        hf_config=config.hf_config
        free,total=torch.cuda.mem_get_info()
        used=total-free

        peak=torch.cuda.memory_stats()["allocated_bytes.all.peak"]
        current=torch.cuda.memory_stats()["allocated_bytes.all.current"]

        num_kv_heads=hf_config.num_key_value_heads //self.world_size
        head_dim=getattr(hf_config,"head_dim",hf_config.hidden_size//hf_config.num_attention_heads)
        # 一个block的kv cache占多少字节
        block_bytes=2*hf_config.num_hidden_layers*self.block_size*num_kv_heads*head_dim*self.dtype.itemsize
        config.num_kvcache_blocks=int(total*config.gpu_memory_utilization-used-peak+current)//block_bytes
        assert config.num_kvcache_blocks>0

        if self.rank==0:
            print(f"[KV Cache] num_kvcache_blocks = {config.num_kvcache_blocks}")
            print(f"[KV Cache] KV 容量 = {config.num_kvcache_blocks * self.block_size} tokens")

        self.kv_cache=torch.empty(2,hf_config.num_hidden_layers,config.num_kvcache_blocks,self.block_size,num_kv_heads,head_dim)
        layer_id=0
        for module in self.model.modules():
            if hasattr(module,"k_cache") and hasattr(module,"v_cache"):
                module.k_cache=self.kv_cache[0,layer_id]
                module.v_cache=self.kv_cache[1,layer_id]
                layer_id+=1


    def prepare_block_tables(self,seqs:list[Sequence]):
        max_len=max(len(seq.block_table) for seq in seqs)
        block_tables=[seq.block_table +[-1]*(max_len-len(seq.block_table)) for seq in seqs]
        block_tables=torch.tensor(block_tables,dtype=torch.int32,pin_memory=True).cuda(non_blocking=True)
        return block_tables


    def prepare_prefill(self,seqs:list[Sequence]):
        input_ids=[]
        positions=[]
        cu_seqlens_q=[0]
        cu_seqlens_k=[0]
        max_seqlen_q=0
        max_seqlen_k=0
        slot_mapping=[]
        block_tables=None
        for seq in seqs:
            if seq.num_scheduled_tokens==1 and not seq.is_prefill:
                seqlen_q=1
                seqlen_k=len(seq)
                input_ids.append(seq.last_token)
                positions.append(len(seq)-1)
                start=seq.num_cached_tokens
                end=start+1
            else:
                start = seq.num_cached_tokens
                seqlen_q = seq.num_scheduled_tokens
                end = start + seqlen_q
                seqlen_k = end
                input_ids.extend(seq[start:end])
                positions.extend(range(start, end))

            cu_seqlens_q.append(cu_seqlens_q[-1]+seqlen_q)
            cu_seqlens_k.append(cu_seqlens_k[-1]+seqlen_k)

            max_seqlen_q=max(max_seqlen_q,seqlen_q)
            max_seqlen_k=max(max_seqlen_k,seqlen_k)
            if not seq.block_table:
                continue
            start_block=start//self.block_size
            end_block=(end+self.block_size-1)//self.block_size

            assert end_block <= len(seq.block_table), f"Block out of bounds: {end_block} > {len(seq.block_table)}"
            for i in range(start_block,end_block):
                slot_start=seq.block_table[i]*self.block_size
                if i==start_block:
                    slot_start+=start%self.block_size
                if i!=end_block-1:
                    slot_end=seq.block_table[i]*self.block_size+self.block_size
                else:
                    slot_end=seq.block_table[i]*self.block_size+end-i*self.block_size

                slot_mapping.extend(range(slot_start,slot_end))
        if cu_seqlens_k[-1]>cu_seqlens_q[-1]:
            block_tables=self.prepare_block_tables(seqs)
        input_ids = torch.tensor(input_ids, dtype=torch.int64, pin_memory=True).cuda(non_blocking=True)
        positions = torch.tensor(positions, dtype=torch.int64, pin_memory=True).cuda(non_blocking=True)
        cu_seqlens_q = torch.tensor(cu_seqlens_q, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)
        cu_seqlens_k = torch.tensor(cu_seqlens_k, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)
        slot_mapping = torch.tensor(slot_mapping, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)
        set_context(True,cu_seqlens_q,cu_seqlens_k,max_seqlen_q,max_seqlen_k,slot_mapping,None,block_tables)
        return input_ids,positions

    def prepare_decode(self,seqs:list[Sequence]):
        input_ids=[]
        positions=[]
        slot_mapping=[]
        context_lens=[]
        n=(self.spec_k+1) if any(seq.draft_ids for seq in seqs)else 1
        for seq in seqs:
            # 未投机解码
            # input_ids.append(seq.last_token)
            # positions.append(len(seq)-1)
            # context_lens.append(len(seq))
            # slot_mapping.append(seq.block_table[-1]*self.block_size+seq.last_block_num_tokens-1)
            toks=[seq.last_token]+list(seq.draft_ids)[:n-1]
            if len(toks)<n:
                toks+=[0]*(n-len(toks))
            start=len(seq)-1
            input_ids.extend(toks)
            positions.extend(range(start,start+n))
            context_lens.append(len(seq)+n-1)
            for i in range(n):
                pos=start+i
                blk=seq.block_table[pos//self.block_size]
                slot_mapping.append(blk*self.block_size+pos%self.block_size)


        input_ids = torch.tensor(input_ids, dtype=torch.int64, pin_memory=True).cuda(non_blocking=True)
        positions = torch.tensor(positions, dtype=torch.int64, pin_memory=True).cuda(non_blocking=True)
        slot_mapping = torch.tensor(slot_mapping, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)
        context_lens = torch.tensor(context_lens, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)

        block_tables=self.prepare_block_tables(seqs)
        set_context(False,slot_mapping=slot_mapping,context_lens=context_lens,block_tables=block_tables)
        return input_ids, positions

    def prepare_sample(self,seqs:list[Sequence]):
        temperature=[seq.temperature for seq in seqs]
        temperature = torch.tensor(temperature, dtype=torch.float32, pin_memory=True).cuda(non_blocking=True)
        return temperature
    @torch.inference_mode()
    def run_model(self,input_ids:torch.Tensor,positions:torch.Tensor,is_prefill:bool):
        if is_prefill or self.enforce_eager or input_ids.size(0)>512:
            return self.model.compute_logits(self.model(input_ids,positions))
        else:
            bs=input_ids.size(0)
            context=get_context()
            graph=self.graphs[next(x for x in self.graph_bs if x>=bs)]
            graph_vars=self.graph_vars
            graph_vars["input_ids"][:bs]=input_ids
            graph_vars["positions"][:bs]=positions
            graph_vars["slot_mapping"].fill_(-1)
            graph_vars["slot_mapping"][:bs]=context.slot_mapping
            graph_vars["context_lens"].zero_()
            graph_vars["context_lens"][:bs]=context.context_lens
            graph_vars["block_tables"][:bs,:context.block_tables.size(1)]=context.block_tables
            graph.replay()
            return self.model.compute_logits(graph_vars["outputs"][:bs])

    @torch.inference_mode()
    def run(self,seqs:list[Sequence],is_prefill:bool)->list[list[int]]:
        # 投机路径：只要有一条带草稿就走，其余序列用 padding 对齐到同样的行数
        if(self.spec_enabled and self.rank==0  and not is_prefill
         and any(s.draft_ids for s in seqs)):
            bs=len(seqs)
            n=self.spec_k+1
            bucket=next((b for b in self.spec_bs_list if b>=bs and b in self.spec_graph),None)
            input_ids,positions=self.prepare_decode(seqs)
            if bucket is not None:
                ctx=get_context()
                graph,gv=self.spec_graph[bucket]
                gv["input_ids"][:bs*n]=input_ids
                gv["positions"][:bs*n]=positions
                gv["slot_mapping"].fill_(-1)
                gv["slot_mapping"][:bs*n]=ctx.slot_mapping
                gv["context_lens"].zero_()
                gv["context_lens"][:bs]=ctx.context_lens
                gv["block_tables"][:bs,:ctx.block_tables.size(1)]=ctx.block_tables
                graph.replay()
                logits=self.model.compute_logits(gv["outputs"][:bs*n]).view(bs,n,-1)
            else:
                logits=self.model.compute_logits(self.model(input_ids,positions)).view(bs,n,-1)
            reset_context()

            draft=torch.tensor([list(s.draft_ids)[:n-1]+[-1]*(n-1-len(s.draft_ids)) for s in seqs],dtype=torch.long,device=logits.device)
            temps=self.prepare_sample(seqs)
            tokens,_=spec_sample(logits,draft,temps,greedy=all(s.temperature<1e-3 for s in seqs))
            return tokens

        # 新加：将切片时prefill里面混合的decode拿出来走CUDA Graph:
        if is_prefill and os.getenv("NANOVLLM_SPLIT", "0") == "1":
            dec = [s for s in seqs if not s.is_prefill]
            pre = [s for s in seqs if s.is_prefill]
            token_ids = []
            if dec:
                ids, pos = self.prepare_decode(dec)
                logits = self.run_model(ids, pos, False)
                rows = self.sampler(logits, self.prepare_sample(dec)).tolist()
                assert len(rows) == len(dec), f"decode 行数不匹配: {len(rows)} vs {len(dec)}"
                token_ids += [[t] for t in rows]
                reset_context()
            if pre:
                ids, pos = self.prepare_prefill(pre)
                logits = self.run_model(ids, pos, True)
                token_ids += [[t] for t in self.sampler(logits, self.prepare_sample(pre)).tolist()]
                reset_context()
            return token_ids
        #
        input_ids, positions = self.prepare_prefill(seqs) if is_prefill else self.prepare_decode(seqs)
        temperature=self.prepare_sample(seqs) if self.rank==0 else None
        logits=self.run_model(input_ids,positions,is_prefill)
        if self.rank==0:
            if all(seq.temperature<1e-3 for seq in seqs):
                token_ids=logits.float().argmax(dim=-1).tolist()
            else:
                token_ids=self.sampler(logits,temperature).tolist()
        else:
            token_ids=None
        reset_context()
        return [[t] for t in token_ids]

    @torch.inference_mode()
    def capture_cudagraph(self):
        config=self.config
        hf_config=config.hf_config
        max_bs=min(self.config.max_num_seqs,512)
        max_num_blocks=(config.max_model_len+self.block_size-1)//self.block_size
        input_ids = torch.zeros(max_bs, dtype=torch.int64)
        positions = torch.zeros(max_bs, dtype=torch.int64)
        slot_mapping = torch.zeros(max_bs, dtype=torch.int32)
        context_lens = torch.zeros(max_bs, dtype=torch.int32)
        block_tables = torch.zeros(max_bs, max_num_blocks, dtype=torch.int32)
        outputs = torch.zeros(max_bs, hf_config.hidden_size)
        self.graph_bs=[1,2,4,8]+list(range(16,max_bs+1,16))
        self.graphs={}
        self.graph_pool=None
        for bs in reversed(self.graph_bs):
            graph=torch.cuda.CUDAGraph()
            set_context(False,slot_mapping=slot_mapping[:bs],context_lens=context_lens[:bs],block_tables=block_tables[:bs])
            outputs[:bs]=self.model(input_ids[:bs],positions[:bs])
            with torch.cuda.graph(graph,self.graph_pool):
                outputs[:bs]=self.model(input_ids[:bs],positions[:bs])
            if self.graph_pool is None:
                self.graph_pool=graph.pool()

            self.graphs[bs]=graph
            torch.cuda.synchronize()
            reset_context()
        self.graph_vars = dict(
                    input_ids=input_ids,
                    positions=positions,
                    slot_mapping=slot_mapping,
                    context_lens=context_lens,
                    block_tables=block_tables,
                    outputs=outputs,
                )
        if self.spec_enabled:
            self.capture_spec_graph(hf_config, max_num_blocks)



    @torch.inference_mode()
    def capture_spec_graph(self, hf_config, max_num_blocks):
        n=self.spec_k+1
        self.spec_n=n

        for bs in self.spec_bs_list:
            rows=bs*n
            input_ids=torch.zeros(rows,dtype=torch.int64)
            positions = torch.zeros(rows, dtype=torch.int64)
            slot_mapping = torch.zeros(rows, dtype=torch.int32)
            context_lens = torch.zeros(bs, dtype=torch.int32)  # 序列数
            block_tables = torch.zeros(bs, max_num_blocks, dtype=torch.int32)
            outputs = torch.zeros(rows, hf_config.hidden_size)  # 行数
            set_context(False,slot_mapping=slot_mapping,context_lens=context_lens,block_tables=block_tables)
            outputs[:]=self.model(input_ids,positions)
            graph=torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph,self.graph_pool):
                outputs[:]=self.model(input_ids,positions)
            torch.cuda.synchronize()
            reset_context()

            self.spec_graph[bs]=(graph,dict(input_ids=input_ids,positions=positions,slot_mapping=slot_mapping,context_lens=context_lens,block_tables=block_tables
                                            ,outputs=outputs))




