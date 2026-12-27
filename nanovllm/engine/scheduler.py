from collections import deque
import os

from nanovllm.config import Config
from nanovllm.engine.sequence import Sequence, SequenceStatus
from nanovllm.engine.block_manager import BlockManager



class Scheduler:
    def __init__(self,config:Config):
        self.max_num_seqs=config.max_num_seqs
        # 这一轮的token总预算
        self.max_num_batched_tokens=config.max_num_batched_tokens
        self.max_prefill_chunk=1024

        self.eos = config.eos
        self.block_size = config.kvcache_block_size

        self.block_manager = BlockManager(config.num_kvcache_blocks,config.kvcache_block_size)

        self.waiting:deque[Sequence]=deque()
        self.running:deque[Sequence]=deque()
        self.preempt_count=0
        self.wasted_tokens=0
        self.spec_enabled=os.getenv("NANOVLLM_SPEC", "0") == "1"
        self.spec_k=int(os.getenv("NANOVLLM_SPEC_K", "2"))
        # 投机图按 bs 分桶抓取，并发上限直接取桶的最大值。
        # 两个独立变量不一致时 bucket 会找不到 → 回退 eager → 投机变负收益且不报错。
        self.spec_bs_list=sorted({int(x) for x in
                                  os.getenv("NANOVLLM_SPEC_BS", "1,2,4,8,16,32").split(",")})
        self.spec_max_bs=max(self.spec_bs_list)
        self._spec_seqs=set()          # 当前处于投机模式的 seq_id（懒加载用）
        self._spec_off_steps=0         # 连续关闭投机的步数（定期重试，防 EMA 自锁）
        if self.spec_enabled:
            from nanovllm.engine.ngram_drafter import NGramDrafter
            self.drafter=NGramDrafter(n=3,k=self.spec_k)
        self.spec_acc_min=float(os.getenv("NANOVLLM_SPEC_ACC_MIN", "0.5"))
        self.spec_alpha=float(os.getenv("NANOVLLM_SPEC_ALPHA", "0.25"))
        self.spec_acc_ema=1.0
        self.spec_ctx_budget = int(os.getenv("NANOVLLM_SPEC_CTX_BUDGET", "20000"))
        # 批内命中率下限：低于它就放弃本步投机。默认 0（关闭）——
        # A/B 实测：n=8 纯 docqa 时 0/0.4/0.667 分别 882/843/805 tok/s（过滤净亏），
        # 只有 n=4 混合负载能小赚 2%，得不偿失。保留为实验开关。
        self.spec_min_hit=float(os.getenv("NANOVLLM_SPEC_MIN_HIT", "0"))
    def is_finished(self):
        return not self.waiting and not self.running


    def add(self,seq:Sequence):
        self.waiting.append(seq)

    # 二阶段互斥调度：只要waiting队列有人就走prefill,waiting空了或者显存不够再走decode通道
    # 缺陷：如果waiting来了一个超长文本，只要塞进去了，就会不断分片，一直处理这一个请求，就跑不了任何deocde,这就是prefill.decode互斥导致长prempt阻塞
    def schedule1(self)->tuple[list[Sequence],bool]:
        # bool:is_prefill:标明这一轮是prefill还是Decoder
        scheduled_seqs=[]
        num_batched_tokens=0
        # prefill阶段
        while self.waiting and len(scheduled_seqs)<self.max_num_seqs:
            seq=self.waiting[0]
            remaining=self.max_num_batched_tokens-num_batched_tokens
            if remaining==0:
                break
            # 新请求
            if not seq.block_table:
                num_cached_blocks=self.block_manager.can_allocate(seq)
                if num_cached_blocks==-1:
                    break
                # 需要计算的token长度=总长度-命中的长度
                num_tokens=seq.num_tokens-num_cached_blocks*self.block_size

            # 旧请求
            else:
                # 需要计算的token长度=总长度-已经缓存的长度
                num_tokens=seq.num_tokens-seq.num_cached_tokens

            # 如果这个请求要算的 token 量超过了剩下的预算，并且当前 batch 里已经有别的请求了（scheduled_seqs 非空），就果断放弃这个请求，留给下一轮
            if remaining<num_tokens and scheduled_seqs:
                break
            # 如果是新请求，且通过了预检，现在真正调 allocate 分配物理块（挂引用计数、建立映射）。
            if not seq.block_table:
                self.block_manager.allocate(seq,num_cached_blocks)
            seq.num_scheduled_tokens=min(num_tokens,remaining)
            num_batched_tokens+=seq.num_scheduled_tokens

            if seq.num_cached_tokens+seq.num_scheduled_tokens==seq.num_tokens:
                seq.status=SequenceStatus.RUNNING
                self.waiting.popleft()
                self.running.append(seq)

            scheduled_seqs.append(seq)
        if scheduled_seqs:
            return scheduled_seqs, True


#         decode阶段
        while self.running and len(scheduled_seqs)<self.max_num_seqs:
            seq=self.running.popleft()
            # 检查 can_append：当前请求还有没有空闲物理块装下一个 token
            while not self.block_manager.can_append(seq):
                if self.running:
                    self.preempt(self.running.pop())
                else:
                    self.preempt(seq)
                    break
            else:
                seq.num_scheduled_tokens=1
                seq.is_prefill=False
                self.block_manager.may_append(seq)
                scheduled_seqs.append(seq)

        assert scheduled_seqs
        self.running.extendleft(reversed(scheduled_seqs))
        return scheduled_seqs, False
    def _should_spec(self)->bool:
        if not self.spec_enabled or self.waiting:
            return False
        if not (0<len(self.running)<=self.spec_max_bs):
            return False
        if len(self.running)*(self.spec_k+1)>self.spec_ctx_budget:
            return False
        if self.spec_acc_min>0 and self.spec_acc_ema<self.spec_acc_min:
            # 关掉投机后 drafted 恒为 False → EMA 不再更新 → 会永久锁死。
            # 每 20 步强制重试一次（hysteresis + 周期性探索）。
            self._spec_off_steps+=1
            if self._spec_off_steps<20:
                return False
            self._spec_off_steps=0
            self.spec_acc_ema=1.0
            return True
        self._spec_off_steps=0

        return True
    def schedule(self)->tuple[list[Sequence],bool]:
        if not self.running and self.waiting:
            self.spec_acc_ema = 1.0
        scheduled_seqs=[]
        num_batched_tokens=0
        has_prefill=False
        # 本轮要 decode 的请求单独收集，循环内不往 running 里塞，
        # 否则同一个 seq 会在同一次 schedule 里被反复调度到 max_num_seqs 上限
        decode_seqs=[]
        # while self.running and len(scheduled_seqs)<self.max_num_seqs:
        #     seq=self.running.popleft()
        #     while not self.block_manager.can_append(seq):
        #         if self.running:
        #             self.preempt(self.running.pop())
        #         else:
        #             self.preempt(seq)
        #             break
        #
        #     else:
        #         seq.num_scheduled_tokens=1
        #         seq.is_prefill=False
        #         self.block_manager.may_append(seq)
        #         scheduled_seqs.append(seq)
        #         num_batched_tokens+=1
        #         decode_seqs.append(seq)
        spec_step=self._should_spec()
        n_rows=(self.spec_k+1) if spec_step else 1

        while self.running and len(scheduled_seqs)<self.max_num_seqs:
            seq=self.running.popleft()


            if spec_step:
                # 懒加载：进入投机模式时才建索引（O(L) 只付一次）。
                # 这样高并发下一次都不调用 drafter，零开销。
                if seq.seq_id not in self._spec_seqs:
                    self.drafter.reset(seq.seq_id,seq.token_ids)
                    self._spec_seqs.add(seq.seq_id)
                seq.draft_ids=self.drafter.propose(seq.seq_id)
            else:
                # 离开投机模式就扔掉索引，避免下次用"过期历史"起草
                if seq.seq_id in self._spec_seqs:
                    self.drafter.drop(seq.seq_id)
                    self._spec_seqs.discard(seq.seq_id)
                seq.draft_ids=[]
            n_tok=n_rows

            while not self.block_manager.can_append(seq,n_tok):
                if self.running:
                    self.preempt(self.running.pop())
                else:
                    self.preempt(seq)
                    break
            else:
                seq.num_scheduled_tokens=n_tok
                seq.is_prefill=False
                self.block_manager.may_append(seq,n_tok)
                scheduled_seqs.append(seq)
                num_batched_tokens+=n_tok
                decode_seqs.append(seq)

        # 批内命中率过滤：混合负载里没有草稿的序列也要算 k+1 行（padding）。
        # 注意 bs 小的时候 padding 几乎免费（带宽 bound），阈值定高了会误杀盈利的步。
        if spec_step and decode_seqs and self.spec_min_hit>0:
            hit=sum(1 for s in decode_seqs if s.draft_ids)
            if hit<len(decode_seqs)*self.spec_min_hit:
                num_batched_tokens-=self.spec_k*len(decode_seqs)
                for s in decode_seqs:
                    s.draft_ids=[]
                    s.num_scheduled_tokens=1
                spec_step=False

        prefill_tokens=0
        allow_prefill=not (spec_step and self.waiting)
        while allow_prefill and self.waiting and len(scheduled_seqs)<self.max_num_seqs:
            seq=self.waiting[0]
            remaining = min(self.max_num_batched_tokens - num_batched_tokens,
                            self.max_prefill_chunk - prefill_tokens)

            if remaining<=0:
                break

            seq=self.waiting.popleft()

            if not seq.block_table:
                num_cached_blocks=self.block_manager.can_allocate(seq)
                if num_cached_blocks==-1:
                    self.waiting.appendleft(seq)
                    break
                num_tokens=seq.num_tokens-num_cached_blocks*self.block_size
            else:
                num_tokens=seq.num_tokens-seq.num_cached_tokens
            seq.num_scheduled_tokens=min(num_tokens,remaining)

            # 补充：

            if not seq.block_table:
                self.block_manager.allocate(seq,num_cached_blocks)
            else:
                end_pos=seq.num_cached_tokens+seq.num_scheduled_tokens
                required_blocks=(end_pos+self.block_size-1)//self.block_size
                # 需要额外补充的block
                extra_blocks=required_blocks-len(seq.block_table)
                 # 如果显存不够留给下一轮，足够的话立即补上
                if extra_blocks>0 and len(self.block_manager.free_block_ids)<extra_blocks:
                    self.waiting.appendleft(seq)
                    break
                while len(seq.block_table)<required_blocks:
                    seq.block_table.append(self.block_manager._allocate_block())

            num_batched_tokens+=seq.num_scheduled_tokens
            prefill_tokens+=seq.num_scheduled_tokens
            has_prefill=True
            if seq.num_cached_tokens+seq.num_scheduled_tokens==seq.num_tokens:
                seq.status=SequenceStatus.RUNNING

                self.running.append(seq)
            else:
                self.waiting.append(seq)
            scheduled_seqs.append(seq)
        if not scheduled_seqs:
            if self.waiting:
                seq=self.waiting.popleft()
                seq.num_scheduled_tokens=1
                seq.is_prefill=True
                if not seq.block_table:
                    self.block_manager.allocate(seq,0)
                else:
                    self.block_manager.may_append(seq)
                scheduled_seqs.append(seq)
                return scheduled_seqs,True
            return  [],False
        # 本轮 decode 的请求按原顺序放回队首；预填充循环里新加入的请求已经在队尾
        self.running.extendleft(reversed(decode_seqs))
        return scheduled_seqs, has_prefill


    def preempt(self,seq:Sequence):
        self.preempt_count += 1
        self.wasted_tokens += seq.num_completion_tokens
        seq.status=SequenceStatus.WAITING
        seq.is_prefill=True
        seq.draft_ids=[]
        if self.spec_enabled:
            self.drafter.drop(seq.seq_id)
            self._spec_seqs.discard(seq.seq_id)
        self.block_manager.deallocate(seq)
        self.waiting.appendleft(seq)
    # 处理模型新生成的token,更新num_cached-tokens，判断是否遇到EOS结束，并回收显存
    # def postprocess(self,seqs:list[Sequence],token_ids:list[int],is_prefill:bool):
    #     for seq,token_id in zip(seqs,token_ids):
    #         self.block_manager.hash_blocks(seq)
    #         seq.num_cached_tokens+=seq.num_scheduled_tokens
    #         seq.num_scheduled_tokens=0
    #
    #         if is_prefill and seq.num_cached_tokens<seq.num_tokens:
    #             continue
    #         seq.append_token(token_id)
    #
    #         if(not seq.ignore_eos and token_id==self.eos) or seq.num_completion_tokens==seq.max_tokens:
    #             seq.status=SequenceStatus.FINISHED
    #             self.block_manager.deallocate(seq)
    #             self.running.remove(seq)
    def postprocess(self,seqs:list[Sequence],token_list:list[int],is_prefill:bool):
        acc_sum=acc_cnt=0
        drafted = False
        for seq,toks in zip(seqs,token_list):
            if is_prefill:
                self.block_manager.hash_blocks(seq)
                seq.num_cached_tokens+=seq.num_scheduled_tokens
                seq.num_scheduled_tokens=0
                if seq.num_cached_tokens<seq.num_tokens:
                     continue
                toks=toks[:1]
            else:
                drafted = bool(seq.draft_ids)
                n_new=len(toks)
                seq.num_scheduled_tokens=n_new


                seq.draft_ids=[]

            finished = False
            appended = 0
            for t in toks:
                if seq.num_completion_tokens >= seq.max_tokens:
                    finished = True
                    break
                seq.append_token(t)
                appended += 1
                if (not seq.ignore_eos and t == self.eos) \
                        or seq.num_completion_tokens >= seq.max_tokens:
                    finished = True
                    break

            if not is_prefill:
                self.block_manager.hash_blocks(seq)
                seq.num_cached_tokens+=n_new
                seq.num_scheduled_tokens=0
            # 只要这个序列处于投机模式，每步都要同步历史
            # （不能只在"起草成功"的步同步，否则第一次未命中后索引就永远落后一个 token）
            if self.spec_enabled and appended and not finished and seq.seq_id in self._spec_seqs:
                self.drafter.add_many(seq.seq_id,toks[:appended])
            if self.spec_enabled and drafted:
                acc_sum+=max(appended-1,0)
                acc_cnt+=1

            if finished:
                seq.status = SequenceStatus.FINISHED
                self.block_manager.deallocate(seq)
                self.running.remove(seq)
                if self.spec_enabled:
                    self.drafter.drop(seq.seq_id)
                    self._spec_seqs.discard(seq.seq_id)
                continue
        if self.spec_enabled and acc_cnt:
            self.spec_acc_ema=((1-self.spec_alpha)*self.spec_acc_ema+self.spec_alpha*(acc_sum/acc_cnt/self.spec_k))













