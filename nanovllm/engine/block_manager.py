from collections import deque
import xxhash
import numpy as np

from nanovllm.engine.sequence import Sequence



class Block:
    def __init__(self,block_id):
        self.block_id=block_id
        self.ref_count=0
        # -1表示这个block还没有被hash，不能用于前缀复用
        self.hash=-1
        # 这个block里的token序列
        self.token_ids=[]

    def update(self,hash,token_ids):
        self.hash=hash
        self.token_ids=token_ids

    def reset(self):
        self.ref_count=1
        self.hash=-1
        self.token_ids=[]

class BlockManager:
    def __init__(self,num_blocks,block_size):
        self.block_size = block_size
        # 物理block对应的实例block
        self.blocks: list[Block] = [Block(i) for i in range(num_blocks)]
        self.hash_to_block_id: dict[int, int] = dict()
        self.free_block_ids: deque[int] = deque(range(num_blocks))
        self.used_block_ids: set[int] = set()

    @classmethod
    # 传入block对应的tokens列表计算hash
    def compute_hash(cls,token_ids,prefix=-1):
        h=xxhash.xxh64()
        if prefix!=-1:
            h.update(prefix.to_bytes(8,"little"))
        h.update(np.array(token_ids).tobytes())
        return h.intdigest()
    # 从空闲池取一个block重置
    def _allocate_block(self):
        block_id=self.free_block_ids.popleft()
        block=self.blocks[block_id]
        assert block.ref_count==0

        if block.hash!=-1 and self.hash_to_block_id.get(block.hash)==block_id:
            del self.hash_to_block_id[block.hash]

        block.reset()
        self.used_block_ids.add(block_id)
        return block_id
    # 将block从使用池移入空闲池
    def _deallocate_block(self,block_id):
        assert self.blocks[block_id].ref_count==0
        self.used_block_ids.remove(block_id)
        self.free_block_ids.append(block_id)

    # 查表匹配，看前缀命中多少block，空闲block够不够，不够返回-1进行排队
    def can_allocate(self,seq):
        h=-1
        # 已经命中的块数
        num_cached_blocks=0
        # 最坏情况：全部要新分配
        num_new_blocks=seq.num_blocks

        # 最后一个块不算，后面可能还会被继续写入，hash不稳地
        for i in range(seq.num_blocks-1):
            token_ids=seq.block(i)
            h=self.compute_hash(token_ids,h)
            block_id=self.hash_to_block_id.get(h,-1)
            if block_id==-1 or self.blocks[block_id].token_ids!=token_ids:
                break
            num_cached_blocks+=1
            if block_id in self.used_block_ids:
                num_new_blocks-=1

        if len(self.free_block_ids)<num_new_blocks:
            return -1
        return num_cached_blocks
    # 真正分配block+挂引用
    def allocate(self,seq: Sequence,num_cached_blocks:int):
        assert not seq.block_table
        h=-1
        for i in range(num_cached_blocks):
            token_ids=seq.block(i)
            h=self.compute_hash(token_ids,h)
            block_id=self.hash_to_block_id[h]
            block=self.blocks[block_id]

            if block_id in self.used_block_ids:
                block.ref_count+=1
            else:
                block.ref_count=1
                self.free_block_ids.remove(block_id)
                self.used_block_ids.add(block_id)

            seq.block_table.append(block_id)

        for i in range(num_cached_blocks,seq.num_blocks):
            seq.block_table.append(self._allocate_block())
        seq.num_cached_tokens=num_cached_blocks*self.block_size
    # 某一请求结束或者终止时释放对应block
    def deallocate(self,seq: Sequence):
        for block_id in reversed(seq.block_table):
            block=self.blocks[block_id]
            block.ref_count-=1
            if block.ref_count==0:
                self._deallocate_block(block_id)

        seq.num_cached_tokens=0
        seq.block_table.clear()
    # decode阶段用于验证能否进行分配新块
    def can_append(self,seq: Sequence,n:int=1)->bool:
        required=(len(seq)+n-2)//self.block_size+1
        return len(self.free_block_ids)>=required-len(seq.block_table)
    # decoder阶段需要重新分配block时先重置一个
    def may_append(self,seq:Sequence,n:int=1):
        required=(len(seq)+n-2)//self.block_size+1
        while len(seq.block_table)<required:
            seq.block_table.append(self._allocate_block())
    # 把刚填满的块算hash,登记到全局表
    def hash_blocks(self,seq: Sequence):
        start=seq.num_cached_tokens//self.block_size
        end=(seq.num_cached_tokens+seq.num_scheduled_tokens)//self.block_size
        if start==end:return
        h=self.blocks[seq.block_table[start-1]].hash if start>0 else -1
        for i in range(start,end):
            block=self.blocks[seq.block_table[i]]
            token_ids=seq.block(i)
            h=self.compute_hash(token_ids,h)
            block.update(h,token_ids)
            self.hash_to_block_id[h]=block.block_id














