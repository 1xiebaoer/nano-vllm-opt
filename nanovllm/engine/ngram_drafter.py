from bisect import bisect_right

class NGramDrafter:
    def __init__(self,n=3,k=2,max_tokens_per_seq=8192):
        assert n>=1 and k>=1
        self.n=n
        self.k=k
        self.max_tokens_per_seq=max_tokens_per_seq
        self._state: dict[int, dict] = {}
        self.hit=0
        self.miss=0
    def reset(self,seq_id,token_ids):
        hist=list(token_ids)[-self.max_tokens_per_seq:]
        index={}
        n=self.n
        for start in range(len(hist)-n+1):
            index.setdefault(tuple(hist[start:start+n]),[]).append(start)

        self._state[seq_id] = {"hist": hist, "index": index, "hit": 0, "miss": 0}

    def drop(self,seq_id:int):
        self._state.pop(seq_id,None)

    def add(self, seq_id, token_id):
        st = self._state.get(seq_id)
        if st is None:
            return
        hist = st["hist"]
        hist.append(token_id)
        if len(hist) > self.max_tokens_per_seq:
            self.reset(seq_id, hist[-self.max_tokens_per_seq:])  # 保留最近 max 个并重建
            return
        n = self.n
        if len(hist) >= n:
            start = len(hist) - n
            st["index"].setdefault(tuple(hist[start:start + n]), []).append(start)
    def add_many(self,seq_id,token_ids):
        for t in token_ids:
            self.add(seq_id,t)

    def propose(self,seq_id):
        st=self._state.get(seq_id)
        if st is None:
            self.miss += 1
            return []
        hist=st["hist"]
        n,k=self.n,self.k
        L=len(hist)
        if L<n+k:
            self.miss+=1
            return []
        positions=st["index"].get(tuple(hist[L-n:L]))
        if not positions:
            self.miss+=1
            return []
        i=bisect_right(positions,L-n-k)-1
        if i<0:
            self.miss+=1
            return []
        start=positions[i]+n
        self.hit+=1
        return hist[start:start+k]
    @property
    def hit_rate(self):
        total=self.hit+self.miss
        return self.hit/total if total else 0.0
    def has(self,seq_id:int)->bool:
        """索引是否已经建好（懒加载判断用）。"""
        return seq_id in self._state
    def stats(self):
        return {"hit": self.hit, "miss": self.miss,
                "hit_rate": self.hit_rate, "seqs": len(self._state)}


