import re
from src.text import embed
from src.rag import cosine_sim
MAX_CONTEXT_TOKENS=150
class Memory:
    def __init__(self): self.buffer=[]; self.key_facts={}; self.vectors=[]
    def add(self,role,text):
        self.buffer.append({'role':role,'text':text})
        if role=='user':
            for key,pattern in [('name',r'(?:I am|My name is)\s+(\w+)'),('city',r'\bfrom\s+(\w+)'),('order_id',r'\bORD\d{6}\b')]:
                m=re.search(pattern,text,re.I)
                if m: self.key_facts[key]=m.group(1) if m.lastindex else m.group(0)
            self.vectors.append((len(self.vectors)+1,text,embed([text])[0]))
    def recall(self,query,k=2):
        q=embed([query])[0]; return sorted([{'turn':n,'text':t,'score':cosine_sim(q,v)} for n,t,v in self.vectors],key=lambda r:r['score'],reverse=True)[:k]
    def history_for_prompt(self):
        out=[]; count=0
        for t in reversed(self.buffer):
            n=len(t['text'].split())
            if count+n>MAX_CONTEXT_TOKENS: break
            out.append(t); count+=n
        return out[::-1]
