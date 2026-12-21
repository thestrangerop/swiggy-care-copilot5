import re,json
import numpy as np
from pathlib import Path
from src.text import embed
MIN_SCORE=.35 # provisional; calibrate using the required evaluation

def section_chunks(text): return [{'id':m.group(1),'text':m.group(0).strip()} for m in re.finditer(r'^## (P\d+) .*?(?=^## P\d+|\Z)',text,re.M|re.S)]
def fixed_chunks(text): return [{'id':f'F{i//200:02d}','text':text[i:i+200]} for i in range(0,len(text),200)]
def cosine_sim(a,b):
    n=np.linalg.norm(a)*np.linalg.norm(b); return float(np.dot(a,b)/n) if n else 0.
def build_store():
    chunks=section_chunks(Path('data/raw/policies.md').read_text()); vectors=embed([c['text'] for c in chunks]); store=[dict(c,vector=v.tolist()) for c,v in zip(chunks,vectors)]; Path('data/processed/policy_store.json').write_text(json.dumps(store)); return store
def retrieve(query,k=3,store=None):
    if store is None: store=json.loads(Path('data/processed/policy_store.json').read_text())
    q=embed([query])[0]; return sorted([dict(id=c['id'],text=c['text'],score=cosine_sim(q,c['vector'])) for c in store],key=lambda c:c['score'],reverse=True)[:k]
def answer(query):
    from src.llm import build_prompt,mock_llm
    c=retrieve(query); return mock_llm(build_prompt(query,c if c and c[0]['score']>=MIN_SCORE else [],[]))
if __name__=='__main__': build_store()
