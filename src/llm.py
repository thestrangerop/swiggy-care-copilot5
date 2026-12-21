import json
from pathlib import Path

def build_prompt(query,chunks,history):
    return Path('prompts/system_prompt.md').read_text()+'\nQuery: '+json.dumps(query)+'\nHistory: '+json.dumps(history)+'\nContext:\n'+json.dumps(chunks)+'\nEnd Context'
def mock_llm(prompt):
    chunks=json.loads(prompt.split('\nContext:\n',1)[1].split('\nEnd Context',1)[0]);
    if not chunks: return 'No policy found for this question.'
    c=chunks[0]; return ' '.join(c['text'].split()[:78])+' ['+c['id']+']'
