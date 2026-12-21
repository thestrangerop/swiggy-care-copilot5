import re
from src.tools import get_order_details,check_delay_compensation,predict_refund_risk,search_policy
from src.text import classify_ticket
from src.llm import build_prompt,mock_llm
from src.rag import MIN_SCORE

def run_agent(message,session):
    trace=[]; chunks=[]; recalled=[]
    def call(fn,arg):
        result=fn(arg); trace.append(dict(thought='Apply explicit routing rule',action=fn.__name__,action_input=arg,observation=result)); return result
    def finish(answer):
        session.add('user',message); session.add('AI',answer); return {'answer':answer,'trace':trace,'recalled':recalled}
    if not message.strip(): return {'answer':'Please enter a message.','trace':[]}
    m=re.search(r'\bORD\w*',message,re.I); oid=m.group(0).upper() if m else None
    if oid and not re.fullmatch(r'ORD\d{6}',oid): return {'answer':'Please provide ORD followed by six digits.','trace':[]}
    category,_=classify_ticket(message); lower=message.lower()
    if 'remind me' in lower:
        chunks=[{'id':'MEMORY','text':f"Your name is {session.key_facts.get('name','unknown')} and your order is {session.key_facts.get('order_id','unknown')}."}]
    elif 'what did i ask earlier' in lower:
        recalled=session.recall(message); chunks=[{'id':'MEMORY','text':f"Turn {r['turn']}: {r['text']}"} for r in recalled]
    else:
        if not oid and ('compensation' in lower or category=='late_delivery'): oid=session.key_facts.get('order_id')
        if oid:
            d=call(get_order_details,oid)
            if 'error' in d: return {'answer':'Sorry, that order could not be found.','trace':trace}
            c=call(check_delay_compensation,oid); call(predict_refund_risk,oid); chunks=[{'id':'P01','text':f"Order {oid} was delayed {c['delay_min']} minutes. Compensation: INR {c['amount_inr']}."}]
        else:
            r=call(search_policy,message)['results']; chunks=r if r and r[0]['score']>=MIN_SCORE else []
    history={'facts':session.key_facts,'buffer':session.history_for_prompt(),'recalled':recalled}; return finish(mock_llm(build_prompt(message,chunks,history)))
