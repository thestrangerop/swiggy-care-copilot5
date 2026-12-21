from fastapi import FastAPI,HTTPException
from pydantic import BaseModel,Field
from src.predict import predict_one,RISK_THRESHOLD
from src.text import classify_ticket
from src.agent import run_agent
from src.memory import Memory
app=FastAPI(); sessions={}
class Order(BaseModel):
    order_id:str; customer_id:str; order_date:str; order_hour:int; city:str; city_tier:str; cuisine_category:str; membership_level:str; payment_mode:str; weather:str; items_count:int=Field(gt=0); order_value_inr:float; delivery_distance_km:float; promised_eta_min:int=Field(gt=0); actual_delivery_min:int; restaurant_rating:float; customer_age:float; customer_tenure_days:int; orders_last_90d:int; avg_order_value_inr:float; is_high_value_order:bool
class Ticket(BaseModel): text:str=Field(min_length=1)
class Ask(BaseModel): message:str=Field(min_length=1); session_id:str=Field(min_length=1)
@app.get('/health')
def health(): return {'status':'ok' if RISK_THRESHOLD is not None else 'not trained','model_version':'v2'}
@app.post('/predict-risk')
def risk(order:Order):
    try: p=predict_one(order.model_dump()); return {'risk_probability':p,'threshold':RISK_THRESHOLD,'risky':p>=RISK_THRESHOLD}
    except (ValueError,KeyError) as e: raise HTTPException(422,str(e))
@app.post('/triage')
def triage(ticket:Ticket):
    if not ticket.text.strip(): raise HTTPException(422,'Empty ticket')
    c,p=classify_ticket(ticket.text); return {'category':c,'confidence':p}
@app.post('/ask')
def ask(request:Ask):
    if not request.message.strip(): raise HTTPException(422,'Empty message')
    return run_agent(request.message,sessions.setdefault(request.session_id,Memory()))
