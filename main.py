from fastapi import FastAPI
from pydantic import BaseModel
import pandas as pd
import random 
from transformers import pipeline

app=FastAPI()
df=pd.read_csv("D:\\proj6\\edtech_adaptive_learning_dataset.csv")

class form_inp(BaseModel):
    user_id:int
    topic:str
    time_spent:int
    quiz_score:int
    preference:str
    feedback:str
    rating:int

class feedback(BaseModel):
    feedback:str

@app.get("/")
def data():
    return {"message":"Hii welocme to the website..!"}
@app.post("/submit")
def form_submit(data:form_inp):
    global df
    new_data=pd.DataFrame([data.dict()])
    df=pd.concat([df,new_data],ignore_index=True)
    df.to_csv("D:\\proj6\\edtech_adaptive_learning_dataset.csv",index=False)
    return {"message":"Data Submited"}
@app.get("/get_recomend/{userid}")
def recomendation(userid:int):
    user=df[df["user_id"]==userid]   
    if user.empty:
        return {"message":"User not Found"} 
    visited_topics=user["topic"].unique().tolist()
    All_topics=df["topic"].unique().tolist()
    Notvisited=list(set(All_topics)-set(visited_topics))
    
    #recommendation
    rec=random.sample(Notvisited,k=min(3,len(Notvisited)))
    return {"recomand":rec}

@app.post("/feedback")
def feedback_analysis(fb:feedback):
    ml=pipeline("sentiment-analysis")
    res=ml(fb.feedback)
    return {"Feedback":res[0]}
