from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware 
from pydantic import BaseModel #define data our api will receive
from backend.rag import ask_question

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins = ["http://localhost:5173"], #allow react apliation runig on port 51 to communicate with my API
    allow_credentials = True,
    allow_methods = ["*"], #allow all http methods eg get post
    allow_headers = ["*"]
)

@app.get("/")
def home():
    return {"messge: ", "Rag api is running"}

class ChartRequest(BaseModel):
    question: str    

@app.post("/chat")
def chat(request: ChartRequest):
    result = ask_question(request.question)
    return result