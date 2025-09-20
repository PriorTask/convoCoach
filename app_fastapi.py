# app_fastapi.py
from fastapi import FastAPI, Depends, HTTPException, status, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse
from fastapi.security import OAuth2PasswordBearer, OAuth2PasswordRequestForm
from pydantic import BaseModel
from app.routers.users_router import router as users_router
from models.inference_utils import analyze_and_recommend
from passlib.context import CryptContext
from jose import JWTError, jwt
from datetime import datetime, timedelta
import json 


app = FastAPI()

# storing active WebSocket connections
active_connections = []

app.include_router(users_router)


class AnalyzeRequest(BaseModel):
    chat_history: str
    user_bio: str = ""
    partner_bio: str = ""

@app.websocket("/ws/chat/{user_id}")
async def websocket_endpoint(websocket: WebSocket, user_id: str):
    await websocket.accept()
    active_connections.append(websocket)
    try:
        while True:
            # Receive message from client
            data = await websocket.receive_text()
            message = json.loads(data)  # Expect JSON with message content
            # Process message (e.g., pass to SBERT model for bot response)
            response = await process_message(message, user_id)  # Implement this function
            # Broadcast or send response to the client
            await websocket.send_json({"message": response, "sender": "bot"})
    except WebSocketDisconnect:
        active_connections.remove(websocket)

async def process_message(message: dict, user_id: str) -> str:
    from models.inference_utils import get_sbert_response
    return get_sbert_response(message["text"])


@app.post("/analyze")
def analyze(req: AnalyzeRequest):
    return analyze_and_recommend(req.chat_history, req.user_bio, req.partner_bio)

@app.get("/")
def root():
    return {"message": "Server running. Use /analyze (POST) or /predict (GET)."}


# run with:
# uvicorn app_fastapi:app --reload --port 8000
