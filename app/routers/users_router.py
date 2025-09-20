# users_router.py
from fastapi import APIRouter, HTTPException, Depends, status
from fastapi.security import OAuth2PasswordRequestForm, OAuth2PasswordBearer
from app.schemas.schemas import UserCreate, UserPublic, Token
from app.database import users_collection
from app.routers.auth import get_password_hash, verify_password, create_access_token, decode_access_token
from bson.objectid import ObjectId
from datetime import datetime
from typing import Optional

router = APIRouter(tags=["users"])
oauth2_scheme = OAuth2PasswordBearer(tokenUrl="/auth/login")

# helper to remove sensitive fields
def user_public_from_doc(doc) -> UserPublic:
    return UserPublic(username=doc["username"], bio=doc.get("bio",""), likes=doc.get("likes",[]))

@router.post("/auth/signup", response_model=UserPublic)
async def signup(user: UserCreate):
    # ensure unique username
    existing = await users_collection.find_one({"username": user.username})
    if existing:
        raise HTTPException(status_code=400, detail="Username already exists")
    doc = {
        "username": user.username,
        "email": user.email,
        "password_hash": get_password_hash(user.password),
        "bio": user.bio,
        "likes": user.likes or [],
        "created_at": datetime.utcnow()
    }
    res = await users_collection.insert_one(doc)
    doc["_id"] = res.inserted_id
    return user_public_from_doc(doc)

@router.post("/auth/login", response_model=Token)
async def login(form_data: OAuth2PasswordRequestForm = Depends()):
    user = await users_collection.find_one({"username": form_data.username})
    if not user or not verify_password(form_data.password, user["password_hash"]):
        raise HTTPException(status_code=401, detail="Incorrect username or password")
    token = create_access_token({"sub": user["username"]})
    return {"access_token": token, "token_type": "bearer"}

async def get_current_user(token: str = Depends(oauth2_scheme)):
    payload = decode_access_token(token)
    if not payload or "sub" not in payload:
        raise HTTPException(status_code=401, detail="Invalid authentication credentials")
    username = payload["sub"]
    user = await users_collection.find_one({"username": username}, {"password_hash": 0})
    if not user:
        raise HTTPException(status_code=401, detail="User not found")
    return user

@router.get("/users/me", response_model=UserPublic)
async def read_own_profile(current_user = Depends(get_current_user)):
    return user_public_from_doc(current_user)

@router.get("/profile/{username}", response_model=UserPublic)
async def read_public_profile(username: str):
    user = await users_collection.find_one({"username": username}, {"password_hash": 0})
    if not user:
        raise HTTPException(status_code=404, detail="User not found")
    return user_public_from_doc(user)
