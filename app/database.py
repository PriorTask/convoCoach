from pymongo import MongoClient
import os
from motor.motor_asyncio import AsyncIOMotorClient
from dotenv import load_dotenv

load_dotenv()

MONGODB_URI = os.getenv("MONGODB_URI", "mongodb://localhost:27017")
DB_NAME = os.getenv("MONGODB_DB", "convoCoachDB")

client = AsyncIOMotorClient(MONGODB_URI)
db = client[DB_NAME]

# collections
users_collection = db["users"]
connections_collection = db["connections"]
chats_collection = db["chats"]
coach_requests_collection = db["coach_requests"]
