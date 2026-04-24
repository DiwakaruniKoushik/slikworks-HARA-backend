from motor.motor_asyncio import AsyncIOMotorClient
from app.config import settings

class Database:
    client: AsyncIOMotorClient = None
    
db = Database()

async def get_database():
    return db.client[settings.MONGODB_DATABASE]

async def connect_to_mongo():
    db.client = AsyncIOMotorClient(settings.MONGODB_URL)
    print("Connected to Mongo")
    
async def close_mongo_connection():
    db.client.close()
    print("Closed MongoDB Connection")
    