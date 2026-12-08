from sqlalchemy import create_engine
from src.config import DATABASE_URL

engine = create_engine(DATABASE_URL, pool_pre_ping=True)


def get_engine():
    return engine