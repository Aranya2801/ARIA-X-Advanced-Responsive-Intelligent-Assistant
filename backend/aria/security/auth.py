from datetime import timedelta

import bcrypt
import jwt

from aria.config import Settings
from aria.db import utcnow


def hash_password(password: str, rounds: int = 12) -> str:
    # bcrypt silently ignores anything past 72 bytes; truncate explicitly so
    # the behaviour is at least visible here
    return bcrypt.hashpw(password.encode()[:72], bcrypt.gensalt(rounds)).decode()


def verify_password(password: str, hashed: str) -> bool:
    try:
        return bcrypt.checkpw(password.encode()[:72], hashed.encode())
    except ValueError:
        return False


def create_token(user_id: int, s: Settings) -> str:
    now = utcnow()
    payload = {"sub": str(user_id), "iat": now, "exp": now + timedelta(minutes=s.jwt_expire_minutes)}
    return jwt.encode(payload, s.secret_key, algorithm=s.jwt_algorithm)


def decode_token(token: str, s: Settings) -> int | None:
    try:
        data = jwt.decode(token, s.secret_key, algorithms=[s.jwt_algorithm])
        return int(data["sub"])
    except (jwt.PyJWTError, KeyError, ValueError):
        return None
