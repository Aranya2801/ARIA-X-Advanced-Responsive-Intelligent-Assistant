from datetime import datetime

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, EmailStr, Field
from sqlalchemy import select

from aria.api.deps import current_user, services
from aria.db import User, as_utc, utcnow
from aria.orchestrator import Services, user_now
from aria.security.auth import create_token, hash_password, verify_password

router = APIRouter(prefix="/api", tags=["auth"])


class Credentials(BaseModel):
    email: EmailStr
    password: str = Field(min_length=8, max_length=128)


class UserOut(BaseModel):
    id: int
    email: str
    display_name: str | None
    created_at: datetime


class AuthOut(BaseModel):
    token: str
    user: UserOut


class ProfilePatch(BaseModel):
    display_name: str = Field(min_length=1, max_length=80)


def _out(u: User) -> UserOut:
    return UserOut(id=u.id, email=u.email, display_name=u.display_name, created_at=u.created_at)


@router.post("/auth/register", response_model=AuthOut, status_code=201)
async def register(body: Credentials, sv: Services = Depends(services)):
    email = body.email.lower()
    async with sv.db.session() as s:
        if (await s.execute(select(User).where(User.email == email))).scalar_one_or_none():
            raise HTTPException(409, "That email is already registered")
        user = User(email=email, password_hash=hash_password(body.password, sv.settings.bcrypt_rounds))
        s.add(user)
        await s.commit()
    return AuthOut(token=create_token(user.id, sv.settings), user=_out(user))


@router.post("/auth/login", response_model=AuthOut)
async def login(body: Credentials, sv: Services = Depends(services)):
    async with sv.db.session() as s:
        user = (await s.execute(select(User).where(User.email == body.email.lower()))).scalar_one_or_none()
    if not user or not verify_password(body.password, user.password_hash):
        raise HTTPException(401, "Wrong email or password")
    return AuthOut(token=create_token(user.id, sv.settings), user=_out(user))


@router.get("/users/me", response_model=UserOut)
async def me(user: User = Depends(current_user)):
    return _out(user)


@router.patch("/users/me")
async def update_me(body: ProfilePatch, user: User = Depends(current_user), sv: Services = Depends(services)):
    name = " ".join(body.display_name.split()).title()
    async with sv.db.session() as s:
        u = await s.get(User, user.id)
        u.display_name = name
        await s.commit()
    from aria.memory.extract import Fact
    await sv.memory.add(user.id, Fact(f"User's name is {name}", "name", 0.95, "name"))
    return {"user": _out(u), "greeting": f"Wonderful to meet you, {name}. I'm ready whenever you need me."}


def greeting_for(user: User, now: datetime) -> tuple[str, bool]:
    if not user.display_name:
        return "Hello. This is ARIA. Before we begin, may I know your name, please?", True
    last = as_utc(user.last_seen_at)
    hour = now.hour
    part = "morning" if hour < 12 else "afternoon" if hour < 17 else "evening"
    if last is None:
        return f"Good {part}, {user.display_name}. How can I help?", False
    days = (utcnow() - last).days
    if days >= 7:
        return f"Welcome back, {user.display_name}. It's been a while. What can I do for you?", False
    return f"Good {part}, {user.display_name}. How can I help today?", False


@router.get("/greeting")
async def greeting(tz: str | None = None, user: User = Depends(current_user), sv: Services = Depends(services)):
    text, needs_name = greeting_for(user, user_now(tz))
    async with sv.db.session() as s:
        u = await s.get(User, user.id)
        u.last_seen_at = utcnow()
        await s.commit()
    return {"text": text, "needs_name": needs_name}
