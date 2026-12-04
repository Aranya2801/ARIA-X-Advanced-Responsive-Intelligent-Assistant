from fastapi import Depends, HTTPException, Request, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from aria.db import User
from aria.orchestrator import Orchestrator, Services
from aria.security.auth import decode_token

bearer = HTTPBearer(auto_error=False)


def services(request: Request) -> Services:
    return request.app.state.services


def orchestrator(request: Request) -> Orchestrator:
    return request.app.state.orchestrator


async def user_from_token(token: str | None, sv: Services) -> User | None:
    if not token:
        return None
    uid = decode_token(token, sv.settings)
    if uid is None:
        return None
    async with sv.db.session() as s:
        return await s.get(User, uid)


async def current_user(
    creds: HTTPAuthorizationCredentials | None = Depends(bearer),
    sv: Services = Depends(services),
) -> User:
    user = await user_from_token(creds.credentials if creds else None, sv)
    if user is None:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Not signed in",
                            headers={"WWW-Authenticate": "Bearer"})
    return user
