"""Memories and tasks: plain CRUD for the side panel."""
from datetime import datetime

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field
from sqlalchemy import select

from aria.agents.memory_agent import to_second_person
from aria.api.deps import current_user, services
from aria.db import Task, User
from aria.memory.extract import Fact, guess_importance
from aria.orchestrator import Services

router = APIRouter(prefix="/api", tags=["data"])


class MemoryIn(BaseModel):
    text: str = Field(min_length=3, max_length=500)


class TaskPatch(BaseModel):
    done: bool | None = None
    title: str | None = Field(default=None, max_length=300)
    due_at: datetime | None = None


@router.get("/memories")
async def list_memories(user: User = Depends(current_user), sv: Services = Depends(services)):
    return [{"id": m.id, "text": m.text, "display": to_second_person(m.text), "kind": m.kind,
             "importance": round(m.importance, 2),
             "access_count": m.access_count, "created_at": m.created_at}
            for m in await sv.memory.list(user.id)]


@router.post("/memories", status_code=201)
async def add_memory(body: MemoryIn, user: User = Depends(current_user), sv: Services = Depends(services)):
    mem, action = await sv.memory.add(user.id, Fact(body.text.strip(), "note", guess_importance(body.text)))
    return {"id": mem.id, "text": mem.text, "action": action}


@router.get("/memories/search")
async def search_memories(q: str, k: int = 5, user: User = Depends(current_user),
                          sv: Services = Depends(services)):
    hits = await sv.memory.search(user.id, q, k=min(k, 20), touch=False)
    return [{"id": h.id, "text": h.text, "score": round(h.score, 3), "relevance": round(h.relevance, 3)}
            for h in hits]


@router.delete("/memories/{memory_id}", status_code=204)
async def delete_memory(memory_id: int, user: User = Depends(current_user), sv: Services = Depends(services)):
    if not await sv.memory.delete(user.id, memory_id):
        raise HTTPException(404, "No such memory")


@router.get("/tasks")
async def list_tasks(include_done: bool = False, user: User = Depends(current_user),
                     sv: Services = Depends(services)):
    q = select(Task).where(Task.user_id == user.id)
    if not include_done:
        q = q.where(Task.done.is_(False))
    async with sv.db.session() as s:
        rows = (await s.execute(q.order_by(Task.done, Task.due_at, Task.id))).scalars().all()
    return [{"id": t.id, "title": t.title, "due_at": t.due_at, "done": t.done} for t in rows]


@router.patch("/tasks/{task_id}")
async def update_task(task_id: int, body: TaskPatch, user: User = Depends(current_user),
                      sv: Services = Depends(services)):
    async with sv.db.session() as s:
        t = await s.get(Task, task_id)
        if not t or t.user_id != user.id:
            raise HTTPException(404, "No such task")
        for field, value in body.model_dump(exclude_unset=True).items():
            setattr(t, field, value)
        await s.commit()
        return {"id": t.id, "title": t.title, "due_at": t.due_at, "done": t.done}


@router.delete("/tasks/{task_id}", status_code=204)
async def delete_task(task_id: int, user: User = Depends(current_user), sv: Services = Depends(services)):
    async with sv.db.session() as s:
        t = await s.get(Task, task_id)
        if not t or t.user_id != user.id:
            raise HTTPException(404, "No such task")
        await s.delete(t)
        await s.commit()
