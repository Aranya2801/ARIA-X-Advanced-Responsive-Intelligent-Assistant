from __future__ import annotations

import re
from datetime import datetime

from sqlalchemy import select

from aria.agents.base import Agent, AgentContext, AgentReply
from aria.db import Task, as_utc
from aria.memory.embeddings import tokens
from aria.nlu.timeparse import parse_due

_LIST = re.compile(r"\b(what|show|list|any|how many|which|whats|what's)\b.*"
                   r"\b(tasks?|to[- ]?dos?|reminders?|list|due|do today)\b", re.I)
_DONE = re.compile(r"\b(done|finished|completed?|tick(ed)? (it )?off|mark(ed)?|check(ed)? off)\b", re.I)
_DELETE = re.compile(r"\b(delete|remove|cancel|clear)\b", re.I)

_CREATE_PREFIX = re.compile(
    r"^(?:please |can you |could you |hey aria,? )?"
    r"(?:remind me(?: to| about)?|set (?:a |an )?reminder(?: to| for| about)?|add|put|"
    r"create (?:a )?task(?: to)?|don'?t let me forget(?: about)?(?: to)?|note down)\s*", re.I)
_LIST_SUFFIX = re.compile(
    r"\s+(?:to|on) (?:my |the )?(?:to[- ]?do|tasks?|shopping|reminders?)(?: list)?$|\s+to my list$", re.I)
_TIMER = re.compile(r"^(?:please )?set (?:a |an )?(\d+)\s*(min(?:ute)?s?|hours?|secs?|seconds?) timer|"
                    r"^(?:please )?set (?:a |an )?(?:timer|alarm)", re.I)


def clean_title(text: str) -> str:
    t = _CREATE_PREFIX.sub("", text.strip().rstrip(".!?"))
    t = _LIST_SUFFIX.sub("", t)
    t = re.sub(r"^(to|about)\s+", "", t, flags=re.I)
    return t.strip(" ,") or "Reminder"


def fmt_due(due: datetime | None, now: datetime) -> str:
    if due is None:
        return ""
    if due.date() == now.date():
        day = "today"
    elif (due.date() - now.date()).days == 1:
        day = "tomorrow"
    else:
        day = due.strftime("%A %d %B")
    return f"{day} at {due.strftime('%I:%M %p').lstrip('0')}"


class TaskAgent(Agent):
    name = "task"

    async def handle(self, ctx: AgentContext) -> AgentReply:
        text = ctx.text.strip()
        db = ctx.services.db
        now = ctx.now

        async with db.session() as s:
            open_tasks = list((await s.execute(
                select(Task).where(Task.user_id == ctx.user_id, Task.done.is_(False)).order_by(Task.due_at)
            )).scalars().all())

            if _LIST.search(text) and not text.lower().startswith(("remind", "add", "put")):
                if not open_tasks:
                    return AgentReply(text="Your list is empty.")
                items = [t.title + (f" ({fmt_due(as_utc(t.due_at).astimezone(now.tzinfo), now)})" if t.due_at else "")
                         for t in open_tasks[:8]]
                lead = f"You have {len(open_tasks)} open task{'s' if len(open_tasks) > 1 else ''}: "
                return AgentReply(text=lead + "; ".join(items) + ".",
                                  meta={"tasks": [t.id for t in open_tasks]})

            if _DONE.search(text) or _DELETE.search(text):
                target = _best_match(text, open_tasks)
                if target is None:
                    return AgentReply(text="I couldn't tell which task you mean. Ask me to list them first?")
                if _DELETE.search(text):
                    await s.delete(target)
                    verb = "Deleted"
                else:
                    target.done = True
                    verb = "Marked as done:"
                await s.commit()
                return AgentReply(text=f"{verb} {target.title}.", meta={"task_id": target.id})

            due, rest = parse_due(text, now)
            if m := _TIMER.match(rest if due else text):
                title = "Timer"
                if m.group(1) and due is None:
                    due, _ = parse_due(f"in {m.group(1)} {m.group(2)}", now)
            else:
                title = clean_title(rest)
            title = title[0].upper() + title[1:]
            task = Task(user_id=ctx.user_id, title=title[:300], due_at=due)
            s.add(task)
            await s.commit()

        when = fmt_due(due, now)
        msg = f"Okay, I'll remind you {when}: {title}." if when else f"Added to your list: {title}."
        return AgentReply(text=msg, meta={"task_id": task.id,
                                          "due_at": due.isoformat() if due else None})


def _best_match(text: str, tasks: list[Task]) -> Task | None:
    want = set(tokens(text)) - {"done", "finish", "complet", "tick", "mark", "delete", "remov",
                                "cancel", "task", "reminder", "list", "off", "check"}
    best, best_n = None, 0
    for t in tasks:
        n = len(want & set(tokens(t.title)))
        if n > best_n:
            best, best_n = t, n
    return best
