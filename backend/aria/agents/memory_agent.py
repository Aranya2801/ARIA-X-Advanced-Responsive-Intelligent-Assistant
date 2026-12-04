from __future__ import annotations

import re

from aria.agents.base import Agent, AgentContext, AgentReply
from aria.memory.extract import Fact, _third_person, extract_facts, forget_target, guess_importance

_VERB_S = re.compile(r"^User (\w+?)s\b")


def to_second_person(fact: str) -> str:
    """'User's sister is Meera' -> 'Your sister is Meera', 'User lives in Pune' -> 'You live in Pune'."""
    s = re.sub(r"^User's\b", "Your", fact)
    s = re.sub(r"^User is\b", "You're", s)
    s = re.sub(r"^User has\b", "You have", s)
    s = re.sub(r"^User doesn't\b", "You don't", s)
    if s.startswith("User ") and (m := _VERB_S.match(s)) and m.group(1) not in ("i", "ha", "wa"):
        s = f"You {m.group(1)}" + s[m.end():]
    s = re.sub(r"^User\b", "You", s)
    return re.sub(r"\buser's\b", "your", s)


class MemoryAgent(Agent):
    name = "memory"
    instructions = """The user is asking what you remember. Answer only from the
remembered facts listed below. If none of them answers the question, say you
don't know that yet and that they can tell you. Talk to the user as "you"."""

    async def handle(self, ctx: AgentContext) -> AgentReply:
        store = ctx.services.memory
        text = ctx.text.strip()

        if (about := forget_target(text)) is not None:
            gone = await store.forget(ctx.user_id, about)
            if not gone:
                return AgentReply(text=f"I didn't have anything stored about {about}.")
            return AgentReply(text=f"Done, I've forgotten {len(gone)} thing{'s' if len(gone) > 1 else ''} "
                                   f"about {about}.", meta={"forgotten": gone})

        facts = extract_facts(text)
        if not facts and re.match(r"^(please )?(remember|note|save|store|keep in mind)\b", text, re.I):
            body = re.sub(r"^(please )?(remember|note|save|store)( this| that)?( fact)?[:,]?\s*|"
                          r"^(please )?keep in mind( that)?\s*", "", text, flags=re.I)
            if body:
                facts = [Fact(_third_person(body.rstrip(".!")), "note", guess_importance(body))]
        if facts:
            saved = []
            for f in facts:
                mem, action = await store.add(ctx.user_id, f)
                saved.append({"id": mem.id, "text": mem.text, "action": action})
            said = "; ".join(to_second_person(f.text) for f in facts)
            return AgentReply(text=f"Got it. {said}.", meta={"saved": saved})

        # it's a question about what I know
        if re.search(r"\b(what|everything) (do )?you (know|remember)|what have i told you", text, re.I):
            items = await store.list(ctx.user_id)
            if not items:
                return AgentReply(text="You haven't told me anything to remember yet.")
            top = sorted(items, key=lambda m: -m.importance)[:6]
            return AgentReply(text="Here's what I know: " +
                              "; ".join(to_second_person(m.text) for m in top) + ".")

        if not ctx.memories:
            return AgentReply(text="I don't know that yet. If you tell me, I'll remember it.")
        if not ctx.has_llm:
            return AgentReply(text=to_second_person(ctx.memories[0].text) + ".")
        return AgentReply(request=self.build_request(ctx))
