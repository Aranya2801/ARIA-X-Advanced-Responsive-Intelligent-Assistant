from aria.agents.base import Agent, AgentContext, AgentReply


class VisionAgent(Agent):
    name = "vision"
    temperature = 0.3
    max_tokens = 700
    instructions = """An image is attached. Describe only what you can actually see.
If text in the image is unreadable, say so. Don't identify real people from
their faces. For medical, legal or safety questions about the image, describe
what you see and suggest asking a professional."""

    async def handle(self, ctx: AgentContext) -> AgentReply:
        if not ctx.images:
            return AgentReply(text="I don't see an image. Attach one or turn on the camera, then ask again.")
        if not ctx.services.llm.active(vision=True):  # offline provider can't see
            return AgentReply(text="Image questions need an OpenAI or Anthropic key, and neither is set up.")
        return AgentReply(request=self.build_request(ctx))
