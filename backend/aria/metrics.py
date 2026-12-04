from prometheus_client import Counter, Histogram

REQUESTS = Counter("aria_requests_total", "Chat turns handled", ["intent", "stage"])
ROUTE_LATENCY = Histogram(
    "aria_route_seconds", "Time spent in the intent router",
    buckets=(0.0005, 0.001, 0.0025, 0.005, 0.01, 0.05, 0.25, 1, 3),
)
LLM_LATENCY = Histogram(
    "aria_llm_seconds", "LLM call duration", ["provider"],
    buckets=(0.1, 0.25, 0.5, 1, 2, 4, 8, 16, 32),
)
LLM_ERRORS = Counter("aria_llm_errors_total", "Failed LLM calls", ["provider"])
MEMORY_WRITES = Counter("aria_memory_writes_total", "Memories stored", ["kind", "action"])
