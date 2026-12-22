"""Per-run switches carried in the LangGraph config (slice 7 module 8).

A setting is process-wide: flipping settings.duplicates_enabled for a demo run
would also switch it off for a real run happening at the same moment in
another thread. A flag in the run's own config affects that run only.
"""

from langchain_core.runnables import RunnableConfig

DEMO = "demo"  # key under config["configurable"]


def is_demo(config: RunnableConfig | None) -> bool:
    """A public demo run: no project data (R2/R5 skipped), never resumed."""
    return bool(config and config.get("configurable", {}).get(DEMO))
