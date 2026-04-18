---
name: Trade Post-Mortem Writer
description: Structured trade review for Mem0 + LightRAG ingestion.
---

# Trade Post-Mortem Writer

On fill close, build `TradePostMortem` and call `persist_postmortem`; agents query before re-entry.
