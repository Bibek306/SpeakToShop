# runtime.py
"""
runtime.py — Compiles the SpeakToShop LangGraph instance using an in-memory
checkpointer (MemorySaver). No SQLite database or file is written to disk.
"""

from langgraph.checkpoint.memory import MemorySaver
from orchestrator import graph

# In-memory checkpointer: fast, zero files on disk
checkpointer = MemorySaver()

# Compile the graph
compiled_graph = graph.compile(checkpointer=checkpointer)

if __name__ == "__main__":
    print("Compiled LangGraph runtime initialized in memory (RAM) successfully.")