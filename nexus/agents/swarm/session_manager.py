"""Swarm session manager — multi-turn conversation state for agent interactions.

Manages the lifecycle of agent swarm sessions:
- Session creation and context initialization
- Turn-by-turn state accumulation
- Cross-agent communication channels
- Session persistence for post-mortem analysis
"""

from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field
from typing import Any

import structlog

logger = structlog.get_logger(__name__)


@dataclass
class AgentMessage:
    """Message passed between agents in a session."""
    sender: str
    recipient: str  # "*" for broadcast
    content: str
    data: dict[str, Any] = field(default_factory=dict)
    ts: float = field(default_factory=time.time)
    msg_type: str = "info"  # info, vote, veto, query, response


@dataclass
class SessionTurn:
    """One turn in a multi-turn session."""
    turn_id: int
    agents_invoked: list[str] = field(default_factory=list)
    results: dict[str, Any] = field(default_factory=dict)
    messages: list[AgentMessage] = field(default_factory=list)
    ts_start: float = field(default_factory=time.time)
    ts_end: float = 0.0
    consensus: str | None = None


class SwarmSession:
    """
    Multi-turn conversation state for an agent swarm execution.

    Lifecycle:
    1. create() → new session with pair context
    2. start_turn() → begin a new decision cycle
    3. record_result() → agent posts result
    4. post_message() → agent sends message to another
    5. end_turn() → finalize turn, compute consensus
    6. close() → end session, persist to storage
    """

    def __init__(
        self,
        pair: tuple[str, str],
        session_id: str | None = None,
        max_turns: int = 5,
    ) -> None:
        self.session_id = session_id or f"swarm-{uuid.uuid4().hex[:12]}"
        self.pair = pair
        self.max_turns = max_turns
        self.turns: list[SessionTurn] = []
        self.shared_state: dict[str, Any] = {}
        self.agent_channels: dict[str, list[AgentMessage]] = {}
        self.ts_created = time.time()
        self.ts_closed = 0.0
        self.final_decision: dict[str, Any] = {}
        logger.info("swarm_session_created", session=self.session_id, pair=pair)

    @property
    def current_turn(self) -> SessionTurn | None:
        return self.turns[-1] if self.turns else None

    @property
    def turn_count(self) -> int:
        return len(self.turns)

    def start_turn(self) -> SessionTurn:
        """Start a new decision turn."""
        if self.turn_count >= self.max_turns:
            raise RuntimeError(f"Max turns ({self.max_turns}) reached")
        turn = SessionTurn(turn_id=self.turn_count)
        self.turns.append(turn)
        logger.debug("swarm_turn_started", session=self.session_id, turn=turn.turn_id)
        return turn

    def record_result(self, agent_name: str, result: dict[str, Any]) -> None:
        """Record an agent's result for the current turn."""
        turn = self.current_turn
        if not turn:
            raise RuntimeError("No active turn")
        turn.agents_invoked.append(agent_name)
        turn.results[agent_name] = result
        # Store in shared state for cross-agent access
        self.shared_state[f"latest_{agent_name}"] = result

    def post_message(self, message: AgentMessage) -> None:
        """Post a message from one agent to another (or broadcast)."""
        turn = self.current_turn
        if turn:
            turn.messages.append(message)
        # Route to recipient channel
        recipient = message.recipient
        if recipient == "*":
            for channel in self.agent_channels.values():
                channel.append(message)
        else:
            if recipient not in self.agent_channels:
                self.agent_channels[recipient] = []
            self.agent_channels[recipient].append(message)

    def get_messages(self, agent_name: str) -> list[AgentMessage]:
        """Get all pending messages for an agent."""
        messages = self.agent_channels.get(agent_name, [])
        self.agent_channels[agent_name] = []  # Clear after reading
        return messages

    def end_turn(self, consensus: str | None = None) -> SessionTurn:
        """End the current turn and record consensus."""
        turn = self.current_turn
        if not turn:
            raise RuntimeError("No active turn")
        turn.ts_end = time.time()
        turn.consensus = consensus
        logger.debug(
            "swarm_turn_ended",
            session=self.session_id,
            turn=turn.turn_id,
            consensus=consensus,
            agents=len(turn.agents_invoked),
        )
        return turn

    def get_agent_history(self, agent_name: str) -> list[dict[str, Any]]:
        """Get an agent's results across all turns in this session."""
        history = []
        for turn in self.turns:
            if agent_name in turn.results:
                history.append({
                    "turn": turn.turn_id,
                    "result": turn.results[agent_name],
                    "consensus": turn.consensus,
                })
        return history

    def get_consensus_history(self) -> list[str | None]:
        """Get consensus decisions across all turns."""
        return [t.consensus for t in self.turns]

    def set_shared(self, key: str, value: Any) -> None:
        """Set a value in the shared state accessible by all agents."""
        self.shared_state[key] = value

    def get_shared(self, key: str, default: Any = None) -> Any:
        """Get a value from shared state."""
        return self.shared_state.get(key, default)

    def close(self, decision: dict[str, Any] | None = None) -> dict[str, Any]:
        """Close the session and return summary."""
        self.ts_closed = time.time()
        self.final_decision = decision or {}
        summary = self.to_dict()
        logger.info(
            "swarm_session_closed",
            session=self.session_id,
            turns=self.turn_count,
            decision=self.final_decision.get("action", "none"),
            duration_s=round(self.ts_closed - self.ts_created, 2),
        )
        return summary

    def to_dict(self) -> dict[str, Any]:
        return {
            "session_id": self.session_id,
            "pair": list(self.pair),
            "turns": self.turn_count,
            "turn_history": [
                {
                    "turn": t.turn_id,
                    "agents": t.agents_invoked,
                    "consensus": t.consensus,
                    "messages": len(t.messages),
                    "duration_ms": round((t.ts_end - t.ts_start) * 1000, 1) if t.ts_end else 0,
                }
                for t in self.turns
            ],
            "final_decision": self.final_decision,
            "shared_state_keys": list(self.shared_state.keys()),
            "ts_created": self.ts_created,
            "ts_closed": self.ts_closed,
        }


class SessionManager:
    """Manages multiple concurrent swarm sessions."""

    def __init__(self, max_concurrent: int = 5) -> None:
        self.max_concurrent = max_concurrent
        self._active: dict[str, SwarmSession] = {}
        self._completed: list[dict[str, Any]] = []

    def create_session(
        self, pair: tuple[str, str], max_turns: int = 5
    ) -> SwarmSession:
        if len(self._active) >= self.max_concurrent:
            # Close oldest session
            oldest_id = next(iter(self._active))
            self.close_session(oldest_id)

        session = SwarmSession(pair=pair, max_turns=max_turns)
        self._active[session.session_id] = session
        return session

    def get_session(self, session_id: str) -> SwarmSession | None:
        return self._active.get(session_id)

    def close_session(self, session_id: str) -> dict[str, Any] | None:
        session = self._active.pop(session_id, None)
        if session:
            summary = session.close()
            self._completed.append(summary)
            if len(self._completed) > 100:
                self._completed = self._completed[-50:]
            return summary
        return None

    def active_sessions(self) -> list[str]:
        return list(self._active.keys())

    def recent_completed(self, n: int = 10) -> list[dict[str, Any]]:
        return self._completed[-n:]
