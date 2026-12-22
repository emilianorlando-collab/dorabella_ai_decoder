"""Dorabella 56-Agent Agentic AI Cryptanalysis Swarm.

Replaces random quantum sampling with a neuro-symbolic multi-agent swarm:
- Exact 4-alphabet rotating bijection & coupled-variable CSP kernel
- Multi-tier 1897 Victorian & common English lexical/fluency engine
- 56 specialized agents across 7 divisions collaborating via a shared Blackboard
- Optional live LLM reasoning bridge (via env var, never hardcoded keys)
"""

from .cipher_kernel import CipherKernel, CipherModel, HypothesisMode
from .llm_client import LLMClient, LLMConfig
from .open_council import OpenCouncilConfig, OpenCouncilOrchestrator, build_open_56_agent_roster
from .orchestrator import SwarmConfig, SwarmOrchestrator

__all__ = [
    "CipherKernel",
    "CipherModel",
    "HypothesisMode",
    "LLMClient",
    "LLMConfig",
    "OpenCouncilConfig",
    "OpenCouncilOrchestrator",
    "SwarmConfig",
    "SwarmOrchestrator",
    "build_open_56_agent_roster",
]
