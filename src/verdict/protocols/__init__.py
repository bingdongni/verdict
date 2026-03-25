"""Formal deliberation protocols for multi-agent decision making."""

from verdict.protocols.base import (
    DeliberationProtocol,
    ProtocolRegistry,
    ProtocolResult,
    RoundResult,
    VoteRecord,
    protocol_registry,
)
from verdict.protocols.bayesian_agg import BayesianAggregation
from verdict.protocols.chain import ProtocolChain
from verdict.protocols.debate import StructuredDebate
from verdict.protocols.delphi import DelphiProtocol
from verdict.protocols.majority import MajorityJudgment
from verdict.protocols.nash import NashBargaining
from verdict.protocols.vcg import VCGMechanism

__all__ = [
    "BayesianAggregation",
    "DeliberationProtocol",
    "DelphiProtocol",
    "MajorityJudgment",
    "NashBargaining",
    "ProtocolChain",
    "ProtocolRegistry",
    "ProtocolResult",
    "RoundResult",
    "StructuredDebate",
    "VCGMechanism",
    "VoteRecord",
    "protocol_registry",
]
