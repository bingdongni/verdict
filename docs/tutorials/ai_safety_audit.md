# Tutorial: AI Safety Audit

This tutorial demonstrates using Verdict to evaluate whether an AI system should be deployed, with adversarial red-teaming and multi-protocol deliberation.

## The Scenario

An LLM-based customer service agent is ready for production. It performs well on benchmarks but shows occasional hallucination on edge cases. The team must decide: full deploy, staged rollout, or delay.

## Full Code

See [`examples/05_ai_safety_audit.py`](https://github.com/bingdongni/verdict/blob/main/examples/05_ai_safety_audit.py).

## Key Concepts Demonstrated

1. **AdversarialVerifier** with increased attack budget for red-teaming
2. **RiskAssessor** quantifying deployment risk via VaR/CVaR
3. **ProtocolChain** combining StructuredDebate with MajorityJudgment
4. **DevilsAdvocate** systematically arguing against the majority preference
5. **Safety-weighted objectives** (safety risk has 3x weight)
6. **Verification suite** catching overconfidence and thin margins
