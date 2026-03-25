# Tutorial: Medical Treatment Triage

This tutorial demonstrates a safety-critical medical decision with domain expertise, adversarial testing, and Delphi consensus building.

## The Scenario

A 55-year-old patient with stage II non-small cell lung cancer needs a treatment plan. Three options are considered: aggressive chemotherapy, targeted therapy, and a combined approach.

## Full Code

See [`examples/03_medical_triage.py`](https://github.com/bingdongni/verdict/blob/main/examples/03_medical_triage.py).

## Key Concepts Demonstrated

1. **DomainExpert agent** with oncology knowledge base (RAG pattern)
2. **AdversarialVerifier** red-teaming treatment safety
3. **Delphi protocol** for building consensus across specialists
4. **Patient preference modelling** through stakeholder objectives
5. **Audit trail** for clinical compliance documentation
