"""Output contracts for the LLM supervisor (measured in the confound experiment).

Three contracts, from weakest to strongest:

``free``
    No constraints. The model may answer in prose. This is the setting that the
    published LLM-in-the-loop papers use by default, and the one the campaign
    ran with before the aliases were added.

``aliases``
    Tolerant parsing (key/value aliases, nested unwrapping), an explicit retry
    prompt and a larger token budget. No decoding constraint.

``grammar``
    Constrained decoding: a GBNF grammar built from the *same* sets the validator
    enforces (``OPERATOR_NAMES``, ``APD_PROFILE_NAMES``, ``TOPOLOGY_NAMES`` and
    the numeric ranges of ``_param_ranges``). By construction every sampled
    string is a syntactically valid, fully-specified policy object, so a schema
    rejection becomes impossible; only transport failures remain.

The three contracts differ *only* in how the model's answer is constrained, so a
difference in the fallback rate isolates the decoding channel.
"""
from __future__ import annotations

from typing import Dict

CONTRACTS = ("free", "aliases", "grammar", "grammar_mechanism")

#: GBNF grammar mirroring the validator: same operator/profile/topology sets and
#: numeric domains, fixed key order so the object is always complete.
GRAMMAR = r"""
root ::= policy
policy ::= "{" ws "\"operator_choice\":" ws op "," ws "\"operator_params\":" ws params "," ws "\"apd_alpha\":" ws alpha "," ws "\"apd_profile\":" ws prof "," ws "\"topology_estimate\":" ws topo ws "}"
params ::= "{" ws "\"F\":" ws fval "," ws "\"CR\":" ws crqval "," ws "\"eta_c\":" ws etacval "," ws "\"eta_m\":" ws etamval "," ws "\"q\":" ws crqval "," ws "\"xi\":" ws xival ws "}"
op ::= "\"llm_sbx\"" | "\"llm_de\"" | "\"llm_perturb\"" | "\"acor_mixture\""
prof ::= "\"convex_barrier\"" | "\"sigmoidal_barrier\"" | "\"exponential_barrier\"" | "\"diversity_boost\""
topo ::= "\"regular\"" | "\"degenerate\"" | "\"disconnected\"" | "\"multimodal\""
alpha ::= "0." [5-9] [0-9]? | [1-4] "." [0-9] [0-9]?
fval ::= "0." [1-9] [0-9]? | "1." [0-1] [0-9]? | "1.20" | "1.2" | "1"
crqval ::= "0.0" [5-9] | "0." [1-9] [0-9]? | "1.00" | "1.0" | "1"
xival ::= "0." [1-9] [0-9]? | "1.00" | "1.0" | "1"
etacval ::= ([2-9] | [1-4] [0-9]) ("." [0-9])? | "50.0" | "50"
etamval ::= ([5-9] | [1-5] [0-9]) ("." [0-9])?
ws ::= [ \t\n]*
"""


#: H2 contract: the supervisor chooses one *mechanism* instead of nudging scalars.
#: Same discipline as ``GRAMMAR`` (rule names without underscores, values from the
#: validator's sets), but a single decision field plus an auditable rationale code.
GRAMMAR_MECHANISM = r"""
root ::= "{" ws "\"mechanism\":" ws mech "," ws "\"rationale_code\":" ws code ws "}"
mech ::= "\"relocate_dirs\"" | "\"apd_fill\"" | "\"disable_acor\"" | "\"identity\""
code ::= "\"niche_collapse\"" | "\"low_occupancy\"" | "\"acor_stagnant\"" | "\"no_action\""
ws ::= [ \t\n]*
"""

#: Actions the mechanism contract may return.
MECHANISM_ACTIONS = ("relocate_dirs", "apd_fill", "disable_acor", "identity")


def extra_body_for(contract: str, temperature: float) -> Dict[str, object]:
    """Return the ``extra_body`` mapping that realises a contract."""
    c = str(contract).strip().lower()
    if c not in CONTRACTS:
        raise ValueError(f"unknown contract {contract!r}; expected one of {CONTRACTS}")
    body: Dict[str, object] = {}
    if c == "grammar":
        body["grammar"] = GRAMMAR
    elif c == "grammar_mechanism":
        body["grammar"] = GRAMMAR_MECHANISM
    return body


def max_tokens_for(contract: str, aliases_budget: int) -> int:
    """Token budget per contract (``free`` gets the tight historical budget)."""
    c = str(contract).strip().lower()
    if c == "free":
        return aliases_budget // 2 if aliases_budget > 2 else aliases_budget
    if c == "grammar_mechanism":
        return min(64, aliases_budget)
    return aliases_budget
