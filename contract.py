"""Part E, Task E1: the extraction contract, defined once and used for both the prompt and the checker."""
import json

CONTRACT = {
    "reasoning": {"type": "string", "nullable": False, "note": "one sentence"},
    "customer_name": {"type": "string", "nullable": True},
    "product": {"type": "string", "nullable": True},
    "issue_type": {"type": "string", "nullable": False,
                   "allowed": ["billing", "technical", "cancellation", "other"]},
    "urgency": {"type": "string", "nullable": False, "allowed": ["urgent", "normal", "low"]},
    "refund_requested": {"type": "boolean", "nullable": False},
    "amount_inr": {"type": "number", "nullable": True, "note": "a boolean is not a number"},
}


def clean_for_prompt(text):
    return " ".join(text.replace("!", "").split())


def build_prompt(text, feedback=""):
    lines = ["Write only valid JSON following this contract (one JSON object, no other text):",
             json.dumps(CONTRACT)]
    if feedback:
        lines.append(feedback)
    lines.append("MESSAGE: " + text)
    return "\n".join(lines)


def parse(raw):
    """Strict json.loads; anything that is not a JSON object raises ValueError. Nothing is repaired."""
    value = json.loads(raw)
    if not isinstance(value, dict):
        raise ValueError("the reply is JSON but not a JSON object")
    return value


def _type_ok(value, kind):
    if kind == "string":
        return isinstance(value, str)
    if kind == "boolean":
        return isinstance(value, bool)
    if kind == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    raise ValueError("unknown contract type %r" % kind)


def check(result):
    """Return the list of problems: missing keys, wrong types and values outside the allowed lists."""
    problems = []
    for key, rule in CONTRACT.items():
        if key not in result:
            problems.append("missing key %s" % key)
            continue
        value = result[key]
        if value is None:
            if not rule["nullable"]:
                problems.append("%s must not be null" % key)
            continue
        if not _type_ok(value, rule["type"]):
            problems.append("%s must be a %s%s, got %r" % (
                key, rule["type"], " or null" if rule["nullable"] else "", value))
            continue
        if "allowed" in rule and value not in rule["allowed"]:
            problems.append("%s must be one of %s, got %r" % (key, ", ".join(rule["allowed"]), value))
    return problems
