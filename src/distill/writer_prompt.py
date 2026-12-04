"""The instructions a writer model gets to turn one brief into a realistic message.

The writer only writes the message text. It never decides the right answer:
that was already chosen by code (src/distill/picker.py).
"""

from distill.schemas import Case

RECORD_INTRO = (
    "Write one realistic chat message a person sends to their expense-tracking assistant "
    "to log a purchase they made."
)


def build_writer_prompt(case: Case) -> str:
    if case.task != "record":
        raise ValueError(f"no writer prompt yet for task: {case.task}")
    b = case.brief
    lines = [
        RECORD_INTRO,
        "Details to include:",
        f'- Amount, written exactly as: "{b["amount_words"]}".',
        f"- Where: {b['merchant']} (what was bought should fit '{b['category_hint']}', "
        "but don't name the category itself).",
        f'- When: use exactly the words "{b["date_words"]}".',
    ]
    if "account_words" in b:
        lines.append(f'- How it was paid: "{b["account_words"]}".')
    else:
        lines.append("- Do not say how it was paid.")
    lines.append(
        f"Style: length = {b['length']}; language = {b['language'].replace('_', ' ')}; "
        f"{'include one or two small typos' if b['typos'] else 'no typos'}."
    )
    lines.append(
        "Rules:\n- Include EVERY detail listed above, and NO other amount, date, shop "
        "or payment method.\n- Output only the message text, nothing else."
    )
    return "\n".join(lines)
