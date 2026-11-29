# AI and Large Language Models for the Built Environment: From First Principles to Frontier
# Capstone III, Step 1 — The task and its verifier (book listing 65)

import random

UNITS = [("m", "mm", 1000), ("mm", "m", 0.001), ("m", "cm", 100),
         ("cm", "m", 0.01), ("cm", "mm", 10), ("mm", "cm", 0.1),
         ("kN", "N", 1000), ("N", "kN", 0.001),
         ("MPa", "kPa", 1000), ("kPa", "MPa", 0.001)]

def fmt(x):
    """Write a number without trailing zeros: 3500.0 -> '3500', 0.45 ->
    '0.45'."""
    s = f"{x:.6f}".rstrip("0").rstrip(".")
    return s if s else "0"

def make_problem(rng):
    a, b, f = rng.choice(UNITS)
    digits = rng.randint(1, 4)
    value = rng.randint(1, 10 ** digits - 1)
    if rng.random() < 0.4:                     # sometimes a decimal value
        value = value / 10 ** rng.randint(1, 2)
    q = f"Convert {fmt(value)} {a} to {b}.\nAnswer: "
    return q, fmt(value * f)

def verify(answer_text, correct):
    """The verifier: does the model's answer equal the correct value?"""
    try:
        return abs(float(answer_text.strip()) - float(correct)) < 1e-9
    except ValueError:
        return False
