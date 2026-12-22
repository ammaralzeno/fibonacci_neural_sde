"""Shared Fibonacci vocabulary: level ratios, expert names and the event each expert should match."""

FIB_RATIOS = (0.0, 0.236, 0.382, 0.5, 0.618, 0.786, 1.0)

EXPERTS = ("Bounce", "Break", "Hover")
PROBS = ("p_bounce", "p_break", "p_hover")  # gate probability columns, in the order of EXPERTS

# Event types of experiments.neural_SDE.fibonacci_state_detection -> expert
EVENT_TO_EXPERT = {"pullback": "Bounce", "breakout": "Break", "hover": "Hover"}
