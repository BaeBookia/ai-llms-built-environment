# AI and Large Language Models for the Built Environment: From First Principles to Frontier
# Module 24, Section 24.3 (book listing in Part VI)

# Concrete cost for the Asokoro slab: AI draft, hand check and fix
AREA, THICK_MM, RATE = 600, 150, 150_000   # drawings; assumed rate per m3
HAND_CHECK = 600 * 0.150 * 150_000         # by hand: 90 m3 x 150,000

def concrete_cost_ai(area_m2, rate, thickness_mm=200):   # as the AI wrote it
    return area_m2 * thickness_mm / 1000 * rate

def concrete_cost(area_m2, thickness_mm, rate):   # fixed: no silent default
    if not 100 <= thickness_mm <= 400:
        raise ValueError(f"slab thickness {thickness_mm} mm is implausible")
    return area_m2 * thickness_mm / 1000 * rate

def check(name, value):
    verdict = "PASS" if abs(value - HAND_CHECK) < 1 else "FAIL"
    print(f"{name:<10} NGN {value:>12,.0f}  {verdict}")

check("AI draft", concrete_cost_ai(AREA, RATE))
check("corrected", concrete_cost(AREA, THICK_MM, RATE))
try:
    concrete_cost(AREA, 0.15, RATE)        # thickness typed in metres
except ValueError as err:
    print("caught:", err)
