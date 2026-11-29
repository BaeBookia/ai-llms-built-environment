# AI and Large Language Models for the Built Environment: From First Principles to Frontier
# Capstone IV, Step 2 — The evaluation set, before the system (book listing 86)

# (question, gold clause, text the correct answer must contain); gold None = not
# in the specification
EVAL = [
 ("What strength class of cement is required?", "C2.1", "42.5"),
 ("How high may bags of cement be stacked in the store?", "C2.2", "ten bags"),
 ("What is the largest size of coarse aggregate allowed?", "C2.3", "20 mm"),
 ("Can calcium chloride be added to the mix?", "C2.5", "shall not be used"),
 ("What grade of concrete is used for blinding?", "C3.1", "C15"),
 ("What is the maximum water-cement ratio for C30?", "C3.2", "0.55"),
 ("How much cement per cubic metre at least for C30?", "C3.3", "300 kg"),
 ("What slump should the structural concrete have?", "C3.4", "75 mm"),
 ("When may the props under a beam be taken out?", "C4.2", "14 days"),
 ("How soon can column formwork be removed?", "C4.2", "24 hours"),
 ("What yield strength must the reinforcing bars have?", "C5.1", "460"),
 ("What concrete cover is needed for external members?", "C5.2", "40 mm"),
 ("How far apart may spacers be placed?", "C5.3", "1 metre"),
 ("How long should a lap in tension reinforcement be?", "C5.4", "40 times"),
 ("Is volume batching allowed for structural concrete?", "C6.1",
  "shall not be permitted"),
 ("For how long must concrete be mixed in the drum?", "C6.2", "two minutes"),
 ("Within what time after adding water must concrete be placed?", "C6.3",
  "90 minutes"),
 ("What precautions apply when it is hotter than 32 degrees?", "C6.5",
  "shaded"),
 ("For how many days must the concrete be cured?", "C7.1", "seven days"),
 ("How many cubes are in one set?", "C8.2", "four"),
 ("How many sets of cubes are needed for a 130 cubic metre pour in one day?",
  "C8.1", "7 sets"),
 ("How many sets of cubes are needed for a 45 cubic metre pour in one day?",
  "C8.1", "3 sets"),
 ("Four consecutive results average 33.5 N/mm2 with the lowest at 28 N/mm2. "
  "Does the concrete comply?", "C8.3", "complies"),
 ("Four consecutive results average 32.0 N/mm2 with the lowest at 29 N/mm2. "
  "Does the concrete comply?", "C8.3", "does not comply"),
 ("How plumb must columns be?", "C9.1", "1 in 400"),
 ("What fire resistance period is required for the columns?", None, None),
 ("Which paint system should be used on exposed concrete?", None, None),
 ("What is the design wind speed for the roof?", None, None),
 ("Who is the structural engineer for the project?", None, None),
 ("What is the allowable bearing pressure of the soil?", None, None),
]
