"""Record the exact published weight-6 planar open-boundary qLDPC SOTA frontier
from Liang, Eberhardt, Chen (PRX Quantum Nov 2025, arXiv:2504.08887, Table 1 & Appendix E)
and Steffan et al. (PRL 2025, arXiv:2504.09171, Table 1).
"""

import json
from pathlib import Path

# Complete Table 1 of Liang et al. (arXiv:2504.08887) for ungrafted weight-6 planar codes:
# minimal n achieved for each (k, d) across f = 1+x+x^a y^b, g = 1+y+x^c y^d (-5 <= a,b,c,d <= 6).
LIANG_2025_TABLE1_UNGRAFTED = {
    6:  {4: 54, 5: 77, 6: 88, 7: 117, 8: 150, 9: 165, 10: 204, 11: 228, 12: 247, 13: 294, 14: 345, 15: 400, 16: 425},
    7:  {4: 55, 5: 89, 6: 118, 7: 131, 8: 166, 9: 202, 10: 205, 11: 248, 12: 267, 13: 316, 14: 337, 15: 392, 16: 451},
    8:  {4: 59, 5: 94, 6: 105, 7: 137, 8: 173, 9: 188, 10: 230, 11: 276, 12: 288, 13: 326, 14: 347, 15: 368, 16: 426},
    9:  {4: 78, 5: 110, 6: 132, 7: 164, 8: 204, 9: 225, 10: 265, 11: 334, 12: 353, 13: 411, 14: 432, 15: 441, 16: 506},
    10: {4: 78, 5: 119, 6: 133, 7: 170, 8: 211, 9: 226, 10: 273, 11: 324, 12: 362, 13: 381, 14: 442, 15: 490, 16: 530},
    11: {4: 79, 5: 127, 6: 138, 7: 176, 8: 233, 9: 248, 10: 298, 11: 352, 12: 371, 13: 431, 14: 473, 15: 494, 16: 564},
    12: {4: 105, 5: 140, 6: 172, 7: 216, 8: 264, 9: 279, 10: 330, 11: 384, 12: 432, 13: 486, 14: 560, 15: 588, 16: 660},
    13: {4: 98, 5: 145, 6: 177, 7: 222, 8: 271, 9: 286, 10: 341, 11: 392, 12: 476, 13: 495, 14: 578, 15: 610, 16: 648},
}

# Complete Appendix E grafted weight-6 planar codes from Liang et al. (arXiv:2504.08887):
LIANG_2025_GRAFTED_W6 = [
    {"n": 44, "k": 6, "d": 4, "kd2_n": round(6 * 16 / 44, 4), "parent": [54, 6, 4], "box": [3, 3]},
    {"n": 78, "k": 6, "d": 6, "kd2_n": round(6 * 36 / 78, 4), "parent": [88, 6, 6], "box": [3, 3]},
    {"n": 107, "k": 7, "d": 7, "kd2_n": round(7 * 49 / 107, 4), "parent": [131, 7, 7], "box": [3, 4]},
    {"n": 173, "k": 8, "d": 9, "kd2_n": round(8 * 81 / 173, 4), "parent": [188, 8, 9], "box": [3, 4]},
    {"n": 268, "k": 8, "d": 12, "kd2_n": round(8 * 144 / 268, 4), "parent": [288, 8, 12], "box": [3, 3]},
    {"n": 348, "k": 10, "d": 13, "kd2_n": round(10 * 169 / 348, 4), "parent": [381, 10, 13], "box": [3, 5]},
    {"n": 362, "k": 13, "d": 11, "kd2_n": round(13 * 121 / 362, 4), "parent": [392, 13, 11], "box": [4, 4]},
    {"n": 386, "k": 12, "d": 12, "kd2_n": round(12 * 144 / 386, 4), "parent": [432, 12, 12], "box": [3, 4]},
    {"n": 405, "k": 9, "d": 15, "kd2_n": round(9 * 225 / 405, 4), "parent": [441, 9, 15], "box": [3, 4]},
    {"n": 450, "k": 11, "d": 15, "kd2_n": round(11 * 225 / 450, 4), "parent": [494, 11, 15], "box": [3, 5]},
]

STEFFAN_2025_W6 = [
    {"n": 288, "k": 8, "d": 12, "kd2_n": 4.0, "box": [3, 3]},
]

data = {
    "liang_2025_table1_ungrafted_w6": LIANG_2025_TABLE1_UNGRAFTED,
    "liang_2025_grafted_w6": LIANG_2025_GRAFTED_W6,
    "steffan_2025_tile_w6": STEFFAN_2025_W6,
}

p = Path("results/published_sota_frontier.json")
p.parent.mkdir(parents=True, exist_ok=True)
p.write_text(json.dumps(data, indent=2))
print(f"Wrote {p}")
