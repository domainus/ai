"""Second public pilot of skew direction, lead and switch points."""

from .pilot import trial


if __name__ == "__main__":
    for lead in (90, 150, 180):
        for b in (176, 184):
            for skew in ("minus", "plus", "center", 25, 75, 105, 120, 135, 150):
                print(lead, b, skew, trial(lead, 1/8, skew, b=b, n=8192), flush=True)
