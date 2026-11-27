from dataclasses import dataclass


SEED = 20261121
GAMMA = 0.05
REPS = 100
PERMUTATIONS = 199
TIMING_REPS = 10
PREVALENCE = 0.01


@dataclass(frozen=True)
class Design:
    name: str
    p: int
    q: int
    k: int
    m0: int
    final_sizes: tuple
    primary: int

    def methods(self):
        if self.name == "small":
            return ("PF", "U_B", "PL")
        return ("PF", "U_B", "PL", "SRHT", "OF", "U_m", "RCG")


MAIN = Design("main", 100, 50, 5, 3000, (1000, 2000, 4000, 8000), 4000)
SMALL = Design("small", 20, 12, 2, 128, (512,), 512)
TIMED_METHODS = ("PF", "U_B", "PL", "SRHT", "U_m", "F", "RCG")
