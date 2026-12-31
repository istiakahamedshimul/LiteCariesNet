"""Fixed numbers of the study. Every script reads them from here."""

from dataclasses import dataclass

# ---- Photographs -----------------------------------------------------------------------------
IMAGE_HEIGHT = 480
IMAGE_WIDTH = 640
BORDER_GRAY = 114                       # gray value of the border around a photograph that is not 4:3
CELL_SIZE = 16                          # LiteCariesNet answers once for every 16 x 16 pixels

VIEWS = ("Frontal", "Left_Lateral", "Right_Lateral", "Maxillary_Occlusal", "Mandibular")
OCCLUSAL_VIEWS = ("Mandibular", "Maxillary_Occlusal")
GROUPS = ("pilot", "no_retractors", "retractors")          # the three folders of the dataset
CARIES_CLASSES = ("D", "d")                                # caries in permanent and in primary teeth, used as one class
MIN_BOX_SHARE = 0.005                                      # narrower boxes (share of the photograph) are label errors
MIN_BOX_PIXELS = 4                                         # after cutting a box at the edge of the photograph

# ---- People and split ------------------------------------------------------------------------
SEED = 2027
PARTS = 4                               # parts of the cross-validation on the development people
LOCKED_SHARE = 0.2                      # share of people on known phones who were set aside for the locked test
LOCKED_PART = -1                        # part number of the locked test
UNSEEN_PHONES = {"SM-A045F": "Galaxy A04", "SM-N985F": "Galaxy Note20 Ultra"}
SEEN_PHONES = {"SM-A235F": "Galaxy A23"}

# ---- Detections ------------------------------------------------------------------------------
MIN_SCORE = 0.01                        # weaker detections are dropped
DUPLICATE_OVERLAP = 0.5                 # of two detections that overlap more than this, the stronger one is kept
MAX_DETECTIONS = 50                     # per photograph
MATCH_OVERLAP = 0.5                     # a detection is right if it overlaps a dentist's box at least this much

# ---- One answer per person -------------------------------------------------------------------
MISSED_AIM = 0.05                       # share of development people with caries who lie below the low cut-off
NOT_SURE_AIM = 0.10                     # share of all development people who lie between the two cut-offs
ANSWERS = (
    "No visible caries found. See a dentist if you have pain.",
    "Not sure. Take the photograph again or ask a health assistant.",
    "Possible caries found. Please see a dentist.",
)

BOOTSTRAP_SAMPLES = 1000


@dataclass(frozen=True)
class TrainingSettings:
    """Settings shared by all models."""

    steps: int = 5000
    warmup_steps: int = 300
    people_per_step: int = 6
    photos_per_person: int = 4
    learning_rate: float = 2e-3
    backbone_factor: float = 0.3        # the pretrained backbone of LiteCariesNet learns more slowly
    last_learning_rate_share: float = 0.01
    weight_decay: float = 0.05
    gradient_limit: float = 10.0
    average_decay: float = 0.999        # moving average of the weights, used for testing
    kept_aside_share: float = 0.12      # people of every training who are not used to change the weights

    @classmethod
    def full(cls):
        """5,000 steps: the main results."""
        return cls()

    @classmethod
    def short(cls):
        """2,500 steps: the short rounds that compared design ideas (S5 Table)."""
        return cls(steps=2500, warmup_steps=200, average_decay=0.998)


def random_start(part, repeat=0):
    """Seed of one training. Part -1 is the final training on all development people."""
    return SEED + part + 100 * repeat
