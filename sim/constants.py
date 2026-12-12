"""Game constants and exact rules for DatsEscape (RatRace)."""

# Cell types in internal grid
CELL_VOID = 0
CELL_WALL = 1
CELL_FLOOR = 2
CELL_SPAWN = 3
CELL_EXIT = 4

# Directions: screen coordinates (y increases downward, up = (0, -1))
# Can be flipped in one place if server uses Cartesian +y = up
DIR_UP = 0
DIR_RIGHT = 1
DIR_DOWN = 2
DIR_LEFT = 3

DIR_NAMES = ("up", "right", "down", "left")
NAME_TO_DIR = {"up": 0, "right": 1, "down": 2, "left": 3}

# (dx, dy)
DIR_VEC = (
    (0, -1),  # up
    (1, 0),   # right
    (0, 1),   # down
    (-1, 0),  # left
)

OPPOSITE_DIR = (2, 3, 0, 1)

# Squad & mouse base stats
SQUAD_SIZE = 10
MAX_HP = 100
BASE_SPEED = 8
BOOTS_BONUS = 2
BASE_COIN_CAP = 5
BASE_CHEESE_CAP = 2
BELT_BONUS = 2

# Dash & combat
DASH_BASE_RANGE = 11
DASH_BOOST_BONUS = 3
DASH_BOOST_COST = 1
DASH_COOLDOWN = 4


def mouse_speed(mouse):
    """Public speed already includes boots. Older minimal observations can omit it."""
    if "speed" in mouse:
        return int(mouse["speed"])
    return BASE_SPEED + BOOTS_BONUS * bool((mouse.get("equipment") or {}).get("boots"))


def base_dash_for_speed(base_speed):
    """test-48 and earlier used 5/8. The balance starting with test-49 is 8/11."""
    return 8 if base_speed == 5 else DASH_BASE_RANGE


def mouse_dash_range(mouse):
    boots = BOOTS_BONUS * bool((mouse.get("equipment") or {}).get("boots"))
    return base_dash_for_speed(mouse_speed(mouse) - boots) + boots


def dash_target_reach(mouse):
    """Geometric upper bound including the target cell and an affordable boost."""
    cheese = (mouse.get("pocket") or {}).get("cheese", 0)
    return mouse_dash_range(mouse) + 1 + DASH_BOOST_BONUS * (cheese >= DASH_BOOST_COST)

DMG_FRONT = 20
DMG_SIDE = 30
DMG_BACK = 50

# Healing
CHEESE_HEAL_HP = 50

# Spawn & respawn
SPAWN_FREE_TURNS = 10
SPAWN_DELAY_DMG_PCT = 0.10  # 10% max HP per turn from turn 11
SPAWN_IMMUNITY_TURNS = 5
RESPAWN_WAIT_TURNS = 5
RECALL_MAX_ALIVE = 2  # Verified live on server: "recall needs fewer than 3 active mice" (< 3 => <= 2)

# Traps
TRAP_DISABLE_TURNS = 6  # Teleport interval; no measured change on the server.
HATCH_REARM_TURNS = 5  # Repeated damage on one tile in test-48 and test-50..52.


def trap_rearm_turns(kind):
    return HATCH_REARM_TURNS if kind == "hatch" else TRAP_DISABLE_TURNS
HATCH_DMG_PCT = 0.50
TELEPORT_RADIUS = 10
BALL_SPEED = 6  # Verified on live server test-2: rolling balls actually move 6 cells/turn!
BALL_DMG_PCT = 0.75
BALL_DISARM_TURNS = 0  # Rolling balls keep moving and can hit again next turn.
TRAP_SAFE_DIST_FROM_SPAWN = 19

# Scoring
SCORE_EVAC_MOUSE = 1
SCORE_EVAC_COIN = 15
SCORE_KILL = 1
LOSS_PENALTY_RATE = 0.005

# Default round settings
DEFAULT_MAX_TURNS = 900
DEFAULT_TURN_SEC = 1.5
