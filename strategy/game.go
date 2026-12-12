package strategy

type Point [2]int

type Equipment struct {
	Armor int
	Cap   int
	Boots int
	Belt  int
}

type Pocket struct {
	Coins  int
	Cheese int
}

type Mouse struct {
	ID            string
	Position      Point
	Facing        string
	HP            int
	Speed         int
	ImmunityTurns int
	DashCooldown  int
	Pocket        Pocket
	Equipment     Equipment
	SeenBy        []string
}

type Trap struct {
	Position Point
	Type     string
	Facing   string
	Active   *bool
}

type Move struct {
	MouseID   string
	Action    string
	Reason    string
	Steps     int
	Requested int
	Position  Point
	Completed bool
	Alive     bool
}

type Bag struct {
	Position Point
	Equipment
	Pocket
}

type Arena struct {
	RoundID    string
	TurnNo     int
	NextTurnIn float64
	Size       Point
	Mice       []Mouse
	Enemy      []Mouse
	Cells      []Point
	Walls      []Point
	Coins      []Point
	Cheese     []Point
	Bags       []Bag
	Boots      []Point
	Belts      []Point
	Armors     []Point
	Caps       []Point
	Moves      []Move
	Traps      []Trap
	TrapEvents []Trap
}

type Action struct {
	ID     string   `json:"id"`
	Path   []Point  `json:"path,omitempty"`
	Heal   int      `json:"heal,omitempty"`
	Facing string   `json:"facing,omitempty"`
	Target string   `json:"target,omitempty"`
	Boost  bool     `json:"boost,omitempty"`
	Equip  []string `json:"equip,omitempty"`
}

type Command struct {
	RoundID string   `json:"roundId"`
	TurnNo  int      `json:"turnNo"`
	Mice    []Action `json:"mice"`
	Recall  bool     `json:"recall,omitempty"`
}

// Zero value enables the complete strategy. Switches allow paired offline trials.
type Config struct {
	NoRisk    bool
	NoPrior   bool
	NoBeam    bool
	NoScout   bool
	NoHazards bool
	NoSearch  bool
}
