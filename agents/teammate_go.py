from agents.blocked_routes import BINARY, planner_command
from agents.memory import WorldMemory


class TeammateGoAgent:
    name = "teammate_go"

    def __init__(self, binary=BINARY):
        self.binary = binary
        self.mem = WorldMemory()
        self.previous_accepted = False

    def record_move_result(self, cmd, status, response):
        self.previous_accepted = (status == 200 and isinstance(response, dict)
                                  and response.get("code") == 0 and not response.get("errors"))

    def act(self, obs):
        self.mem.update(obs)
        cmd = planner_command({**obs, "_gtAccepted": self.previous_accepted}, self.binary)
        self.mem.last_cmd_paths = {a["id"]: list(map(tuple, a["path"])) for a in cmd["mice"] if a.get("path")}
        return cmd
