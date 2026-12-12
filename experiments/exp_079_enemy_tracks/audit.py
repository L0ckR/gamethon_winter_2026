"""Count publicly reported opponent steps confirmed by subsequent observations."""
import json
from pathlib import Path

OUT=Path(__file__).parent

def audit(n):
    rows={}
    for path in sorted((OUT.parent/"live_logs").glob(f"dats-escape-test-{n}_*.jsonl"),key=lambda p:p.name[-21:]):
        with path.open() as stream:
            for line in stream:
                if line.endswith("}\n"):
                    r=json.loads(line)
                    if r.get("_type")=="turn":rows[r["obs"]["turnNo"]]=r["obs"]
    floors=set();walls=set();early=set();walked=set();nonadjacent=0;portals=[]
    for turn,obs in sorted(rows.items()):
        floors.update(map(tuple,obs.get("cells") or []))
        walls.update(map(tuple,obs.get("walls") or []))
        for enemy in obs.get("enemy") or []:
            path=list(map(tuple,enemy.get("walked") or []))
            walked.update(path)
            early.update(set(path)-floors)
            nonadjacent+=sum(abs(a-x)+abs(b-y)!=1 for (a,b),(x,y) in zip(path,path[1:]))
            if path and path[-1]!=tuple(enemy["position"]):
                portals.append({"turn":turn,"entrance":path[-1],"landing":enemy["position"]})
    return {"round":n,"last_turn":max(rows),"trail_cells":len(walked),"previously_unseen":len(early),
            "later_seen_as_floor":len(early&floors),"observed_walls_on_trail":len(walked&walls),
            "nonadjacent_consecutive_steps":nonadjacent,"possible_portals":portals}

if __name__=="__main__":
    report=[audit(n) for n in range(48,54)]
    (OUT/"server_tracks.json").write_text(json.dumps(report,indent=2))
    print([(r["round"],r["previously_unseen"],r["later_seen_as_floor"]) for r in report])
