"""Diverse pool of 8 specialized archetypes for sandbox, BC dataset diversity, and PPO league."""
from __future__ import annotations
from typing import Any, Dict, Type

from agents.base import BaseAgent
from agents.beam_agent import WaveSyncBeamAgent


ARCHETYPE_CONFIGS: Dict[str, Dict[str, Any]] = {
    # 1. Main champion singleton: synchronized wide beam search
    "wave_sync_beam": {
        "beam_width": 32,
        "beam_depth": 3,
        "wave_sync_weight": 1.15,
        "expected_squad_rate": 19.0,
        "enable_recall": True,
        "enable_combat": True,
        "combat_min_ev": 26.0,
        "combat_aggression": 1.0,
        "enable_defense": True,
        "enable_facing_pivot": True,
    },
    # 2. Explorer-rusher: fast map opening, aggressive early recall, high boots priority
    "explorer_rusher": {
        "beam_width": 20,
        "beam_depth": 3,
        "wave_sync_weight": 1.4,
        "expected_squad_rate": 22.0,
        "recall_margin": 0.95,
        "enable_recall": True,
        "enable_combat": False,
        "boots_roi": 32.0,
        "explore_weight": 34.0,
        "enable_facing_pivot": True,
    },
    # 3. Classic greedy farmer: independent mice, pure coin/belt/boots farming
    "greedy_farmer": {
        "beam_width": 16,
        "beam_depth": 2,
        "wave_sync_weight": 0.0,
        "enable_recall": False,
        "enable_combat": False,
        "enable_defense": True,
        "boots_roi": 24.0,
        "belt_roi": 24.0,
        "explore_weight": 10.0,
    },
    # 4. Center camper ganker: rushes near center, hunts loaded enemies in packs
    "center_camper_ganker": {
        "beam_width": 24,
        "beam_depth": 3,
        "wave_sync_weight": 0.6,
        "enable_recall": True,
        "enable_combat": True,
        "combat_min_ev": 14.0,
        "combat_aggression": 1.9,
        "center_camp_weight": 14.0,
        "cheese_roi": 14.0,
        "armor_base_roi": 18.0,
    },
    # 5. Assassin pack: high mobility (boots + cheese boost), aggressive dashes
    "assassin_pack": {
        "beam_width": 20,
        "beam_depth": 3,
        "wave_sync_weight": 0.7,
        "enable_combat": True,
        "combat_min_ev": 12.0,
        "combat_aggression": 2.2,
        "boots_roi": 30.0,
        "cheese_roi": 18.0,
        "armor_base_roi": 16.0,
        "danger_penalty": 12.0,
    },
    # 6. Tank survivor: zero-loss late-game specialist
    "tank_survivor": {
        "beam_width": 24,
        "beam_depth": 3,
        "wave_sync_weight": 0.9,
        "enable_recall": False,
        "enable_combat": True,
        "combat_min_ev": 45.0,
        "combat_aggression": 0.7,
        "armor_base_roi": 24.0,
        "cap_base_roi": 20.0,
        "cheese_roi": 14.0,
        "danger_penalty": 55.0,
        "safety_mult": 1.8,
    },
    # 7. Ring sweeper: sweeps outer/mid rings with belts for 7-coin hauls
    "ring_sweeper": {
        "beam_width": 24,
        "beam_depth": 3,
        "wave_sync_weight": 1.0,
        "belt_roi": 28.0,
        "boots_roi": 26.0,
        "ring_bias": 11.0,
        "enable_combat": True,
        "combat_min_ev": 30.0,
    },
    # 8. Adaptive hybrid: dynamically shifts between explorer -> farmer/ganker -> zero-loss survivor
    "adaptive_hybrid": {
        "beam_width": 36,
        "beam_depth": 3,
        "wave_sync_weight": 1.25,
        "expected_squad_rate": 20.0,
        "recall_margin": 1.10,
        "enable_recall": True,
        "enable_combat": True,
        "combat_min_ev": 24.0,
        "combat_aggression": 1.15,
        "boots_roi": 26.0,
        "belt_roi": 20.0,
        "explore_weight": 20.0,
        "enable_defense": True,
        "enable_facing_pivot": True,
    },
}


class AdaptiveHybridAgent(WaveSyncBeamAgent):
    """Dynamically adjusts beam weights based on round phase (turnNo, est_score, explored%)."""

    name = "adaptive_hybrid"

    def act(self, obs: dict) -> dict:
        turn = int(obs.get("turnNo", 0))
        max_t = int((obs.get("_simMeta") or {}).get("maxTurns", self.mem.max_turns))
        progress = turn / max(1, max_t)
        score = self.mem.est_score

        # Phase 1 (early): fast exploration, cheap recall, aggressive boots
        if progress < 0.25 and score < 1200:
            self.params["explore_weight"] = 26.0
            self.params["safety_mult"] = 0.75
            self.params["recall_margin"] = 1.0
            self.params["combat_min_ev"] = 22.0
        # Phase 2 (mid): balanced high-tempo wave farming + opportunistic center ganks
        elif progress < 0.70:
            self.params["explore_weight"] = 10.0
            self.params["safety_mult"] = 1.15 + min(0.8, score / 4000.0)
            self.params["recall_margin"] = 1.15
            self.params["combat_min_ev"] = 26.0
        # Phase 3 (late/endgame): protect high score, avoid 0.005*S penalties
        else:
            self.params["explore_weight"] = 4.0
            self.params["safety_mult"] = 1.85 + min(1.0, score / 5000.0)
            self.params["recall_margin"] = 1.45
            self.params["combat_min_ev"] = 36.0

        return super().act(obs)


def create_agent(archetype: str, overrides: Dict[str, Any] | None = None) -> BaseAgent:
    if archetype == "giga_v3":
        from ml.v3.agent import GigaSquadAgent
        return GigaSquadAgent(overrides)
    if archetype == "trail_escort":
        from agents.trail_escort import TrailEscortAgent
        return TrailEscortAgent(overrides)
    if archetype == "cuda_frontier":
        from agents.cuda_frontier import CudaFrontierAgent
        return CudaFrontierAgent(overrides)
    if archetype == "portal_scout":
        from agents.evac_scout import PortalScoutAgent
        return PortalScoutAgent(overrides)
    if archetype == "verified_route":
        from agents.evac_scout import VerifiedRouteAgent
        return VerifiedRouteAgent(overrides)
    if archetype == "frontier_escape":
        from agents.frontier_escape import FrontierEscapeAgent
        return FrontierEscapeAgent(overrides)
    if archetype == "branch_escape":
        from agents.branch_escape import BranchEscapeAgent
        return BranchEscapeAgent(overrides)
    if archetype == "maze_distance":
        from agents.maze_distance import MazeDistanceAgent
        return MazeDistanceAgent(overrides)
    if archetype == "teammate_go":
        from agents.teammate_go import TeammateGoAgent
        return TeammateGoAgent()
    go_variants = {
        "go_loaded_bags": "exp_096_loaded_bags",
        "go_carrier_footsteps": "exp_097_carrier_footsteps",
        "go_spawn_edges": "exp_098_spawn_edges",
        "go_carrier_exit": "exp_101_carrier_exit",
        "go_collision_response": "exp_102_collision_response",
        "go_ball_phase": "exp_100_ball_phase",
        "go_occupied_endpoint": "exp_099_occupied_endpoint",
    }
    if archetype in go_variants:
        from agents.teammate_go import BINARY, TeammateGoAgent
        return TeammateGoAgent(BINARY.parent.parent / go_variants[archetype] / BINARY.name)
    if archetype == "blocked_routes":
        from agents.blocked_routes import BlockedRoutesAgent
        return BlockedRoutesAgent(overrides)
    if archetype == "delivery_frontier":
        from agents.frontier_recovery import FrontierRecoveryAgent
        return FrontierRecoveryAgent(overrides)
    if archetype == "verified_ring":
        from agents.ring_passage import VerifiedRingAgent
        return VerifiedRingAgent(overrides)
    if archetype == "ring_passage":
        from agents.ring_passage import RingPassageAgent
        return RingPassageAgent(overrides)
    if archetype == "wall_evidence":
        from agents.wall_evidence import WallEvidenceAgent
        return WallEvidenceAgent(overrides)
    if archetype == "waypoint_scout":
        from agents.evac_scout import WaypointScoutAgent
        return WaypointScoutAgent(overrides)
    if archetype == "column_scout":
        from agents.evac_scout import ColumnScoutAgent
        return ColumnScoutAgent(overrides)
    if archetype == "tile_scout":
        from agents.evac_scout import TileScoutAgent
        return TileScoutAgent(overrides)
    if archetype == "evac_scout":
        from agents.evac_scout import EvacScoutAgent
        return EvacScoutAgent(overrides)
    if archetype == "red_city":
        from agents.red_city import RedCityAgent
        return RedCityAgent(overrides)
    if archetype == "peek_convoy":
        from agents.peek_convoy import PeekConvoyAgent
        return PeekConvoyAgent(overrides)
    if archetype == "fan_convoy":
        from agents.fan_convoy import FanConvoyAgent
        return FanConvoyAgent(overrides)
    if archetype in ("center_convoy", "center_runner_pure"):
        from agents.center_convoy import CenterConvoyAgent
        cfg_cc: Dict[str, Any] = {}
        if archetype == "center_runner_pure":
            cfg_cc["enable_combat"] = False
        if overrides:
            cfg_cc.update(overrides)
        ag = CenterConvoyAgent(cfg_cc)
        ag.name = archetype
        return ag
    if archetype == "cuda_squad_beam":
        return create_agent("joint_cmpo_bc", {
            "cuda_search_width": 32, "beam_roots": 12, "beam_guard": 2,
            "cover_attack": True, "avoid_loops": True, **(overrides or {}),
        })
    if archetype in ("joint_cmpo_bc", "online_cmpo"):
        from ml.joint_squad import JointSquadAgent
        return JointSquadAgent({**ARCHETYPE_CONFIGS["wave_sync_beam"], **(overrides or {}), "enable_recall": False})
    if archetype == "solo_history_bc":
        from ml.mobile_agent import HistoryBCAgent
        return HistoryBCAgent({**ARCHETYPE_CONFIGS["assassin_pack"], **(overrides or {})})
    if archetype == "solo_ring_hunter":
        from agents.solo_beam import SoloRingHunter
        return SoloRingHunter(overrides)
    if archetype == "solo_beam":
        from agents.solo_beam import SoloBeamAgent
        return SoloBeamAgent({**ARCHETYPE_CONFIGS["assassin_pack"], **(overrides or {})})
    if archetype == "route_solo":
        from ml.route_bc import RouteAgent
        return RouteAgent(overrides)
    if archetype == "ppo_mobile_solo":
        from ml.mobile_agent import MobileSoloAgent
        return MobileSoloAgent(overrides["ckpt"], overrides)
    if archetype in ("hydra_breaker", "hydra_pack_pure", "hydra_pack_breakthrough"):
        from agents.hydra_breaker import HydraBreakerAgent
        cfg: Dict[str, Any] = {}
        if archetype == "hydra_pack_pure":
            cfg["breakthrough_mode"] = False
        elif archetype == "hydra_pack_breakthrough":
            cfg["breakthrough_mode"] = True
        if overrides:
            cfg.update(overrides)
        ag = HydraBreakerAgent(cfg)
        ag.name = archetype
        return ag
    if archetype == "centralized_squad":
        from agents.squad_agent import CentralizedSquadAgent
        cfg = dict(ARCHETYPE_CONFIGS["assassin_pack"])
        cfg["wave_sync_weight"] = 1.1
        cfg["combat_min_ev"] = 15.0
        cfg["combat_aggression"] = 1.85
        cfg["enable_recall"] = True
        if overrides:
            cfg.update(overrides)
        ag = CentralizedSquadAgent(cfg)
        ag.name = "centralized_squad"
        return ag
    if archetype == "neural_squad_hybrid":
        from ml.hybrid_agent import NeuralSquadHybridAgent
        import pathlib
        cfg = dict(ARCHETYPE_CONFIGS["assassin_pack"])
        cfg.update({"combat_aggression": 1.4, "combat_min_ev": 12.0, "wave_sync_weight": 1.3, "boots_roi": 32.0, "belt_roi": 26.0, "safety_mult": 1.3, "enable_recall": True})
        if overrides:
            cfg.update(overrides)
        ckpt = cfg.get("ckpt") or str(pathlib.Path("/home/ivan/projects/gt/ml/checkpoints/bc_v2_256.pt"))
        ag = NeuralSquadHybridAgent(ckpt_path=ckpt, params=cfg)
        ag.name = "neural_squad_hybrid"
        return ag
    if archetype == "neural_bc" or archetype == "neural_ppo":
        from ml.neural_agent import NeuralTransformerAgent
        import pathlib
        ckpt = (overrides or {}).get("ckpt") or str(
            pathlib.Path("/home/ivan/projects/gt/ml/checkpoints")
            / ("ppo_transformer_best.pt" if archetype == "neural_ppo" else "bc_transformer_v1.pt")
        )
        ag = NeuralTransformerAgent(ckpt_path=ckpt, params=overrides)
        ag.name = archetype
        return ag
    cfg = dict(ARCHETYPE_CONFIGS.get(archetype, ARCHETYPE_CONFIGS["wave_sync_beam"]))
    if overrides:
        cfg.update(overrides)
    if archetype == "adaptive_hybrid":
        ag = AdaptiveHybridAgent(cfg)
    else:
        ag = WaveSyncBeamAgent(cfg)
    ag.name = archetype
    return ag
