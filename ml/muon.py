"""Muon for trainable matrices, with a checkpoint-compatible AdamW companion."""
import torch


class MatrixMuon(torch.optim.AdamW):
    def __init__(self, params, *, lr, weight_decay=0.01, **kwargs):
        params = list(params)
        super().__init__(params, lr=lr, weight_decay=weight_decay, **kwargs)
        matrices = [p for p in params if p.requires_grad and p.ndim == 2]
        self.matrix_opt = torch.optim.Muon(
            matrices, lr=lr, weight_decay=weight_decay, adjust_lr_fn="match_rms_adamw"
        ) if matrices else None

    def step(self, closure=None):
        if closure is not None:
            raise ValueError("MatrixMuon expects backward() before step()")
        if self.matrix_opt:
            self.matrix_opt.param_groups[0]["lr"] = self.param_groups[0]["lr"]
            self.matrix_opt.step()
            self.matrix_opt.zero_grad(set_to_none=True)
        return super().step()

    def state_dict(self):
        state = super().state_dict()
        if self.matrix_opt:
            state["matrix_muon"] = self.matrix_opt.state_dict()
        return state

    def load_state_dict(self, state_dict):
        state = dict(state_dict)
        matrix = state.pop("matrix_muon", None)
        super().load_state_dict(state)
        if matrix is not None:
            self.matrix_opt.load_state_dict(matrix)
