"""One Triton program per position, producing the CMPO cross-entropy and its logit gradient."""
import torch
import triton
import triton.language as tl

@triton.jit
def _loss(scores, targets, losses, gradients, count: tl.constexpr, block: tl.constexpr, batch: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, block)
    idx = row * count + col
    z = tl.load(scores + idx, mask=col < count, other=-float('inf')).to(tl.float32)
    y = tl.load(targets + idx, mask=col < count, other=0.).to(tl.float32)
    z = z - tl.max(z, 0)
    norm = tl.sum(tl.exp(z), 0)
    tl.store(losses + row, -tl.sum(tl.where(col < count, y * (z - tl.log(norm)), 0.), 0))
    tl.store(gradients + idx, (tl.exp(z)/norm-y)/batch, mask=col<count)

def cmpo_gradient(logits, targets):
    scores, targets = logits.contiguous(), targets.contiguous()
    n, k = scores.shape
    grad = torch.empty_like(scores)
    losses = scores.new_empty(n)
    _loss[(n,)](scores,targets,losses,grad,k,triton.next_power_of_2(k),n,num_warps=1)
    return losses.mean(), grad
