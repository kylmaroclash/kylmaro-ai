"""ROCm 7.2.1 / RX 9070 XT workaround for Plan C on the GPU.

A Linear whose output holds more than 2**24 numbers returns garbage past that index on this ROCm build
(same bug the FirstLight trainer works around in components.py). Every Linear is now split by rows (any layer can pass
the limit at training batch sizes: InteractionBias did). Plan C's PairBias MLP builds a
[B, Q, K, 32] tensor (tile placement: Q = 576 tiles), which passes 2**24 from batch ~32 up, so tile
scores came out wrong while card scores stayed exact. This splits the PairBias work along the batch so
every piece stays under the limit. Same math; on the CPU nothing changes. Never edits the model code.
"""
import torch

LIMIT = 2 ** 24 - 1


def _chunked_forward(mod, orig):
    def forward(q, k, dt):
        if not q.is_cuda:
            return orig(q, k, dt)
        B, Q, K = q.shape[0], q.shape[1], k.shape[1]
        widest = max(m.out_features for m in mod.mlp if isinstance(m, torch.nn.Linear))
        per_row = Q * K * max(widest, 8)                       # 8 = pair features before the first Linear
        step = max(1, LIMIT // per_row)
        if step >= B:
            return orig(q, k, dt)
        if step * per_row > LIMIT:
            raise RuntimeError(f"PairBias row too large for the ROCm limit: {Q}x{K}x{widest}")
        return torch.cat([orig(q[i:i + step], k[i:i + step], dt) for i in range(0, B, step)], 0)
    return forward


def _chunked_place(net, orig):
    widest = max(m.out_features for m in net.modules() if isinstance(m, torch.nn.Linear))
    step = max(1, LIMIT // (576 * widest))                      # every tile-head tensor is [rows, 576, <= widest]

    def place_logits(out, place_card):
        B = place_card.shape[0]
        if not place_card.is_cuda or B <= step:
            return orig(out, place_card)
        return torch.cat([orig({k: v[i:i + step] for k, v in out.items() if torch.is_tensor(v) and v.dim() and v.shape[0] == B},
                               place_card[i:i + step]) for i in range(0, B, step)], 0)
    return place_logits


def _chunked_linear(mod, orig):
    """Any Linear: split the rows so neither the input nor the output of one call passes 2**24 numbers.
    (Found 2026-12-16: InteractionBias's MLP [B, N, N, 32] at B 448, N 44 went wrong from element 2**24 on.)
    The backward pass goes through the same pieces, so the gradients obey the limit too."""
    width = max(mod.in_features, mod.out_features)
    step = max(1, LIMIT // width)

    def forward(x):
        if not x.is_cuda or x.numel() // max(1, x.shape[-1]) <= step:
            return orig(x)
        lead = x.shape[:-1]
        x2 = x.reshape(-1, x.shape[-1])
        y = torch.cat([orig(x2[i:i + step]) for i in range(0, x2.shape[0], step)], 0)
        return y.reshape(*lead, y.shape[-1])
    return forward


def apply(net):
    """Patch every Linear, every PairBias and the tile head, in place. Returns how many PairBias were patched."""
    from planc_net.model.unit_net import PairBias
    for m in net.modules():
        if isinstance(m, torch.nn.Linear) and not getattr(m, "_rocm_chunked", False):
            m.forward = _chunked_linear(m, m.forward)
            m._rocm_chunked = True
    if not getattr(net, "_rocm_place_chunked", False):
        net.place_logits = _chunked_place(net, net.place_logits)
        net._rocm_place_chunked = True
    n = 0
    for m in net.modules():
        if isinstance(m, PairBias) and not getattr(m, "_rocm_chunked", False):
            m.forward = _chunked_forward(m, m.forward)
            m._rocm_chunked = True
            n += 1
    return n
