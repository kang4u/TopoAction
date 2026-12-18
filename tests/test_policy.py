"""Token policy: shapes, BEV unpacking, and beam search = exhaustive joint argmax when the beam covers all paths."""
import itertools

import torch
import torch.nn.functional as F

from topoaction.models.policy import TokenPolicy, unpack_bev


def test_unpack_bits():
    b = torch.tensor([[[0b101101]]], dtype=torch.uint8)
    assert unpack_bev(b)[0, :, 0, 0].tolist() == [1, 0, 1, 1, 0, 1]


def test_beam_equals_exhaustive():
    torch.manual_seed(0)
    K, d = 6, 3
    m = TokenPolicy(codebook_size=K, depth=d, hidden=32).eval()
    bev = torch.randint(0, 64, (4, 64, 128), dtype=torch.uint8)
    st = torch.randn(4, 8)
    codes, lp = m.beam(bev, st, beam=K ** d)
    for i in range(4):
        best, arg = -1e9, None
        for seq in itertools.product(range(K), repeat=d):
            c = torch.tensor(seq)[None]
            logits = m(bev[i:i + 1], st[i:i + 1], c)
            s = sum(F.log_softmax(lg, -1)[0, c[0, lv]] for lv, lg in enumerate(logits)).item()
            if s > best:
                best, arg = s, seq
        assert tuple(codes[i].tolist()) == arg and abs(lp[i].item() - best) < 1e-4


def test_forward_shapes():
    m = TokenPolicy(codebook_size=16, depth=2, hidden=32)
    out = m(torch.zeros(3, 64, 128, dtype=torch.uint8), torch.zeros(3, 8), torch.zeros(3, 2, dtype=torch.long))
    assert [o.shape for o in out] == [torch.Size([3, 16])] * 2
