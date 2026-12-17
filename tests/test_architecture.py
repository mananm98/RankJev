import torch

from rankjev.model import SetHead, pack


class Tokenizer:
    eos_token_id = 0

    def encode(self, text, **kwargs):
        return list(text.encode())


def test_branches():
    _, pos, mask, ends = pack({"query": "q", "docs": ["a", "bb"]}, Tokenizer(), 32)
    a, b = ends
    assert mask[-1].all() and mask[b, 0] and not mask[b, a]
    assert pos[a + 1] == pos[a] - len("\nPassage: a")
    assert not mask.triu(1).any()


def test_set_head_equivariance():
    torch.manual_seed(1)
    head = SetHead(16).eval()
    x = torch.randn(1, 4, 16)
    torch.testing.assert_close(head(x[:, [2, 0, 1, 3]]), head(x)[:, [2, 0, 1]])
