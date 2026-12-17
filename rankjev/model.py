import torch
from peft import LoraConfig, get_peft_model
from torch import nn
from transformers import Qwen3Model


def pack(row, tok, limit):
    """Branch each document off the same prefix. The final readout sees all branches."""

    def ids(text, n):
        return tok.encode(text, add_special_tokens=False)[:n]

    prefix = ids("Find the relevant passage. Query: " + row["query"], 64)
    tokens = list(prefix)
    positions = list(range(len(prefix)))
    spans = []
    for doc in row["docs"]:
        start = len(tokens)
        branch = ids("\nPassage: " + doc, limit) + [tok.eos_token_id]
        tokens.extend(branch)
        positions.extend(range(len(prefix), len(prefix) + len(branch)))
        spans.append((start, len(tokens)))
    tokens.append(tok.eos_token_id)
    positions.append(max(positions) + 1)
    mask = torch.ones(len(tokens), len(tokens), dtype=torch.bool).tril()
    for start, end in spans:
        mask[start:end, len(prefix) : start] = False
    return (
        torch.tensor(tokens),
        torch.tensor(positions),
        mask,
        torch.tensor([b - 1 for a, b in spans]),
    )


class SetHead(nn.Module):
    def __init__(self, h):
        super().__init__()
        self.project = nn.Linear(h, 256)
        self.blocks = nn.Sequential(
            *[
                nn.TransformerEncoderLayer(
                    256, 4, 512, dropout=0, batch_first=True, norm_first=True
                )
                for _ in range(2)
            ]
        )
        self.norm = nn.LayerNorm(256)
        self.key = nn.Linear(256, 256)
        self.query = nn.Linear(256, 256)

    def forward(self, x):
        z = self.norm(self.blocks(self.project(x)))
        return (self.key(z[:, :-1]) * self.query(z[:, -1:])).sum(-1) / 16


class Ranker(nn.Module):
    def __init__(self, mode, layers):
        super().__init__()
        base = Qwen3Model.from_pretrained(
            "Qwen/Qwen3-0.6B", num_hidden_layers=layers, attn_implementation="sdpa"
        )
        self.encoder = get_peft_model(
            base,
            LoraConfig(
                r=8,
                lora_alpha=16,
                target_modules=r"layers\.("
                + "|".join(map(str, range(layers - 4, layers)))
                + r")\.self_attn\.(q_proj|v_proj)",
            ),
        )
        h = base.config.hidden_size
        self.head = SetHead(h) if mode == "listwise" else nn.Linear(h, 1)

    def forward(self, batch):
        ids, pos, mask, ends = batch
        z = self.encoder(
            input_ids=ids[None],
            position_ids=pos[None],
            attention_mask=mask[None, None],
            use_cache=False,
        ).last_hidden_state.float()
        docs = z[:, ends]
        if isinstance(self.head, SetHead):
            return self.head(torch.cat([docs, z[:, -1:]], 1))
        return self.head(docs).squeeze(-1)
