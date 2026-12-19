"""LoRA: ajuste fino leve do estilo de cada canal, sem treinar o DiT inteiro.

Cada camada linear escolhida ganha duas matrizes pequenas (down: d -> r,
up: r -> d), começando em zero. Só elas treinam: o arquivo do canal fica
com poucos megabytes e dá para repetir o ajuste toda semana.
"""
from __future__ import annotations

import fnmatch
import math
from typing import Dict, Iterable, List

import torch
import torch.nn as nn

DEFAULT_TARGETS = ("blocks.*.attn.qkv", "blocks.*.attn.proj", "blocks.*.cross.q", "blocks.*.cross.kv",
                   "blocks.*.cross.proj", "blocks.*.ff.w12", "blocks.*.ff.w3")


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, rank: int = 16, alpha: float = 16.0, dropout: float = 0.0):
        super().__init__()
        self.base = base
        for p in base.parameters():
            p.requires_grad_(False)
        self.rank, self.alpha = rank, alpha
        self.scale = alpha / rank
        self.down = nn.Linear(base.in_features, rank, bias=False)
        self.up = nn.Linear(rank, base.out_features, bias=False)
        nn.init.kaiming_uniform_(self.down.weight, a=math.sqrt(5))
        nn.init.zeros_(self.up.weight)
        self.down.to(base.weight.device)
        self.up.to(base.weight.device)
        self.drop = nn.Dropout(dropout) if dropout else nn.Identity()

    def forward(self, x):
        y = self.base(x)
        return y + self.up(self.down(self.drop(x.to(self.down.weight.dtype)))).to(y.dtype) * self.scale

    @torch.no_grad()
    def merged(self) -> nn.Linear:
        """Devolve uma Linear comum com o LoRA somado ao peso (sem custo na hora de gerar)."""
        lin = nn.Linear(self.base.in_features, self.base.out_features, bias=self.base.bias is not None)
        lin.to(self.base.weight.device, self.base.weight.dtype)
        delta = (self.up.weight.float() @ self.down.weight.float()) * self.scale
        lin.weight.copy_(self.base.weight.float() + delta)
        if self.base.bias is not None:
            lin.bias.copy_(self.base.bias)
        return lin


def _matches(name: str, targets: Iterable[str]) -> bool:
    return any(fnmatch.fnmatchcase(name, t) for t in targets)


def _set_child(root: nn.Module, name: str, new: nn.Module) -> None:
    parent_name, _, attr = name.rpartition(".")
    parent = root.get_submodule(parent_name) if parent_name else root
    setattr(parent, attr, new)


def inject_lora(model: nn.Module, targets: Iterable[str] = DEFAULT_TARGETS, rank: int = 16, alpha: float = 16.0,
                dropout: float = 0.0, freeze_rest: bool = True) -> List[str]:
    """Troca as Linear escolhidas por LoRALinear. Devolve os nomes trocados."""
    targets = tuple(targets)
    names = [n for n, m in model.named_modules() if isinstance(m, nn.Linear) and _matches(n, targets)]
    if not names:
        raise ValueError("nenhuma camada combinou com os alvos do LoRA")
    if freeze_rest:
        for p in model.parameters():
            p.requires_grad_(False)
    for n in names:
        _set_child(model, n, LoRALinear(model.get_submodule(n), rank, alpha, dropout))
    return names


def lora_state_dict(model: nn.Module) -> Dict[str, torch.Tensor]:
    out = {}
    for n, m in model.named_modules():
        if isinstance(m, LoRALinear):
            out[f"{n}.down.weight"] = m.down.weight.detach()
            out[f"{n}.up.weight"] = m.up.weight.detach()
    return out


def load_lora(model: nn.Module, state: Dict[str, torch.Tensor], strict: bool = True) -> int:
    """Carrega pesos LoRA (o modelo já precisa ter passado por inject_lora com o mesmo rank)."""
    mods = {n: m for n, m in model.named_modules() if isinstance(m, LoRALinear)}
    loaded = 0
    for key, val in state.items():
        n, _, which = key.rpartition(".")  # ...down.weight -> (..., down)
        n, _, part = n.rpartition(".")
        if n not in mods:
            if strict:
                raise KeyError(f"camada LoRA não encontrada: {n}")
            continue
        getattr(mods[n], part).weight.data.copy_(val.to(getattr(mods[n], part).weight.dtype))
        loaded += 1
    if strict and loaded != 2 * len(mods):
        raise ValueError(f"LoRA incompleto: {loaded} de {2 * len(mods)} matrizes")
    return loaded


def merge_lora(model: nn.Module) -> int:
    """Soma o LoRA nos pesos e volta às Linear comuns. Devolve quantas camadas mudaram."""
    names = [n for n, m in model.named_modules() if isinstance(m, LoRALinear)]
    for n in names:
        _set_child(model, n, model.get_submodule(n).merged())
    return len(names)


def trainable_parameters(model: nn.Module) -> List[nn.Parameter]:
    return [p for p in model.parameters() if p.requires_grad]
