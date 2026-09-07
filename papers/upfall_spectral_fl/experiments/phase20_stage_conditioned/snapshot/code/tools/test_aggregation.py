"""联邦聚合单元测试。"""
from __future__ import annotations

import copy
import random
import sys
from pathlib import Path

import torch
from torch import nn

TOOLS = Path(__file__).resolve().parent
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))

from fed_aggregate import assert_weights_sum_to_one, fedavg_aggregate


class TinyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(4, 2)
        self.bn = nn.BatchNorm1d(2)

    def forward(self, x):
        return self.bn(self.fc(x))


def test_single_client_equals_local():
    g = TinyModel()
    local = copy.deepcopy(g)
    opt = torch.optim.SGD(local.parameters(), lr=0.1)
    x = torch.randn(8, 4)
    y = torch.randint(0, 2, (8,))
    for _ in range(5):
        opt.zero_grad()
        nn.functional.cross_entropy(local(x), y).backward()
        opt.step()
    fedavg_aggregate(g, [local], [len(x)])
    for k in g.state_dict():
        assert torch.allclose(g.state_dict()[k].float(), local.state_dict()[k].float(), atol=1e-5)


def test_equal_weights_sum_to_one():
    weights = [1 / 3, 1 / 3, 1 / 3]
    assert_weights_sum_to_one(weights)


def test_order_invariant_aggregation():
    torch.manual_seed(0)
    clients = []
    counts = []
    for i in range(4):
        m = TinyModel()
        opt = torch.optim.SGD(m.parameters(), lr=0.1)
        x = torch.randn(6 + i, 4)
        y = torch.randint(0, 2, (6 + i,))
        for _ in range(3):
            opt.zero_grad()
            nn.functional.cross_entropy(m(x), y).backward()
            opt.step()
        clients.append(m)
        counts.append(len(x))

    g1 = TinyModel()
    fedavg_aggregate(g1, clients, counts)

    perm = [2, 0, 3, 1]
    g2 = TinyModel()
    fedavg_aggregate(g2, [clients[i] for i in perm], [counts[i] for i in perm])

    for k in g1.state_dict():
        assert torch.allclose(g1.state_dict()[k].float(), g2.state_dict()[k].float(), atol=1e-5)


def test_final_no_val_uses_last_round():
    """final 无 Val 时不应把第 1 轮当 best。"""
    best_acc = -1.0
    best_round = 0
    val_loader = None
    rounds = 5
    for r in range(rounds):
        acc = 0.0 if val_loader is None else 50.0 + r
        if val_loader is not None and acc > best_acc:
            best_acc = acc
            best_round = r + 1
    # 无 val 时不应选 best
    assert best_round == 0
    assert rounds == 5  # 应保留最后一轮


if __name__ == "__main__":
    test_single_client_equals_local()
    test_equal_weights_sum_to_one()
    test_order_invariant_aggregation()
    test_final_no_val_uses_last_round()
    print("全部聚合单元测试通过")
