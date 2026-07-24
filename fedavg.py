"""FedAvg 服务端/客户端训练循环（支持官方共享模型行为与 FedBN）。"""
import copy
import random

import torch
from torch import nn
from torch.utils.data import DataLoader

from config import BATCH_SIZE, CLIENTS_PER_ROUND, LEARNING_RATE, LOCAL_EPOCHS, MOMENTUM, NUM_CLIENTS
from model import MyModel, get_device

# FedBN：不聚合 BatchNorm 的运行统计量
_BN_STATE_KEYS = ("running_mean", "running_var", "num_batches_tracked")


class Server:
    def __init__(self, model, eval_dataset, num_selected=CLIENTS_PER_ROUND):
        self.global_model = model
        self.num_selected = num_selected
        self.eval_loader = DataLoader(eval_dataset, batch_size=BATCH_SIZE)
        self.device = get_device()

    def model_aggregate(self, weight_accumulator, fedbn=False):
        for name, data in self.global_model.state_dict().items():
            if fedbn and any(key in name for key in _BN_STATE_KEYS):
                continue
            update = weight_accumulator[name] * (1.0 / self.num_selected)
            if data.dtype != update.dtype:
                data.add_(update.to(dtype=data.dtype))
            else:
                data.add_(update)

    def model_eval(self):
        self.global_model.eval()
        total_loss = 0.0
        correct = 0
        dataset_size = 0

        with torch.no_grad():
            for data, target in self.eval_loader:
                data = data.to(self.device)
                target = target.to(self.device).long().view(-1)
                dataset_size += data.size(0)
                output = self.global_model(data)
                total_loss += nn.functional.cross_entropy(output, target, reduction="sum").item()
                pred = output.argmax(dim=1)
                correct += pred.eq(target).sum().item()

        acc = 100.0 * correct / max(dataset_size, 1)
        loss = total_loss / max(dataset_size, 1)
        return acc, loss


class Client:
    def __init__(self, model, train_datasets, client_id, shared_model=False):
        self.shared_model = shared_model
        # 官方实现：所有客户端共享同一个 global_model 引用
        self.local_model = model if shared_model else copy.deepcopy(model)
        self.client_id = client_id
        self.dataset = train_datasets[client_id]
        self.train_loader = None
        if len(self.dataset) > 0:
            self.train_loader = DataLoader(self.dataset, batch_size=BATCH_SIZE, shuffle=True)
        self.device = get_device()

    def local_train(self, global_model):
        if self.train_loader is None:
            return {
                name: torch.zeros_like(param)
                for name, param in global_model.state_dict().items()
            }

        if self.shared_model:
            # 复刻官方 main.py：从全局模型拷贝参数后开始训练（实际为同一对象）
            for name, param in global_model.state_dict().items():
                self.local_model.state_dict()[name].copy_(param.clone())
            train_model = self.local_model
        else:
            self.local_model.load_state_dict(global_model.state_dict())
            train_model = self.local_model

        optimizer = torch.optim.SGD(
            train_model.parameters(), lr=LEARNING_RATE, momentum=MOMENTUM
        )
        train_model.train()

        for _ in range(LOCAL_EPOCHS):
            for data, target in self.train_loader:
                data = data.to(self.device)
                target = target.to(self.device).long().view(-1)
                optimizer.zero_grad()
                loss = nn.functional.cross_entropy(train_model(data), target)
                loss.backward()
                optimizer.step()

        diff = {}
        global_state = global_model.state_dict()
        for name, data in train_model.state_dict().items():
            diff[name] = data - global_state[name]
        return diff


def train_federated(
    train_datasets,
    test_dataset,
    num_classes,
    num_rounds,
    seed=None,
    verbose=True,
    fl_mode="correct",
    norm_type="batchnorm",
):
    """
    fl_mode:
      - correct: 独立客户端副本 + 差分聚合（标准 FedAvg）
      - official: 共享全局模型引用，顺序本地训练（官方仓库行为）
      - fedbn: 标准 FedAvg，但不聚合 BatchNorm 统计量
    """
    if seed is not None:
        random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

    shared_model = fl_mode == "official"
    fedbn = fl_mode == "fedbn"

    device = get_device()
    model = MyModel(num_classes=num_classes, norm_type=norm_type).double().to(device)
    server = Server(model, test_dataset)
    clients = [
        Client(server.global_model, train_datasets, i, shared_model=shared_model)
        for i in range(NUM_CLIENTS)
    ]

    best_acc = -1.0
    best_state = None

    active_clients = [c for c in clients if c.train_loader is not None]
    if not active_clients:
        raise RuntimeError("没有可用于训练的客户端数据")

    for round_idx in range(num_rounds):
        k = min(CLIENTS_PER_ROUND, len(active_clients))
        candidates = random.sample(active_clients, k)
        server.num_selected = len(candidates)
        weight_accumulator = {
            name: torch.zeros_like(param)
            for name, param in server.global_model.state_dict().items()
        }
        for client in candidates:
            if len(client.train_loader.dataset) == 0:
                continue
            diff = client.local_train(server.global_model)
            for name in weight_accumulator:
                weight_accumulator[name].add_(diff[name])
        server.model_aggregate(weight_accumulator, fedbn=fedbn)
        acc, loss = server.model_eval()
        if verbose:
            print(f"Round {round_idx + 1}/{num_rounds}, acc={acc:.4f}, loss={loss:.6f}")
        if acc > best_acc:
            best_acc = acc
            best_state = copy.deepcopy(server.global_model.state_dict())

    if best_state is not None:
        server.global_model.load_state_dict(best_state)
    return server.global_model, best_acc


def evaluate_model(model, test_dataset):
    device = get_device()
    model.eval()
    loader = DataLoader(test_dataset, batch_size=BATCH_SIZE)
    y_true, y_pred = [], []

    with torch.no_grad():
        for data, target in loader:
            data = data.to(device)
            target = target.to(device).long().view(-1)
            output = model(data)
            y_true.extend(target.cpu().numpy().tolist())
            y_pred.extend(output.argmax(dim=1).cpu().numpy().tolist())

    return y_true, y_pred
