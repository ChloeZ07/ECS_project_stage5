"""Full-graph GCN training with cross-entropy on the labeled training nodes."""

import torch
from torch import nn
from torch.nn import functional as F

from local_code.base_class.method import method


class GraphConvolution(nn.Module):
    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(in_dim, out_dim))
        nn.init.xavier_uniform_(self.weight)

    def forward(self, features, adjacency):
        if features.is_sparse:
            projected = torch.sparse.mm(features, self.weight)
        else:
            projected = features @ self.weight
        return torch.sparse.mm(adjacency, projected)


class GCN(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim, num_layers, dropout):
        super().__init__()
        dims = [input_dim] + [hidden_dim] * (num_layers - 1)
        self.hidden = nn.ModuleList(
            GraphConvolution(in_dim, out_dim)
            for in_dim, out_dim in zip(dims, dims[1:])
        )
        self.classifier = GraphConvolution(hidden_dim, output_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, features, adjacency):
        for layer in self.hidden:
            features = F.relu(layer(features, adjacency))
        return self.classifier(self.dropout(features), adjacency)


class Method_GCN(method):
    def run(self):
        graph = self.data["graph"]
        utility = graph["utility"]
        split = self.data["train_test_val"]
        features = graph["X"]
        adjacency = utility["A"]
        labels = graph["y"]
        train_index = split["idx_train"]
        test_index = split["idx_test"]
        train_labels = labels[train_index]

        torch.manual_seed(self.seed)
        model = GCN(
            features.shape[1], self.hidden_dim, len(utility["class_names"]),
            self.num_layers, self.dropout,
        )
        optimizer = torch.optim.Adam(
            model.parameters(), lr=self.learning_rate, weight_decay=self.weight_decay,
        )
        self.history = {"train_loss": [], "train_acc": []}
        model.train()
        for epoch in range(1, self.max_epoch + 1):
            optimizer.zero_grad()
            train_logits = model(features, adjacency)[train_index]
            loss = F.cross_entropy(train_logits, train_labels)
            loss.backward()
            optimizer.step()

            train_loss = loss.item()
            train_acc = (train_logits.argmax(1) == train_labels).float().mean().item()
            self.history["train_loss"].append(train_loss)
            self.history["train_acc"].append(train_acc)
            if epoch == 1 or epoch % 20 == 0 or epoch == self.max_epoch:
                print(f"Epoch {epoch:3d}  loss {train_loss:.4f}  accuracy {train_acc:.4f}", flush=True)

        model.eval()
        with torch.no_grad():
            predicted = model(features, adjacency)[test_index].argmax(1)
        return {
            "pred_y": predicted.numpy(),
            "true_y": labels[test_index].numpy(),
            "train_node_ids": utility["node_ids"][train_index.numpy()],
            "test_node_ids": utility["node_ids"][test_index.numpy()],
            "class_names": utility["class_names"],
        }
