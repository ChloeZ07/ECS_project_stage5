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

    def forward(self, features, adjacency, preaggregated=False):
        for index, layer in enumerate(self.hidden):
            if index == 0 and preaggregated:
                features = F.relu(features @ layer.weight)
            else:
                features = F.relu(layer(features, adjacency))
        return self.classifier(self.dropout(features), adjacency)


def add_feature_edges(features, adjacency, neighbors, mix):
    """Blend the citation graph with edges between similar papers."""
    unit = F.normalize(features, dim=1)
    similarity = unit @ unit.T
    similarity.fill_diagonal_(-1)
    weights, closest = similarity.topk(neighbors, sorted=False)
    nodes = torch.arange(len(features), device=features.device)
    indices = torch.stack((nodes.repeat_interleave(neighbors), closest.flatten()))
    edges = torch.sparse_coo_tensor(indices, weights.flatten().clamp_min(0), adjacency.shape)
    loops = torch.sparse_coo_tensor(
        torch.stack((nodes, nodes)), torch.ones_like(nodes, dtype=adjacency.dtype), adjacency.shape,
    ).coalesce()
    edges = (edges + edges.transpose(0, 1) + loops).coalesce()
    scale = torch.sparse.sum(edges, dim=1).to_dense().rsqrt()
    rows, columns = edges.indices()
    normalized = torch.sparse_coo_tensor(
        edges.indices(), scale[rows] * edges.values() * scale[columns], edges.shape,
    ).coalesce()
    return ((1 - mix) * adjacency + mix * normalized).coalesce()


def smooth_predictions(logits, adjacency, train_index, train_labels, strength):
    """Propagate predictions while fixing only the known training labels."""
    probabilities = logits.softmax(1)
    scores = probabilities.clone()
    known = F.one_hot(train_labels, num_classes=logits.shape[1]).float()
    scores[train_index] = known
    row_sums = torch.sparse.sum(adjacency, dim=1).to_dense()
    transition = torch.sparse_coo_tensor(
        adjacency.indices(), adjacency.values() / row_sums[adjacency.indices()[0]],
        adjacency.shape, is_coalesced=True,
    )
    for _ in range(12):
        scores = (1 - strength) * probabilities + strength * torch.sparse.mm(transition, scores)
        scores[train_index] = known
    return scores


class Method_GCN(method):
    feature_neighbors = 0
    feature_mix = 0.0
    smoothing = 0.0
    device = "cpu"

    def run(self):
        graph = self.data["graph"]
        utility = graph["utility"]
        split = self.data["train_test_val"]
        features = graph["X"].to(self.device)
        adjacency = utility["A"].to(self.device)
        labels = graph["y"].to(self.device)
        train_index = split["idx_train"].to(self.device)
        test_index = split["idx_test"].to(self.device)
        train_labels = labels[train_index]
        preaggregated = self.feature_neighbors > 0
        if preaggregated:
            features = features.to_dense()
            adjacency = add_feature_edges(features, adjacency, self.feature_neighbors, self.feature_mix)
            features = features / features.sum(1, keepdim=True).clamp_min(1e-12)
            features = torch.sparse.mm(adjacency, features)

        torch.manual_seed(self.seed)
        model = GCN(
            features.shape[1], self.hidden_dim, len(utility["class_names"]),
            self.num_layers, self.dropout,
        ).to(self.device)
        if preaggregated:
            optimizer = torch.optim.Adam(
                [{"params": model.hidden.parameters(), "weight_decay": self.weight_decay},
                 {"params": model.classifier.parameters()}], lr=self.learning_rate,
            )
        else:
            optimizer = torch.optim.Adam(
                model.parameters(), lr=self.learning_rate, weight_decay=self.weight_decay,
            )
        self.history = {"train_loss": [], "train_acc": []}
        model.train()
        for epoch in range(1, self.max_epoch + 1):
            optimizer.zero_grad()
            train_logits = model(features, adjacency, preaggregated)[train_index]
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
            logits = model(features, adjacency, preaggregated)
            if self.smoothing:
                logits = smooth_predictions(logits, adjacency, train_index, train_labels, self.smoothing)
            predicted = logits[test_index].argmax(1)
        return {
            "pred_y": predicted.cpu().numpy(),
            "true_y": labels[test_index].cpu().numpy(),
            "train_node_ids": utility["node_ids"][split["idx_train"].numpy()],
            "test_node_ids": utility["node_ids"][split["idx_test"].numpy()],
            "class_names": utility["class_names"],
        }
