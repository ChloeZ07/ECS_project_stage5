"""Load the Stage 5 citation graphs and sample the required class-balanced splits."""

from contextlib import contextmanager
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import scipy.sparse as sp
import torch

from local_code.base_class.dataset import dataset


# Test nodes per class, as specified in stage_5_data/ReadMe.pdf.
TEST_PER_CLASS = {"cora": 150, "citeseer": 200, "pubmed": 200}
TRAIN_PER_CLASS = 20


class Dataset_Loader(dataset):
    def __init__(self, dName, dDescription="", *, seed=2):
        super().__init__(dName, dDescription)
        self.seed = seed

    @contextmanager
    def open_graph(self):
        """Accept the extracted stage_5_data folder or the original course ZIP."""
        source = Path(self.dataset_source_folder_path)
        name = self.dataset_name
        if source.is_file():
            with (
                ZipFile(source) as archive,
                archive.open(f"stage_5_data/{name}/node") as nodes,
                archive.open(f"stage_5_data/{name}/link") as links,
            ):
                yield nodes, links
        else:
            with (
                (source / name / "node").open("rb") as nodes,
                (source / name / "link").open("rb") as links,
            ):
                yield nodes, links

    def split_nodes(self, labels, class_names):
        rng = np.random.default_rng(self.seed)
        test_per_class = TEST_PER_CLASS[self.dataset_name]
        train, test = [], []
        for class_id, class_name in enumerate(class_names):
            candidates = np.flatnonzero(labels == class_id)
            if len(candidates) < TRAIN_PER_CLASS + test_per_class:
                raise ValueError(f"{self.dataset_name}: too few nodes for class {class_name}")
            sampled = rng.permutation(candidates)
            train.extend(sampled[:TRAIN_PER_CLASS])
            test.extend(sampled[TRAIN_PER_CLASS:TRAIN_PER_CLASS + test_per_class])
        return {
            "idx_train": torch.tensor(train, dtype=torch.long),
            "idx_test": torch.tensor(test, dtype=torch.long),
        }

    def load(self):
        node_ids, features, labels = [], [], []
        with self.open_graph() as (nodes, links):
            for line in nodes:
                if not line.strip():
                    continue
                node_id, rest = line.split(maxsplit=1)
                feature_values, label = rest.rsplit(maxsplit=1)
                node_ids.append(int(node_id))
                features.append(np.fromstring(feature_values, sep=" ", dtype=np.float32))
                labels.append(label.decode("utf-8"))
            edges = np.loadtxt(links, dtype=np.int64, ndmin=2)

        class_names, label_ids = np.unique(labels, return_inverse=True)
        splits = self.split_nodes(label_ids, class_names)
        adjacency = normalized_adjacency(node_ids, edges)
        feature_matrix = torch.from_numpy(np.stack(features)).to_sparse().coalesce()
        return {
            "graph": {
                "X": feature_matrix,
                "y": torch.from_numpy(label_ids).long(),
                "utility": {
                    "A": adjacency,
                    "node_ids": np.asarray(node_ids),
                    "class_names": class_names.tolist(),
                },
            },
            "train_test_val": splits,
        }


def normalized_adjacency(node_ids, edges):
    """Build D^(-1/2) (A + I) D^(-1/2) with undirected citation edges."""
    node_index = {node_id: i for i, node_id in enumerate(node_ids)}
    rows = [node_index[node_id] for node_id in edges[:, 0]]
    columns = [node_index[node_id] for node_id in edges[:, 1]]
    n_nodes = len(node_ids)
    weights = np.ones(len(edges), dtype=np.float32)
    adjacency = sp.csr_matrix((weights, (rows, columns)), shape=(n_nodes, n_nodes))
    adjacency.data.fill(1)
    adjacency = adjacency.maximum(adjacency.T) + sp.eye(n_nodes, dtype=np.float32)
    degrees = np.asarray(adjacency.sum(axis=1)).ravel()
    scale = sp.diags(1.0 / np.sqrt(degrees))
    normalized = (scale @ adjacency @ scale).tocoo()
    indices = torch.from_numpy(np.stack((normalized.row, normalized.col))).long()
    values = torch.from_numpy(normalized.data)
    return torch.sparse_coo_tensor(indices, values, normalized.shape).coalesce()
