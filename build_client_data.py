"""Build per-client MyDataset pickles from processed Train/Test dicts."""
import argparse
import pickle
from pathlib import Path

import torch

from config import ALL_SUBJECTS, INPUT_MODES, PROCESSED_DIR
from model import MyDataset


def records_to_client_datasets(records, label_key, subjects=ALL_SUBJECTS):
    """Convert record dict to list of 15 MyDataset objects indexed by client id."""
    client_inputs = [[] for _ in subjects]
    client_labels = [[] for _ in subjects]

    subject_to_client = {subject: idx for idx, subject in enumerate(subjects)}

    for record in records.values():
        subject = record["subject"]
        if subject not in subject_to_client:
            continue
        client_idx = subject_to_client[subject]
        label = record[label_key]
        for sample in record["samples"]:
            tensor = torch.tensor(sample, dtype=torch.float64)
            client_inputs[client_idx].append(tensor)
            client_labels[client_idx].append(label)

    datasets = []
    for inputs, labels in zip(client_inputs, client_labels):
        if not inputs:
            datasets.append(MyDataset([], []))
        else:
            datasets.append(MyDataset(inputs, labels))
    return datasets


def build_for_mode(mode, processed_dir=PROCESSED_DIR, output_dir=None):
    processed_dir = Path(processed_dir)
    output_dir = Path(output_dir or processed_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    train_path = processed_dir / f"Train_{mode}.pkl"
    test_path = processed_dir / f"Test_{mode}.pkl"
    if not train_path.exists() or not test_path.exists():
        raise FileNotFoundError(f"Processed files missing for mode {mode}. Run data_processing.py first.")

    with open(train_path, "rb") as f:
        train_records = pickle.load(f)
    with open(test_path, "rb") as f:
        test_records = pickle.load(f)

    for task, label_key in [("multiclass", "multiclass_label"), ("binary", "binary_label")]:
        train_clients = records_to_client_datasets(train_records, label_key)
        test_clients = records_to_client_datasets(test_records, label_key)

        # Flatten all client test samples into one evaluation dataset
        test_inputs, test_labels = [], []
        for ds in test_clients:
            test_inputs.extend(ds.inputs)
            test_labels.extend(ds.labels)
        test_dataset = MyDataset(test_inputs, test_labels)

        out_train = output_dir / f"Train_data_{task}_{mode}.pkl"
        out_test = output_dir / f"Test_data_{task}_{mode}.pkl"
        with open(out_train, "wb") as f:
            pickle.dump(train_clients, f)
        with open(out_test, "wb") as f:
            pickle.dump(test_dataset, f)

        sizes = [len(ds) for ds in train_clients]
        print(
            f"[{task}/{mode}] clients={len(train_clients)} "
            f"samples/client(min/max)={min(sizes) if sizes else 0}/{max(sizes) if sizes else 0} "
            f"test={len(test_dataset)}"
        )


def main():
    parser = argparse.ArgumentParser(description="Build FL client datasets")
    parser.add_argument("--mode", choices=INPUT_MODES + ["all"], default="all")
    parser.add_argument("--processed-dir", default=str(PROCESSED_DIR))
    args = parser.parse_args()

    modes = INPUT_MODES if args.mode == "all" else [args.mode]
    for mode in modes:
        build_for_mode(mode, args.processed_dir)


if __name__ == "__main__":
    main()
