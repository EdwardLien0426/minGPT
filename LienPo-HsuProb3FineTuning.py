import os
import torch
from torch.utils.data import Dataset

from mingpt.model import GPT, GPTConfig
from mingpt.trainer import Trainer, TrainerConfig


# --------------------------------------------------
# Step 1. Build vocab EXACTLY like pretraining
# --------------------------------------------------
def build_byte_vocab():
    stoi = {chr(i): i for i in range(256)}
    itos = {i: chr(i) for i in range(256)}
    return stoi, itos


# --------------------------------------------------
# Step 2. Fine-tuning Dataset (birth places)
# --------------------------------------------------
class BirthPlaceDataset(Dataset):
    def __init__(self, tsv_path, stoi, block_size):
        self.stoi = stoi
        self.block_size = block_size
        self.data = []

        with open(tsv_path, "r", encoding="utf-8") as f:
            for line in f:
                if "\t" not in line:
                    continue
                name, place = line.strip().split("\t")

                prompt = f"Where was {name} born? "
                full = prompt + place

                self.data.append((prompt, full))

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        prompt, full = self.data[idx]

        # 1.bytes
        full_bytes = full.encode("utf-8", errors="replace")  # bytes: e.g. b'Where was ...'
        ids = list(full_bytes)  # [87, 104, 101, ...]

        ids = ids[: self.block_size + 1]

        x = torch.zeros(self.block_size, dtype=torch.long)
        y = torch.full((self.block_size,), -1, dtype=torch.long)

        if len(ids) < 2:
            return x, y

        seq_len = len(ids) - 1
        x[:seq_len] = torch.tensor(ids[:-1], dtype=torch.long)
        y[:seq_len] = torch.tensor(ids[1:], dtype=torch.long)

        # 2. prompt byte
        prompt_bytes = prompt.encode("utf-8", errors="replace")
        prompt_len = min(len(prompt_bytes), seq_len)

        # 3. mask prompt
        y[:prompt_len] = -1

        if torch.any(y >= 256):
            print("🔥 FOUND y >= 256")
            print("y max:", y.max().item())
            raise RuntimeError("Invalid label >= vocab_size")

        if torch.any((y < -1)):
            print("🔥 FOUND y < -1")
            print("y min:", y.min().item())
            raise RuntimeError("Invalid label < -1")

        return x, y


# --------------------------------------------------
# Step 3. Main Fine-tuning Logic
# --------------------------------------------------
def main():
    print(">>> ENTER main()")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    # Paths
    wiki_path = "wiki.txt"
    train_tsv = "birth_places_train.tsv"
    pretrained_path = "vanilla.pretrain.params"

    if not os.path.exists(wiki_path):
        print("ERROR: wiki.txt not found.")
        return
    if not os.path.exists(train_tsv):
        print("ERROR: birth_places_train.tsv not found.")
        return
    if not os.path.exists(pretrained_path):
        print("ERROR: vanilla.pretrain.params not found.")
        return

    # Build vocab
    stoi, itos = build_byte_vocab()
    print(f"Vocab size: {len(stoi)}")  # 256

    # Dataset
    block_size = 128
    dataset = BirthPlaceDataset(train_tsv, stoi, block_size)
    # after dataset creation
    print(">>> Dataset size:", len(dataset))
    # Model (must match pretrain exactly)
    model = GPT(
        GPTConfig(
            vocab_size=256,
            block_size=block_size,
            n_layer=4,
            n_head=8,
            n_embd=256,
        )
    )

    print("Loading pretrained parameters...")
    model.load_state_dict(torch.load(pretrained_path, map_location=device))
    model.to(device)
    print("Pretrained model loaded.")

    # Trainer config
    tconf = TrainerConfig(
        max_epochs=20,
        batch_size=64,
        learning_rate=3e-4,
        lr_decay=True,
        warmup_tokens=512 * 20,
        final_tokens=len(dataset) * block_size * 20,
        num_workers=0,   # Windows
    )

    trainer = Trainer(model, dataset, None, tconf)

    print(">>> BEFORE trainer.train()")
    trainer.train()
    print(">>> AFTER trainer.train()")

    # Save
    print(">>> SAVING MODEL")
    torch.save(model.state_dict(), "myFineTuningModel.pt")
    print(">>> MODEL SAVED")


if __name__ == "__main__":
    main()
