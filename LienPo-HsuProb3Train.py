import torch
from torch.utils.data import Dataset, DataLoader
from mingpt.model import GPT, GPTConfig
import os

# ============================================================
# Configuration (Fixed, No Command Line Arguments)
# ============================================================

INPUT_TEXT_FILE = "wiki.txt"
OUTPUT_MODEL_FILE = "myModelParams_debug.pt"

BLOCK_SIZE = 128        # context length
BATCH_SIZE = 64
EPOCHS = 20
LEARNING_RATE = 3e-4

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# ============================================================
# Character-level Dataset
# ============================================================

class CharDataset(Dataset):
    """
    Character-level language modeling dataset.
    Given a long text, the task is to predict the next character.
    """

    def __init__(self, text, block_size):
        self.block_size = block_size

        # Build vocabulary
        chars = sorted(list(set(text)))
        self.vocab_size = len(chars)

        self.stoi = {ch: i for i, ch in enumerate(chars)}
        self.itos = {i: ch for i, ch in enumerate(chars)}

        # Encode entire text as integers
        self.data = torch.tensor([self.stoi[c] for c in text], dtype=torch.long)

    def __len__(self):
        return len(self.data) - self.block_size

    def __getitem__(self, idx):
        """
        x: input sequence
        y: target sequence (shifted by one character)
        """
        x = self.data[idx : idx + self.block_size]
        y = self.data[idx + 1 : idx + self.block_size + 1]
        return x, y


# ============================================================
# Main Training Procedure
# ============================================================

def main():

    # --------------------------------------------------------
    # 1. Read input text
    # --------------------------------------------------------
    if not os.path.exists(INPUT_TEXT_FILE):
        raise FileNotFoundError(f"{INPUT_TEXT_FILE} not found.")

    with open(INPUT_TEXT_FILE, "r", encoding="utf-8") as f:
        text = f.read()

    print("Input text loaded.")
    print(f"Total characters: {len(text)}")

    # --------------------------------------------------------
    # 2. Build dataset and dataloader
    # --------------------------------------------------------
    dataset = CharDataset(text, BLOCK_SIZE)
    dataloader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=True
    )

    print(f"Vocabulary size: {dataset.vocab_size}")
    print("Dataset and DataLoader ready.")

    # --------------------------------------------------------
    # 3. Initialize GPT model
    # --------------------------------------------------------
    config = GPTConfig(
        vocab_size=dataset.vocab_size,
        block_size=BLOCK_SIZE,
        n_layer=4,
        n_head=4,
        n_embd=128
    )

    model = GPT(config)
    model.to(DEVICE)

    print("GPT model initialized.")
    print(f"Using device: {DEVICE}")

    # --------------------------------------------------------
    # 4. Optimizer
    # --------------------------------------------------------
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE
    )

    # --------------------------------------------------------
    # 5. Training loop
    # --------------------------------------------------------
    model.train()

    for epoch in range(EPOCHS):
        total_loss = 0.0

        for x, y in dataloader:
            x = x.to(DEVICE)
            y = y.to(DEVICE)

            # Forward pass
            logits, loss = model(x, y)

            # Backpropagation
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        avg_loss = total_loss / len(dataloader)
        print(f"Epoch [{epoch + 1}/{EPOCHS}] - Average Loss: {avg_loss:.4f}")

    # --------------------------------------------------------
    # 6. Save trained model parameters
    # --------------------------------------------------------
    torch.save(model.state_dict(), OUTPUT_MODEL_FILE)
    print(f"Model parameters saved to {OUTPUT_MODEL_FILE}")


# ============================================================
# Entry Point
# ============================================================

if __name__ == "__main__":
    main()
