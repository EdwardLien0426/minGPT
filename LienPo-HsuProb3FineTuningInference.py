import torch
import torch.nn.functional as F
from mingpt.model import GPT, GPTConfig

MODEL_PARAM_FILE = "myFineTuningModel.pt"
TEST_INPUT_FILE = "birth_test_inputs.tsv"

BLOCK_SIZE = 128
N_LAYER = 4
N_HEAD = 8
N_EMBD = 256
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# -----------------------------
# Byte-level tokenizer
# -----------------------------
def encode(s):
    return torch.tensor(list(s.encode("utf-8")), dtype=torch.long)

def decode(t):
    return bytes(t.tolist()).decode("utf-8", errors="ignore")


# -----------------------------
# Greedy generation
# -----------------------------
@torch.no_grad()
def generate(model, idx, max_new_tokens=40):
    model.eval()
    for _ in range(max_new_tokens):
        idx_cond = idx[:, -BLOCK_SIZE:]
        logits, _ = model(idx_cond)
        logits = logits[:, -1, :]
        idx_next = torch.argmax(logits, dim=-1, keepdim=True)
        idx = torch.cat([idx, idx_next], dim=1)
    return idx


# -----------------------------
# Main
# -----------------------------
def main():
    print(f"Using device: {DEVICE}")

    config = GPTConfig(
        vocab_size=256,
        block_size=BLOCK_SIZE,
        n_layer=N_LAYER,
        n_head=N_HEAD,
        n_embd=N_EMBD
    )

    model = GPT(config)
    model.load_state_dict(torch.load(MODEL_PARAM_FILE, map_location=DEVICE))
    model.to(DEVICE)
    print("Fine-tuned model loaded.")

    with open(TEST_INPUT_FILE, "r", encoding="utf-8") as f:
        questions = [line.strip() for line in f if line.strip()]

    print("\n--- Fine-tuned Inference Results ---")

    for q in questions[:10]:

        # Use the SAME prompt format as fine-tuning
        prompt = f"Where was {q.split('Where was ')[-1]} "  # or simply: f"{q} "

        x = encode(prompt).unsqueeze(0).to(DEVICE)
        y = generate(model, x, max_new_tokens=60)

        # Only decode NEW tokens (not the prompt)
        generated = y[0][x.size(1):]
        ans = decode(generated).strip()

        print(f"Q: {q}")
        print(f"A: {ans}")
        print("-" * 30)


if __name__ == "__main__":
    main()
