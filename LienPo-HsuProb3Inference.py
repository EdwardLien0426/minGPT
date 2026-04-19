import torch
import torch.nn.functional as F
import os
from mingpt.model import GPT, GPTConfig

# ============================================================
# Configuration (Aligned with 256 vocab size for Pretrained Model)
# ============================================================
MODEL_PARAM_FILE = "vanilla.pretrain.params"
#MODEL_PARAM_FILE = "myFineTuningModel.pt"
INPUT_TEXT_FILE = "wiki.txt"
TEST_INPUT_FILE = "birth_test_inputs.tsv"
OUTPUT_RESULTS_FILE = "myInferenceResults.out"

BLOCK_SIZE = 128
N_LAYER = 4
N_HEAD = 8
N_EMBD = 256
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# ============================================================
# Autoregressive Generation Logic
# ============================================================
@torch.no_grad()
def generate(model, idx, max_new_tokens, temperature=1.0, do_sample=True):
    """
    Manually implemented autoregressive generation to handle different minGPT versions.
    """
    model.eval()
    for _ in range(max_new_tokens):
        # Crop context if it exceeds the block_size supported by the model
        idx_cond = idx if idx.size(1) <= BLOCK_SIZE else idx[:, -BLOCK_SIZE:]

        # Forward pass to get logits
        logits, _ = model(idx_cond)

        # Focus only on the last time step and apply temperature
        logits = logits[:, -1, :] / temperature

        # Convert logits to probabilities
        probs = F.softmax(logits, dim=-1)

        # Sample from the distribution or take the most likely token
        if do_sample:
            idx_next = torch.multinomial(probs, num_samples=1)
        else:
            _, idx_next = torch.topk(probs, k=1, dim=-1)

        # Append predicted token to the sequence
        idx = torch.cat((idx, idx_next), dim=1)

    return idx


# ============================================================
# Tokenizer with Vocabulary Alignment Fix
# ============================================================
def get_tokenizer():
    """
    Reads wiki.txt and handles the Windows/Linux vocabulary offset issue.
    """
    if not os.path.exists(INPUT_TEXT_FILE):
        raise FileNotFoundError(f"Missing {INPUT_TEXT_FILE}. Required for vocab mapping.")

    with open(INPUT_TEXT_FILE, "r", encoding="utf-8") as f:
        text = f.read()

    chars = sorted(list(set(text)))

    # Vocabulary Alignment:
    # If the count is 254, we prepend 2 dummy tokens to shift IDs back to
    # their correct positions (fixing the +2 offset/Caesar cipher effect).
    if len(chars) == 254:
        print("Alignment issue detected. Prepending padding tokens to sync vocabulary...")
        chars = ['<pad1>', '<pad2>'] + chars

        # Ensure vocab size is exactly 256 for the weight matrix compatibility
    while len(chars) < 256:
        chars.append(f'<pad_end_{len(chars)}>')

    stoi = {ch: i for i, ch in enumerate(chars)}
    itos = {i: ch for i, ch in enumerate(chars)}

    print(f"Final Vocab Size: {len(chars)} (Alignment Successful)")
    return stoi, itos, 256


# ============================================================
# Main Execution
# ============================================================
def main():
    print(f"Using Device: {DEVICE}")
    stoi, itos, vocab_size = get_tokenizer()

    def encode(s):
        return torch.tensor([stoi[c] for c in s if c in stoi], dtype=torch.long)

    def decode(t):
        # Filter out <pad> markers for a cleaner output display
        tokens = [itos[int(i)] for i in t if int(i) in itos]
        return "".join([t for t in tokens if not t.startswith('<pad')])

    # Initialize Model Configuration
    config = GPTConfig(
        vocab_size=256,
        block_size=BLOCK_SIZE,
        n_layer=N_LAYER,
        n_head=N_HEAD,
        n_embd=N_EMBD
    )

    model = GPT(config)

    # Load Weights
    print(f"Loading pretrained parameters from {MODEL_PARAM_FILE}...")
    try:
        state_dict = torch.load(MODEL_PARAM_FILE, map_location=DEVICE)
        model.load_state_dict(state_dict)
        model.to(DEVICE)
        print("Model parameters loaded successfully!")
    except Exception as e:
        print(f"Error loading model: {e}")
        return

    # Inference Execution
    if not os.path.exists(TEST_INPUT_FILE):
        print(f"Test file {TEST_INPUT_FILE} not found. Using default prompt.")
        test_prompts = ["Where was Adam Bright born?"]
    else:
        with open(TEST_INPUT_FILE, "r", encoding="utf-8") as f:
            test_prompts = [line.strip() for line in f.readlines() if line.strip()]

    print("\n--- Inference Results (First 10 samples) ---")
    results = []
    for i, prompt in enumerate(test_prompts):
        if i >= 10:
            break

        # encode prompt
        x = encode(prompt).unsqueeze(0).to(DEVICE)

        # generate continuation
        y = generate(model, x, max_new_tokens=60, temperature=0.7)

        prompt_len = x.size(1)
        generated = y[0][prompt_len:]

        # decode only the generated part
        output = decode(generated)

        print(f"Q: {prompt}")
        print(f"A: {output}")
        print("-" * 20)

        results.append(output)

    # Save to file
    with open(OUTPUT_RESULTS_FILE, "w", encoding="utf-8") as f:
        for res in results:
            f.write(res + "\n")
    print(f"Inference results saved to: {OUTPUT_RESULTS_FILE}")


if __name__ == "__main__":
    main()