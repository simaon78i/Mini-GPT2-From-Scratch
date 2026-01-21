import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import torch.nn.functional as F
from tqdm import tqdm
import matplotlib.pyplot as plt

# --- Data Handling ---
class ShakespeareDataset(Dataset):
    def __init__(self, data, block_size):
        self.data = data
        self.block_size = block_size

    def __len__(self):
        return len(self.data) - self.block_size

    def __getitem__(self, idx):
        x = self.data[idx:idx + self.block_size]
        y = self.data[idx + 1:idx + self.block_size + 1]
        return x, y

class DataHandler:
    def __init__(self, train_path, test_path, block_size):
        with open(train_path, 'r', encoding='utf-8') as f:
            train_text = f.read()
        with open(test_path, 'r', encoding='utf-8') as f:
            test_text = f.read()

        all_text = train_text + test_text
        self.chars = sorted(list(set(all_text)))
        self.vocab_size = len(self.chars)
        self.stoi = {ch: i for i, ch in enumerate(self.chars)}
        self.itos = {i: ch for i, ch in enumerate(self.chars)}

        self.train_data = torch.tensor([self.stoi[c] for c in train_text], dtype=torch.long)
        self.test_data = torch.tensor([self.stoi[c] for c in test_text], dtype=torch.long)
        self.block_size = block_size

    def get_vocab_size(self):
        return self.vocab_size

    def get_dataset(self, split):
        data = self.train_data if split == 'train' else self.test_data
        return ShakespeareDataset(data, self.block_size)

    def decode(self, indices):
        return ''.join([self.itos[i] for i in indices])

# --- Model Components ---
class CausalSelfAttention(nn.Module):
    def __init__(self, n_embd, n_head, block_size):
        super().__init__()
        self.n_head = n_head
        self.key = nn.Linear(n_embd, n_embd)
        self.query = nn.Linear(n_embd, n_embd)
        self.value = nn.Linear(n_embd, n_embd)
        self.proj = nn.Linear(n_embd, n_embd)
        self.register_buffer("mask", torch.tril(torch.ones(block_size, block_size)).view(1, 1, block_size, block_size))

    def forward(self, x):
        B, T, C = x.size()
        k = self.key(x).view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        q = self.query(x).view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        v = self.value(x).view(B, T, self.n_head, C // self.n_head).transpose(1, 2)

        att = (q @ k.transpose(-2, -1)) * (1.0 / (k.size(-1)**0.5))
        att = att.masked_fill(self.mask[:, :, :T, :T] == 0, float('-inf'))
        att = F.softmax(att, dim=-1)
        y = att @ v
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.proj(y)

class Block(nn.Module):
    def __init__(self, n_embd, n_head, block_size):
        super().__init__()
        self.ln1 = nn.LayerNorm(n_embd)
        self.attn = CausalSelfAttention(n_embd, n_head, block_size)
        self.ln2 = nn.LayerNorm(n_embd)
        self.mlp = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd),
            nn.GELU(),
            nn.Linear(4 * n_embd, n_embd),
        )

    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        x = x + self.mlp(self.ln2(x))
        return x

class GPT(nn.Module):
    def __init__(self, n_layer, n_head, n_embd, vocab_size, block_size):
        super().__init__()
        self.token_embedding = nn.Embedding(vocab_size, n_embd)
        self.position_embedding = nn.Embedding(block_size, n_embd)
        self.blocks = nn.Sequential(*[Block(n_embd, n_head, block_size) for _ in range(n_layer)])
        self.ln_f = nn.LayerNorm(n_embd)
        self.head = nn.Linear(n_embd, vocab_size)
        self.block_size = block_size

    def forward(self, idx):
        B, T = idx.size()
        pos = torch.arange(0, T, dtype=torch.long, device=idx.device).unsqueeze(0)
        tok_emb = self.token_embedding(idx)
        pos_emb = self.position_embedding(pos)
        x = tok_emb + pos_emb
        x = self.blocks(x)
        x = self.ln_f(x)
        return self.head(x)

# --- Generation Functions ---
def generate(model, start_str, data_handler, max_new_tokens, top_k=None):
    model.eval()
    device = next(model.parameters()).device
    idx = torch.tensor([data_handler.stoi[c] for c in start_str], dtype=torch.long, device=device).unsqueeze(0)
    
    for _ in range(max_new_tokens):
        idx_cond = idx[:, -model.block_size:]
        logits = model(idx_cond)
        logits = logits[:, -1, :]
        
        if top_k is not None:
            v, _ = torch.topk(logits, top_k)
            logits[logits < v[:, [-1]]] = -float('Inf')
        
        probs = F.softmax(logits, dim=-1)
        idx_next = torch.multinomial(probs, num_samples=1)
        idx = torch.cat((idx, idx_next), dim=1)
    
    return data_handler.decode(idx[0].tolist())

# --- Training and Plotting ---
def train_model(train_path, test_path, epochs=10):
    block_size = 32
    data_handler = DataHandler(train_path, test_path, block_size)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    model = GPT(n_layer=4, n_head=4, n_embd=64, vocab_size=data_handler.get_vocab_size(), block_size=block_size)
    model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.CrossEntropyLoss()
    
    train_loader = DataLoader(data_handler.get_dataset('train'), batch_size=64, shuffle=True)
    test_loader = DataLoader(data_handler.get_dataset('test'), batch_size=64)
    
    train_losses = []
    test_losses = []

    print(f"Training on {device}...")
    for ep in range(epochs):
        model.train()
        total_loss = 0
        for x, y in tqdm(train_loader, desc=f"Epoch {ep+1}/{epochs}"):
            x, y = x.to(device), y.to(device)
            logits = model(x)
            loss = criterion(logits.view(-1, logits.size(-1)), y.view(-1))
            
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        
        avg_train_loss = total_loss / len(train_loader)
        train_losses.append(avg_train_loss)
        
        # Validation
        model.eval()
        total_test_loss = 0
        with torch.no_grad():
            for x, y in test_loader:
                x, y = x.to(device), y.to(device)
                logits = model(x)
                loss = criterion(logits.view(-1, logits.size(-1)), y.view(-1))
                total_test_loss += loss.item()
        
        avg_test_loss = total_test_loss / len(test_loader)
        test_losses.append(avg_test_loss)
        print(f"Train Loss: {avg_train_loss:.4f}, Test Loss: {avg_test_loss:.4f}")

    # --- Plotting ---
    plt.figure(figsize=(10, 6))
    plt.plot(range(1, epochs + 1), train_losses, label='Train Loss', marker='o')
    plt.plot(range(1, epochs + 1), test_losses, label='Test Loss', marker='s')
    plt.title('Transformer Training and Validation Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Cross Entropy Loss')
    plt.legend()
    plt.grid(True)
    plt.savefig('transformer_loss_plot.png')
    print("Graph saved as transformer_loss_plot.png")

    # --- Sample Generation ---
    print("\nGenerating text WITHOUT Top-k:")
    print(generate(model, "the ", data_handler, 100))
    
    print("\nGenerating text WITH Top-k (k=5):")
    print(generate(model, "the ", data_handler, 100, top_k=5))

if __name__ == "__main__":
    torch.manual_seed(42)
    
    # Using the full paths that worked for you before
    train_file = r"c:\Users\simao\OneDrive\Documents\תואר ראשון\לימודים\forth year\סמסטר א\iml\iml ex5\ex5_2026-fixed import\train_shakespeare.txt"
    test_file = r"c:\Users\simao\OneDrive\Documents\תואר ראשון\לימודים\forth year\סמסטר א\iml\iml ex5\ex5_2026-fixed import\test_shakespeare.txt"
    
    try:
        # Start training
        train_model(train_file, test_file, epochs=10)
    except FileNotFoundError:
        print("Error: Could not find Shakespeare text files. Please check the paths.")