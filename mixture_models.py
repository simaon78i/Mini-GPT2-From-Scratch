import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
from dataset import EuropeDataset

def normalize_tensor(tensor, d):
    mean = torch.mean(tensor, dim=d, keepdim=True)
    std = torch.std(tensor, dim=d, keepdim=True)
    normalized = (tensor - mean) / std
    return normalized

class GMM(nn.Module):
    def __init__(self, n_components):
        super().__init__()        
        self.n_components = n_components
        self.weights = nn.Parameter(torch.randn(n_components))
        self.means = nn.Parameter(torch.randn(n_components, 2))
        self.log_variances = nn.Parameter(torch.zeros(n_components, 2))

    def forward(self, X):
        log_pi = torch.nn.functional.log_softmax(self.weights, dim=0)
        x = X.unsqueeze(1)
        means = self.means.unsqueeze(0)
        log_vars = self.log_variances.unsqueeze(0)
        log_2pi = torch.log(torch.tensor(2.0 * np.pi))
        diff_sq_scaled = (x - means)**2 / torch.exp(log_vars)
        log_prob_x_given_k = -0.5 * (log_2pi + log_vars + diff_sq_scaled).sum(dim=2)
        total_term = log_pi + log_prob_x_given_k
        return torch.logsumexp(total_term, dim=1)

    def loss_function(self, log_likelihood):
        return -torch.mean(log_likelihood)

    def sample(self, n_samples):
        probs = torch.softmax(self.weights, dim=0)
        comp_indices = torch.multinomial(probs, n_samples, replacement=True)
        z = torch.randn(n_samples, 2)
        samples = self.means[comp_indices] + z * torch.exp(0.5 * self.log_variances[comp_indices])
        return samples
    
    def conditional_sample(self, n_samples, label):
        z = torch.randn(n_samples, 2)
        return self.means[label] + z * torch.exp(0.5 * self.log_variances[label])

class UMM(nn.Module):
    def __init__(self, n_components):
        super().__init__()        
        self.n_components = n_components
        self.weights = nn.Parameter(torch.randn(n_components))
        self.centers = nn.Parameter(torch.randn(n_components, 2))
        self.log_sizes = nn.Parameter(torch.log(torch.ones(n_components, 2) + torch.rand(n_components, 2)*0.2))

    def forward(self, X):
        N = X.shape[0]
        log_pi = torch.nn.functional.log_softmax(self.weights, dim=0)
        x = X.unsqueeze(1)
        c = self.centers.unsqueeze(0)
        s = torch.exp(self.log_sizes).unsqueeze(0)
        in_bounds = ((x >= c - s/2) & (x <= c + s/2)).all(dim=2)
        log_prob_uniform = -self.log_sizes.sum(dim=1).unsqueeze(0).expand(N, self.n_components)
        log_prob_x_given_k = torch.where(in_bounds, log_prob_uniform, torch.tensor(-1e6))
        return torch.logsumexp(log_pi + log_prob_x_given_k, dim=1)

    def loss_function(self, log_likelihood):
        return -torch.mean(log_likelihood)

    def sample(self, n_samples):
        probs = torch.softmax(self.weights, dim=0)
        comp_indices = torch.multinomial(probs, n_samples, replacement=True)
        u = torch.rand(n_samples, 2) - 0.5
        return self.centers[comp_indices] + u * torch.exp(self.log_sizes[comp_indices])

    def conditional_sample(self, n_samples, label):
        u = torch.rand(n_samples, 2) - 0.5
        return self.centers[label] + u * torch.exp(self.log_sizes[label])

if __name__ == "__main__":
    torch.manual_seed(42)
    
    # Using absolute paths to ensure the CSV files are found
    # Make sure these paths match the location of your files!
    train_path = r"c:\Users\simao\OneDrive\Documents\תואר ראשון\לימודים\forth year\סמסטר א\iml\iml ex5\ex5_2026-fixed import\train.csv"
    test_path = r"c:\Users\simao\OneDrive\Documents\תואר ראשון\לימודים\forth year\סמסטר א\iml\iml ex5\ex5_2026-fixed import\test.csv"

    # Load datasets
    train_dataset = EuropeDataset(train_path)
    # The normalization logic stays the same
    train_dataset.features = normalize_tensor(train_dataset.features, d=0)
    train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=4096, shuffle=True)

    # 1. Train GMM
    print("Training GMM...")
    gmm = GMM(n_components=10)
    optimizer = torch.optim.Adam(gmm.parameters(), lr=0.01)
    for epoch in range(50):
        for batch in train_loader:
            optimizer.zero_grad()
            log_lik = gmm(batch[0])
            loss = gmm.loss_function(log_lik)
            loss.backward()
            optimizer.step()

    # Create and Save GMM Plot
    plt.figure(figsize=(8, 6))
    samples = gmm.sample(1000).detach().numpy()
    plt.scatter(samples[:, 0], samples[:, 1], alpha=0.5, s=10)
    plt.title("GMM Samples (10 components)")
    plt.savefig("gmm_scatter.png")
    print("Saved gmm_scatter.png")

    # 2. Train UMM
    print("Training UMM...")
    umm = UMM(n_components=10)
    optimizer = torch.optim.Adam(umm.parameters(), lr=0.001)
    for epoch in range(50):
        for batch in train_loader:
            optimizer.zero_grad()
            log_lik = umm(batch[0])
            loss = umm.loss_function(log_lik)
            loss.backward()
            optimizer.step()

    # Create and Save UMM Plot
    plt.figure(figsize=(8, 6))
    samples = umm.sample(1000).detach().numpy()
    plt.scatter(samples[:, 0], samples[:, 1], color='orange', alpha=0.5, s=10)
    plt.title("UMM Samples (10 components)")
    plt.savefig("umm_scatter.png")
    print("Saved umm_scatter.png")
    
    plt.show() # Optional: pops up the windows