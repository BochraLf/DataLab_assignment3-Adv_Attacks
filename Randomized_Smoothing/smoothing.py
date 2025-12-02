import torch
import torch.nn.functional as F
import math
from math import comb
from scipy.stats import beta
from scipy.special import erfinv

class Smooth:
    """
    Randomized smoothing wrapper.
    
    Stores sigma, alpha, device.
    Provides:
        - predict()
        - certify()
    """

    def __init__(self, sigma, alpha=0.001, device="cpu"):
        self.sigma = sigma
        self.alpha = alpha
        self.device = device    

    # Internal
    @torch.no_grad()
    def _sample_under_noise(self, model, x, n):
        """
        Run the classifier on n noisy copies of x and return class counts.
        """
        model.eval()
        x = x.to(self.device)

        # Infer num_classes
        num_classes = model(x).shape[-1]
        counts = torch.zeros(num_classes, device=self.device, dtype=torch.long)

        for _ in range(n):
            noise = self.sigma * torch.randn_like(x)
            xn = (x + noise).clamp(0, 1)

            logits = model(xn)
            pred = torch.argmax(logits, dim=1).item()
            counts[pred] += 1

        return counts

    # Internal
    def _binom_p_value(self, k, n, p=0.5):
        """
        Compute one-sided binomial p-value P(X >= k).
        """
        pv = 0.0
        for i in range(k, n + 1):
            pv += comb(n, i) * (p ** i) * ((1 - p) ** (n - i))
        return pv

    # Internal
    def _lower_confidence_bound(self, k, n, alpha):
        """
        Clopper–Pearson lower confidence bound.
        """
        if k == 0:
            return 0.0
        return beta.ppf(alpha, k, n - k + 1)
    
    @torch.no_grad()
    def predict(self, model, x, n):
        """
        Randomized smoothing prediction.
        """
        counts = self._sample_under_noise(model, x, n)

        # top two classes
        cA = torch.argmax(counts).item()
        tmp = counts.clone()
        tmp[cA] = -1
        cB = torch.argmax(tmp).item()

        nA = counts[cA].item()
        nB = counts[cB].item()

        # Binomial test
        p_value = self._binom_p_value(nA, nA + nB)

        if p_value <= self.alpha:
            return cA
        else:
            return "ABSTAIN"

    @torch.no_grad()
    def certify(self, model, x, n0, n):
        """
        Compute certified L2 radius.
        """
        # Step 1 — select class
        counts0 = self._sample_under_noise(model, x, n0)
        cA = torch.argmax(counts0).item()

        # Step 2 — estimate confidence
        counts = self._sample_under_noise(model, x, n)
        k = counts[cA].item()

        pA = self._lower_confidence_bound(k, n, 1 - self.alpha)

        if pA <= 0.5:
            return "ABSTAIN"

        # Certified radius
        radius = self.sigma * math.sqrt(2) * erfinv(2 * pA - 1)

        return cA, radius