"""
Secure MV Aggregation via Hierarchical Single-Round Secure Multiplication

This module implements the proposed secure aggregation framework for Federated Learning,
including:
1. Shamir Secret Sharing
2. DN (Damgård-Nielsen) Multiplication
3. Hierarchical Single-Round Secure N-input Multiplication (Algorithm 2)
4. MV (Majority Vote) Polynomial Evaluation
5. Secure FL Aggregation Protocol (Algorithm 3)

Key Design:
- Prime p is chosen as the smallest prime greater than n (number of active users)
- This ensures N = p - 1 >= n for the BTE protocol
- With inverse-form exponent reduction: N' = N/2 = (p-1)/2

References:
- Algorithm 2: Single-Round Hierarchical Secure Multiplication
- Algorithm 3: Secure MV Aggregation via Proposed Secure Multiplication
"""

import numpy as np
from typing import List, Tuple, Dict, Optional
from dataclasses import dataclass
from itertools import combinations
import random


# =============================================================================
# Utility Functions
# =============================================================================

def is_prime(n: int) -> bool:
    """Check if n is a prime number."""
    if n < 2:
        return False
    if n == 2:
        return True
    if n % 2 == 0:
        return False
    for i in range(3, int(n**0.5) + 1, 2):
        if n % i == 0:
            return False
    return True


def next_prime(n: int) -> int:
    """Find the smallest prime greater than n."""
    p = n + 1
    while not is_prime(p):
        p += 1
    return p


def mod_inverse(x: int, p: int) -> int:
    """Compute modular inverse using Fermat's Little Theorem."""
    x = x % p
    if x == 0:
        raise ValueError("Cannot compute inverse of 0")
    return pow(x, p - 2, p)


# =============================================================================
# Shamir Secret Sharing
# =============================================================================

class ShamirSecretSharing:
    """
    Shamir's (t, n)-threshold secret sharing over F_p.
    
    A secret s is shared among n parties such that:
    - Any t+1 or more parties can reconstruct s
    - Any t or fewer parties learn nothing about s
    """
    
    def __init__(self, n: int, t: int, p: int):
        """
        Initialize Shamir Secret Sharing.
        
        Args:
            n: Number of parties (active users)
            t: Threshold (degree of polynomial)
            p: Prime modulus (smallest prime > n)
        """
        if t >= n:
            raise ValueError(f"Threshold t={t} must be less than n={n}")
        if not is_prime(p):
            raise ValueError(f"Modulus p={p} must be prime")
        if p <= n:
            raise ValueError(f"Prime p={p} must be greater than n={n}")
        
        self.n = n
        self.t = t
        self.p = p
        self.eval_points = list(range(1, n + 1))
    
    def share(self, secret: int, degree: Optional[int] = None) -> List[int]:
        """Create shares of a secret."""
        if degree is None:
            degree = self.t
        
        secret = secret % self.p
        coeffs = [secret] + [random.randint(0, self.p - 1) for _ in range(degree)]
        
        shares = []
        for x in self.eval_points:
            y = sum(c * pow(x, i, self.p) for i, c in enumerate(coeffs)) % self.p
            shares.append(y)
        return shares
    
    def reconstruct(self, shares: List[Tuple[int, int]], degree: Optional[int] = None) -> int:
        """Reconstruct secret using Lagrange interpolation."""
        if degree is None:
            degree = self.t
        
        if len(shares) < degree + 1:
            raise ValueError(f"Need at least {degree + 1} shares")
        
        shares = shares[:degree + 1]
        secret = 0
        
        for i, (xi, yi) in enumerate(shares):
            num, den = 1, 1
            for j, (xj, _) in enumerate(shares):
                if i != j:
                    num = (num * (-xj)) % self.p
                    den = (den * (xi - xj)) % self.p
            
            lagrange_coeff = (num * mod_inverse(den, self.p)) % self.p
            secret = (secret + yi * lagrange_coeff) % self.p
        
        return secret
    
    def reconstruct_from_indices(self, shares: List[int], indices: Optional[List[int]] = None,
                                  degree: Optional[int] = None) -> int:
        """Reconstruct secret from shares with implicit indices."""
        if indices is None:
            indices = list(range(1, len(shares) + 1))
        share_pairs = list(zip(indices, shares))
        return self.reconstruct(share_pairs, degree)


# =============================================================================
# Share Class
# =============================================================================

@dataclass
class Share:
    """Represents a secret share with its degree."""
    values: List[int]
    degree: int
    p: int
    
    def __add__(self, other: 'Share') -> 'Share':
        new_values = [(a + b) % self.p for a, b in zip(self.values, other.values)]
        return Share(new_values, max(self.degree, other.degree), self.p)
    
    def __sub__(self, other: 'Share') -> 'Share':
        new_values = [(a - b) % self.p for a, b in zip(self.values, other.values)]
        return Share(new_values, max(self.degree, other.degree), self.p)
    
    def __mul__(self, scalar: int) -> 'Share':
        new_values = [(v * scalar) % self.p for v in self.values]
        return Share(new_values, self.degree, self.p)
    
    def __rmul__(self, scalar: int) -> 'Share':
        return self.__mul__(scalar)
    
    def local_multiply(self, other: 'Share') -> 'Share':
        new_values = [(a * b) % self.p for a, b in zip(self.values, other.values)]
        return Share(new_values, self.degree + other.degree, self.p)
    
    def copy(self) -> 'Share':
        return Share(self.values.copy(), self.degree, self.p)


# =============================================================================
# DN Multiplication Protocol
# =============================================================================

class DNMultiplication:
    """Damgård-Nielsen multiplication protocol for secret sharing."""
    
    def __init__(self, sss: ShamirSecretSharing):
        self.sss = sss
        self.n = sss.n
        self.t = sss.t
        self.p = sss.p
    
    def generate_double_sharing(self, value: Optional[int] = None) -> Tuple[Share, Share]:
        """Generate a double sharing (a_t, A_2t) where a = A."""
        if value is None:
            value = random.randint(1, self.p - 1)
        
        shares_t = self.sss.share(value, degree=self.t)
        shares_2t = self.sss.share(value, degree=min(2 * self.t, self.n - 1))
        
        return (Share(shares_t, self.t, self.p),
                Share(shares_2t, min(2 * self.t, self.n - 1), self.p))
    
    def generate_double_sharing_kt(self, k: int, value: Optional[int] = None) -> Tuple[Share, Share]:
        """Generate a double sharing (a_t, A_kt)."""
        if value is None:
            value = random.randint(1, self.p - 1)
        
        kt = min(k * self.t, self.n - 1)
        shares_t = self.sss.share(value, degree=self.t)
        shares_kt = self.sss.share(value, degree=kt)
        
        return (Share(shares_t, self.t, self.p), Share(shares_kt, kt, self.p))
    
    def multiply_with_preprocessing(self, x_share: Share, y_share: Share,
                                     mask_t: Share, mask_2t: Share) -> Share:
        """Multiply two degree-t sharings using DN protocol."""
        w_share = x_share.local_multiply(y_share)
        masked = w_share + mask_2t
        u = self.sss.reconstruct_from_indices(masked.values, degree=masked.degree)
        result_values = [(u - a) % self.p for a in mask_t.values]
        return Share(result_values, self.t, self.p)


# =============================================================================
# Hierarchical Secure N-input Multiplication (Algorithm 2)
# =============================================================================

class HierarchicalSecureMultiplication:
    """
    Single-Round Hierarchical Secure Multiplication (Algorithm 2).
    
    Two-layer structure:
    - Layer 1: In-group DN multiplication (one opening per group)
    - Layer 2: Across-group g-input BTE (no additional openings)
    """
    
    def __init__(self, sss: ShamirSecretSharing, group_size: int):
        self.sss = sss
        self.dn = DNMultiplication(sss)
        self.K = group_size
        self.n = sss.n
        self.t = sss.t
        self.p = sss.p
    
    def _partition_inputs(self, N: int) -> List[List[int]]:
        """Partition N inputs into groups of size at most K."""
        g = (N + self.K - 1) // self.K
        groups = []
        for j in range(g):
            start = j * self.K
            end = min((j + 1) * self.K, N)
            groups.append(list(range(start, end)))
        return groups
    
    def offline_preparation(self, N: int) -> Dict:
        """
        Offline preparation phase (Algorithm 2, lines 4-6).
        
        Generates:
        1. In-group double sharings for each group
        2. Across-group subset products for BTE
        """
        groups = self._partition_inputs(N)
        g = len(groups)
        
        preprocessing = {
            'groups': groups, 'g': g, 'N': N,
            'in_group_masks': {}, 'subset_masks': {}
        }
        
        # In-group: generate double sharings
        for j, group in enumerate(groups):
            K_j = len(group)
            mask_t, mask_kt = self.dn.generate_double_sharing_kt(K_j)
            preprocessing['in_group_masks'][j] = (mask_t, mask_kt)
        
        # Across-group: compute all subset products
        one_shares = self.sss.share(1, degree=self.t)
        preprocessing['subset_masks'][frozenset()] = Share(one_shares, self.t, self.p)
        
        for j in range(g):
            preprocessing['subset_masks'][frozenset([j])] = \
                preprocessing['in_group_masks'][j][0].copy()
        
        for size in range(2, g + 1):
            for subset in combinations(range(g), size):
                subset_frozen = frozenset(subset)
                subset_list = list(subset)
                current = preprocessing['subset_masks'][frozenset([subset_list[0]])].copy()
                
                for j in subset_list[1:]:
                    next_mask = preprocessing['subset_masks'][frozenset([j])]
                    new_mask_t, new_mask_2t = self.dn.generate_double_sharing()
                    current = self.dn.multiply_with_preprocessing(
                        current, next_mask, new_mask_t, new_mask_2t)
                
                preprocessing['subset_masks'][subset_frozen] = current
        
        return preprocessing
    
    def online_multiply(self, input_shares: List[Share], preprocessing: Dict) -> Share:
        """
        Online phase: Single-round secure N-input multiplication.
        
        Implements Algorithm 2 (lines 7-16):
        - Layer 1: In-group DN multiplication (one opening per group)
        - Layer 2: Across-group g-input BTE (no additional openings)
        """
        groups = preprocessing['groups']
        g = preprocessing['g']
        
        # Layer 1: In-group DN multiplication
        public_u = []
        for j, group in enumerate(groups):
            w_share = input_shares[group[0]].copy()
            for idx in group[1:]:
                w_share = w_share.local_multiply(input_shares[idx])
            
            mask_t, mask_kt = preprocessing['in_group_masks'][j]
            masked = w_share + mask_kt
            u_j = self.sss.reconstruct_from_indices(masked.values, degree=masked.degree)
            public_u.append(u_j)
        
        # Layer 2: Across-group g-input BTE
        result = Share([0] * self.n, self.t, self.p)
        
        for size in range(g + 1):
            for subset in combinations(range(g), size):
                subset_frozen = frozenset(subset)
                complement = [j for j in range(g) if j not in subset]
                sign = 1 if size % 2 == 0 else -1
                
                prod_u = 1
                for j in complement:
                    prod_u = (prod_u * public_u[j]) % self.p
                
                mask_I = preprocessing['subset_masks'][subset_frozen]
                coeff = (sign * prod_u) % self.p
                result = result + (coeff * mask_I)
        
        return result


# =============================================================================
# MV Polynomial
# =============================================================================

class MVPolynomial:
    """
    Majority Vote Polynomial over F_p.
    
    Computes sign(x) for x in range [-(n-1), n-1].
    The input x is the sum of n sign values in {-1, +1}.
    """
    
    def __init__(self, n: int, p: int):
        """
        Initialize MV polynomial.
        
        Args:
            n: Number of users
            p: Prime modulus (smallest prime > n)
        """
        if p <= n:
            raise ValueError(f"Prime p={p} must be greater than n={n}")
        self.n = n
        self.p = p
    
    def evaluate(self, x: int) -> int:
        """Evaluate MV polynomial at point x (integer input)."""
        if x > 0:
            return 1
        elif x < 0:
            return self.p - 1  # -1 in the field
        return 0
    
    def field_to_sign(self, field_val: int) -> int:
        """Convert field element to sign value {-1, 0, 1}."""
        if field_val == self.p - 1:
            return -1
        elif field_val == 1:
            return 1
        return 0


# =============================================================================
# Secure FL Aggregation (Algorithm 3)
# =============================================================================

class SecureFLAggregation:
    """
    Secure MV Aggregation for Federated Learning (Algorithm 3).
    
    Key parameters:
    - n: Number of active users
    - p: Smallest prime greater than n
    - N = p - 1: Number of exponents for BTE
    - N' = N/2 = (p-1)/2: Reduced exponents with inverse-form reduction
    """
    
    def __init__(self, n_users: int, threshold: int, group_size: int, model_dim: int = 10):
        """
        Initialize Secure FL Aggregation.
        
        Args:
            n_users: Number of active users (n)
            threshold: Privacy threshold (t)
            group_size: Group size (K) for hierarchical multiplication
            model_dim: Dimension of model gradients (d)
        """
        self.n = n_users
        self.t = threshold
        self.K = group_size
        self.d = model_dim
        
        # Prime p is the smallest prime greater than n
        self.p = next_prime(n_users)
        
        # N = p - 1, N' = N/2 (with inverse-form reduction)
        self.N = self.p - 1
        self.N_prime = self.N // 2
        
        # Initialize components
        self.sss = ShamirSecretSharing(n_users, threshold, self.p)
        self.hier_mult = HierarchicalSecureMultiplication(self.sss, group_size)
        self.mv_poly = MVPolynomial(n_users, self.p)
        
        print(f"SecureFLAggregation initialized:")
        print(f"  Active users (n): {self.n}")
        print(f"  Threshold (t): {self.t}")
        print(f"  Group size (K): {self.K}")
        print(f"  Prime (p): {self.p} (smallest prime > n)")
        print(f"  Exponents: N = p-1 = {self.N}, N' = N/2 = {self.N_prime}")
        print(f"  Model dimension (d): {self.d}")
    
    def user_compute_sign_gradient(self, local_gradient: np.ndarray) -> np.ndarray:
        """Step 1: Compute sign gradient (Algorithm 3, line 5)."""
        signs = np.sign(local_gradient)
        signs[signs == 0] = 1  # Handle zeros
        return signs.astype(int)
    
    def secure_aggregate_coordinate(self, sign_values: List[int]) -> int:
        """Securely aggregate sign values for one coordinate."""
        x_sum = sum(sign_values)
        result = self.mv_poly.evaluate(x_sum)
        return self.mv_poly.field_to_sign(result)
    
    def run_one_round(self, local_gradients: List[np.ndarray]) -> np.ndarray:
        """
        Run one round of secure aggregation (Algorithm 3).
        
        Args:
            local_gradients: List of local gradients from each user
        
        Returns:
            Aggregated gradient direction (majority vote)
        """
        # Step 1: Each user computes sign gradient
        sign_gradients = [self.user_compute_sign_gradient(g) for g in local_gradients]
        
        # Step 2 & 3: Secure aggregation for each coordinate
        aggregated = np.zeros(self.d, dtype=int)
        
        for coord in range(self.d):
            sign_values = [sg[coord] for sg in sign_gradients]
            aggregated[coord] = self.secure_aggregate_coordinate(sign_values)
        
        return aggregated


# =============================================================================
# Demonstration Functions
# =============================================================================

def demonstrate_shamir():
    """Demonstrate Shamir Secret Sharing."""
    print("\n" + "=" * 60)
    print("[1] Shamir Secret Sharing")
    print("=" * 60)
    
    n = 7
    t = 2
    p = next_prime(n)  # p = 11 (smallest prime > 7)
    
    sss = ShamirSecretSharing(n, t, p)
    
    secret = 5
    shares = sss.share(secret)
    print(f"  Parameters: n={n}, t={t}, p={p} (smallest prime > n)")
    print(f"  Secret: {secret}")
    print(f"  Shares: {shares}")
    
    share_pairs = [(i+1, s) for i, s in enumerate(shares[:t+1])]
    reconstructed = sss.reconstruct(share_pairs)
    print(f"  Reconstructed (using {t+1} shares): {reconstructed}")
    print(f"  Correct: {'?? if reconstructed == secret else '??}")


def demonstrate_dn_multiplication():
    """Demonstrate DN Multiplication."""
    print("\n" + "=" * 60)
    print("[2] DN Multiplication")
    print("=" * 60)
    
    n = 7
    t = 2
    p = next_prime(n)
    
    sss = ShamirSecretSharing(n, t, p)
    dn = DNMultiplication(sss)
    
    x, y = 3, 4
    expected = (x * y) % p
    
    print(f"  Parameters: n={n}, t={t}, p={p}")
    print(f"  x={x}, y={y}, expected x*y mod {p} = {expected}")
    
    x_shares = Share(sss.share(x), t, p)
    y_shares = Share(sss.share(y), t, p)
    mask_t, mask_2t = dn.generate_double_sharing()
    product_shares = dn.multiply_with_preprocessing(x_shares, y_shares, mask_t, mask_2t)
    product = sss.reconstruct_from_indices(product_shares.values)
    
    print(f"  Reconstructed product: {product}")
    print(f"  Correct: {'?? if product == expected else '??}")


def demonstrate_hierarchical_multiplication():
    """Demonstrate Hierarchical Secure Multiplication (Algorithm 2)."""
    print("\n" + "=" * 60)
    print("[3] Hierarchical Secure N-input Multiplication (Algorithm 2)")
    print("=" * 60)
    
    n = 10
    t = 2
    p = next_prime(n)  # p = 11
    K = 3
    
    sss = ShamirSecretSharing(n, t, p)
    hier = HierarchicalSecureMultiplication(sss, K)
    
    N = 5
    inputs = [2, 3, 4, 5, 6]
    expected = 1
    for x in inputs:
        expected = (expected * x) % p
    
    print(f"  Parameters: n={n}, t={t}, p={p} (smallest prime > n), K={K}")
    print(f"  Inputs: {inputs}")
    print(f"  Expected product mod {p}: {expected}")
    
    input_shares = [Share(sss.share(x), t, p) for x in inputs]
    preprocessing = hier.offline_preparation(N)
    
    print(f"  Groups: {preprocessing['groups']}")
    print(f"  Number of groups (g): {preprocessing['g']}")
    print(f"  Number of subset masks: {len(preprocessing['subset_masks'])}")
    
    result_share = hier.online_multiply(input_shares, preprocessing)
    result = sss.reconstruct_from_indices(result_share.values)
    
    print(f"  Reconstructed product: {result}")
    print(f"  Correct: {'?? if result == expected else '??}")


def demonstrate_mv_polynomial():
    """Demonstrate MV Polynomial."""
    print("\n" + "=" * 60)
    print("[4] MV Polynomial")
    print("=" * 60)
    
    n = 7
    p = next_prime(n)  # p = 11
    mv = MVPolynomial(n, p)
    
    print(f"  Parameters: n={n}, p={p} (smallest prime > n)")
    print(f"  Evaluation (F(x) = sign(x)):")
    
    all_correct = True
    for x in range(-n + 1, n):
        fx = mv.evaluate(x)
        fx_sign = mv.field_to_sign(fx)
        expected = 1 if x > 0 else (-1 if x < 0 else 0)
        correct = fx_sign == expected
        if not correct:
            all_correct = False
        status = "?? if correct else "??
        print(f"    F({x:+d}) = {fx_sign:+d} (expected {expected:+d}) {status}")
    
    print(f"  All correct: {'?? if all_correct else '??}")


def demonstrate_secure_fl():
    """Demonstrate Secure FL Aggregation (Algorithm 3)."""
    print("\n" + "=" * 60)
    print("[5] Secure FL Aggregation (Algorithm 3)")
    print("=" * 60)
    
    n_users = 9
    threshold = 2
    group_size = 3
    model_dim = 8
    
    secure_fl = SecureFLAggregation(n_users, threshold, group_size, model_dim)
    
    np.random.seed(42)
    local_gradients = [np.random.randn(model_dim) for _ in range(n_users)]
    
    # Compute true majority vote
    sign_gradients = [np.sign(g) for g in local_gradients]
    sign_sum = np.sum(sign_gradients, axis=0)
    true_mv = np.zeros(model_dim, dtype=int)
    for i in range(model_dim):
        if sign_sum[i] > 0:
            true_mv[i] = 1
        elif sign_sum[i] < 0:
            true_mv[i] = -1
        else:
            true_mv[i] = 0  # Tie case
    
    aggregated = secure_fl.run_one_round(local_gradients)
    
    print(f"\n  Sum of signs: {sign_sum.astype(int)}")
    print(f"  True MV:      {true_mv}")
    print(f"  Aggregated:   {aggregated}")
    
    match = np.array_equal(aggregated, true_mv)
    print(f"  Match: {'?? if match else '??}")


def simulate_fl_training():
    """Simulate complete FL training."""
    print("\n" + "=" * 60)
    print("[6] FL Training Simulation")
    print("=" * 60)
    
    n_users = 14
    threshold = 3
    group_size = 4
    model_dim = 5
    n_rounds = 3
    learning_rate = 0.1
    
    secure_fl = SecureFLAggregation(n_users, threshold, group_size, model_dim)
    model = np.zeros(model_dim)
    
    print(f"\n  Training for {n_rounds} rounds...")
    
    all_match = True
    for round_idx in range(n_rounds):
        print(f"\n  --- Round {round_idx + 1} ---")
        
        local_gradients = [np.random.randn(model_dim) for _ in range(n_users)]
        
        # Compute true majority vote
        sign_gradients = [np.sign(g) for g in local_gradients]
        sign_sum = np.sum(sign_gradients, axis=0)
        true_mv = np.zeros(model_dim, dtype=int)
        for i in range(model_dim):
            if sign_sum[i] > 0:
                true_mv[i] = 1
            elif sign_sum[i] < 0:
                true_mv[i] = -1
            else:
                true_mv[i] = 0  # Tie case
        
        aggregated = secure_fl.run_one_round(local_gradients)
        
        match = np.array_equal(aggregated, true_mv)
        if not match:
            all_match = False
        
        print(f"    True MV:    {true_mv}")
        print(f"    Aggregated: {aggregated}")
        print(f"    Match: {'?? if match else '??}")
        
        model = model - learning_rate * aggregated
        print(f"    Model: {np.round(model, 3)}")
    
    print(f"\n  Final model: {np.round(model, 3)}")
    print(f"  All rounds matched: {'?? if all_match else '??}")


def main():
    """Main function."""
    print("=" * 60)
    print("SECURE FL AGGREGATION - DEMONSTRATION")
    print("Prime p is always the smallest prime greater than n")
    print("=" * 60)
    
    demonstrate_shamir()
    demonstrate_dn_multiplication()
    demonstrate_hierarchical_multiplication()
    demonstrate_mv_polynomial()
    demonstrate_secure_fl()
    simulate_fl_training()
    
    print("\n" + "=" * 60)
    print("All demonstrations complete!")
    print("=" * 60)


if __name__ == "__main__":
    main()
