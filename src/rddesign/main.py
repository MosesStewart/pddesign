import numpy as np, warnings, torch, sys, os, re
from scipy.stats import norm
from scipy.optimize import minimize as scipy_minimize
sys.path.append('/'.join(re.split('/|\\\\', os.path.dirname( __file__ ))[0:-1]))
from rddesign.helpers import *
from math import factorial, log

class pdd:
    def __init__(self, Y: np.ndarray, W: np.ndarray, D: np.ndarray, Z: np.ndarray, cutoff=0.0, alpha=0.05, kernel='triangle',
                 bandwidth = None, weight = 0.97, rate = 11/56, reg = 1e-10, dtype = torch.float64, device = 'cpu'):
        self.dtype, self.device = dtype, device
        self.Y = torch.as_tensor(Y, dtype=dtype, device=device)
        if self.Y.ndim == 1: self.Y = self.Y.reshape(-1, 1)
        self.W = torch.as_tensor(W, dtype=dtype, device=device)
        if self.W.ndim == 1: self.W = self.W.reshape(-1, 1)
        self.D = torch.as_tensor(D, dtype=dtype, device=device)
        if self.D.ndim == 1: self.D = self.D.reshape(-1, 1)
        self.Z = torch.as_tensor(Z, dtype=dtype, device=device)
        if self.Z.ndim == 1: self.Z = self.Z.reshape(-1, 1)
        self.n = int(self.D.shape[0])
        self.q = int(self.W.shape[1])
        self.cutoff = torch.tensor(cutoff, dtype=dtype, device=device)
        self.alpha = torch.tensor(alpha, dtype=dtype, device=device)
        # ρ = ξ is the ratio h/b of the main to the bias-correction bandwidth, and C_K the rule-of-thumb constant of the kernel,
        # used for the pilot bandwidth c_n of Algorithm alg:mse_bandwidth
        if kernel == 'triangle':
            self.kernel = triangular_kernel
            self.ρ, self.C_K = 0.850, 2.576
        elif kernel == 'rectangle':
            self.kernel = rectangle_kernel
            self.ρ, self.C_K = 1, 1.843
        else:
            self.kernel = epanechnikov_kernel
            self.ρ, self.C_K = 0.898, 2.345
        if type(bandwidth) != type(None):
            self.custom_bandwidth = torch.as_tensor(bandwidth, dtype=dtype, device=device).flatten()
        else:
            self.custom_bandwidth = None
        # trade-off bandwidth controls: weight 𝒲 ∈ (0, 1) on the coverage loss against the squared length, the rate λ_TO ∈ (1/7, 1/4] of
        # h = H n^{-λ_TO}, and the floor ε_reg on the squared bias constant B̂²_bc,±
        if not 0 < weight < 1:
            raise ValueError('weight must lie in (0, 1)')
        if not 1/7 < rate <= 1/4:
            raise ValueError('rate must lie in (1/7, 1/4]')
        self.weight, self.rate, self.reg = weight, rate, reg

    def __build_matrices(self):
        one_n = torch.ones((self.n, 1), dtype=self.dtype, device=self.device)
        Ih, Ib, Dm = {'+': 1 / self.h['+'], '-': 1 / self.h['-']}, {'+': 1 / self.b['+'], '-': 1 / self.b['-']}, self.D - self.cutoff
        self.ξ = {'+': self.h['+'] / self.b['+'], '-': self.h['-'] / self.b['-']}
        self.R_1 = {'+': torch.cat([one_n, Ih['+'] * Dm], dim=1), '-': torch.cat([one_n, Ih['-'] * Dm], dim=1)}
        self.R_2 = {'+': torch.cat([one_n, Ib['+'] * Dm, (Ib['+'] * Dm)**2], dim=1), '-': torch.cat([one_n, Ib['-'] * Dm, (Ib['-'] * Dm)**2], dim=1)}
        # stacked regressors for the local IV regressions: [R, Z] instruments, [R, W] regressors
        RZ_1 = {'+': torch.cat([self.R_1['+'], self.Z], dim=1), '-': torch.cat([self.R_1['-'], self.Z], dim=1)}
        RW_1 = {'+': torch.cat([self.R_1['+'], self.W], dim=1), '-': torch.cat([self.R_1['-'], self.W], dim=1)}
        RZ_2 = {'+': torch.cat([self.R_2['+'], self.Z], dim=1), '-': torch.cat([self.R_2['-'], self.Z], dim=1)}
        RW_2 = {'+': torch.cat([self.R_2['+'], self.W], dim=1), '-': torch.cat([self.R_2['-'], self.W], dim=1)}

        self.ind = {'+': (self.D >= self.cutoff), '-': (self.D < self.cutoff)}
        # nan_to_num: Inf*0=NaN when 1/h overflows for tiny h; kernel should return 0 there
        self.𝜔 = {'+': torch.nan_to_num(Ih['+'] * self.ind['+'] * self.kernel(Ih['+'] * Dm)),
                  '-': torch.nan_to_num(Ih['-'] * self.ind['-'] * self.kernel(Ih['-'] * Dm))}
        self.𝛿 = {'+': torch.nan_to_num(Ib['+'] * self.ind['+'] * self.kernel(Ib['+'] * Dm)),
                  '-': torch.nan_to_num(Ib['-'] * self.ind['-'] * self.kernel(Ib['-'] * Dm))}

        # design matrices Γ (local linear / quadratic in D) and Ψ (local IV), at bandwidths h and b
        self.Γ_1 = {'+': (1 / self.n) * (self.R_1['+'].T * self.𝜔['+'].T) @ self.R_1['+'], '-': (1 / self.n) * (self.R_1['-'].T * self.𝜔['-'].T) @ self.R_1['-']}
        self.Γ_2 = {'+': (1 / self.n) * (self.R_2['+'].T * self.𝛿['+'].T) @ self.R_2['+'], '-': (1 / self.n) * (self.R_2['-'].T * self.𝛿['-'].T) @ self.R_2['-']}
        self.Ψ_1 = {'+': (1 / self.n) * (RZ_1['+'].T * self.𝜔['+'].T) @ RW_1['+'], '-': (1 / self.n) * (RZ_1['-'].T * self.𝜔['-'].T) @ RW_1['-']}
        self.Ψ_2 = {'+': (1 / self.n) * (RZ_2['+'].T * self.𝛿['+'].T) @ RW_2['+'], '-': (1 / self.n) * (RZ_2['-'].T * self.𝛿['-'].T) @ RW_2['-']}
        self.Γ_1_inv = {'+': torch.linalg.pinv(self.Γ_1['+']), '-': torch.linalg.pinv(self.Γ_1['-'])}
        self.Γ_2_inv = {'+': torch.linalg.pinv(self.Γ_2['+']), '-': torch.linalg.pinv(self.Γ_2['-'])}
        self.Ψ_1_inv = {'+': torch.linalg.pinv(self.Ψ_1['+']), '-': torch.linalg.pinv(self.Ψ_1['-'])}
        self.Ψ_2_inv = {'+': torch.linalg.pinv(self.Ψ_2['+']), '-': torch.linalg.pinv(self.Ψ_2['-'])}
        # curvature weights Ω (2+q, 1) and Λ (2, 1)
        self.Ω = {'+': (1 / self.n) * (RZ_1['+'].T * self.𝜔['+'].T) @ (Ih['+'] * Dm)**2, '-': (1 / self.n) * (RZ_1['-'].T * self.𝜔['-'].T) @ (Ih['-'] * Dm)**2}
        self.Λ = {'+': (1 / self.n) * (self.R_1['+'].T * self.𝜔['+'].T) @ (Ih['+'] * Dm)**2, '-': (1 / self.n) * (self.R_1['-'].T * self.𝜔['-'].T) @ (Ih['-'] * Dm)**2}
        self.e_0 = torch.tensor([[1.0], [0.0]], dtype=self.dtype, device=self.device)
        self.e_2Γ = torch.tensor([[0.0], [0.0], [1.0]], dtype=self.dtype, device=self.device)
        self.e_2Ψ = torch.cat([self.e_2Γ, torch.zeros((self.q, 1), dtype=self.dtype, device=self.device)], dim=0)

        # local IV regression: 𝜈 = (α_0, α_1, 𝛾') at bandwidth h; π = (π_0, π_1, π_2, 𝛾') at bandwidth b
        self.𝜈 = {'+': self.Ψ_1_inv['+'] @ (RZ_1['+'].T * self.𝜔['+'].T) / self.n @ self.Y, '-': self.Ψ_1_inv['-'] @ (RZ_1['-'].T * self.𝜔['-'].T) / self.n @ self.Y}
        self.π = {'+': self.Ψ_2_inv['+'] @ (RZ_2['+'].T * self.𝛿['+'].T) / self.n @ self.Y, '-': self.Ψ_2_inv['-'] @ (RZ_2['-'].T * self.𝛿['-'].T) / self.n @ self.Y}
        self.𝛾 = {'+': self.𝜈['+'][2:, :], '-': self.𝜈['-'][2:, :]}  # (q, 1)
        self.Δ𝛾 = self.𝛾['+'] - self.𝛾['-']  # (q, 1)
        # local linear / quadratic regressions of W on D: β_w (2, q), κ_w (3, q)
        self.β_w = {'+': self.Γ_1_inv['+'] @ (self.R_1['+'].T * self.𝜔['+'].T) / self.n @ self.W, '-': self.Γ_1_inv['-'] @ (self.R_1['-'].T * self.𝜔['-'].T) / self.n @ self.W}
        self.κ_w = {'+': self.Γ_2_inv['+'] @ (self.R_2['+'].T * self.𝛿['+'].T) / self.n @ self.W, '-': self.Γ_2_inv['-'] @ (self.R_2['-'].T * self.𝛿['-'].T) / self.n @ self.W}
        # e_w = (1, 0, β_{+,0}^w') evaluates the IV fit at the cutoff and the right-limit of W (used on both sides)
        self.e_w = torch.cat([self.e_0, self.β_w['+'][[0], :].T], dim=0)  # (2+q, 1)
        # curvature estimates ĝ^(2)(0) = (2/b²) e_2'π, μ̂^(2)_{w_j}(0) = (2/b²) e_2'κ^{w_j}
        self.g_2 = {'+': 2 * Ib['+']**2 * self.π['+'][2, 0], '-': 2 * Ib['-']**2 * self.π['-'][2, 0]}
        self.μ_2 = {'+': 2 * Ib['+']**2 * self.κ_w['+'][[2], :], '-': 2 * Ib['-']**2 * self.κ_w['-'][[2], :]}  # (1, q)
        # bias terms η_IV = (h²/2) Ω ĝ^(2)(0) in R^{2+q}, η_w = (h²/2) Λ μ̂^(2)(0) in R^{2×q}
        self.η_IV = {'+': (self.h['+']**2 / 2) * self.Ω['+'] * self.g_2['+'], '-': (self.h['-']**2 / 2) * self.Ω['-'] * self.g_2['-']}
        self.η_w = {'+': (self.h['+']**2 / 2) * self.Λ['+'] @ self.μ_2['+'], '-': (self.h['-']**2 / 2) * self.Λ['-'] @ self.μ_2['-']}

        # Linear smoother rows (1, n): e_w' 𝜈 = (1/n) P_us @ Y, and e_w'(𝜈 - Ψ_1⁻¹ η_IV) = (1/n) P_bc @ Y,
        # since (2/b²) e_2'Ψ_2⁻¹(1/n)Σ δ_i [R_2; Z] Y_i = ĝ^(2)(0) and h²/b² = ξ²
        self.P_us = {'+': self.e_w.T @ self.Ψ_1_inv['+'] @ (RZ_1['+'].T * self.𝜔['+'].T), '-': self.e_w.T @ self.Ψ_1_inv['-'] @ (RZ_1['-'].T * self.𝜔['-'].T)}
        self.P_bc = {'+': self.P_us['+'] - self.ξ['+']**2 * (self.e_w.T @ self.Ψ_1_inv['+'] @ self.Ω['+']) * (self.e_2Ψ.T @ self.Ψ_2_inv['+'] @ (RZ_2['+'].T * self.𝛿['+'].T)),
                     '-': self.P_us['-'] - self.ξ['-']**2 * (self.e_w.T @ self.Ψ_1_inv['-'] @ self.Ω['-']) * (self.e_2Ψ.T @ self.Ψ_2_inv['-'] @ (RZ_2['-'].T * self.𝛿['-'].T))}
        # Rows (1, n) for the W_j level at the cutoff: e_0'Γ_1⁻¹(1/n)Σ ω_i R_i W_ij = (1/n) Q_us @ W_j, bias-corrected by e_0'Γ_{+,1}⁻¹ η_{+,w_j}
        self.Q_us = self.e_0.T @ self.Γ_1_inv['+'] @ (self.R_1['+'].T * self.𝜔['+'].T)
        self.Q_bc = self.Q_us - self.ξ['+']**2 * (self.e_0.T @ self.Γ_1_inv['+'] @ self.Λ['+']) * (self.e_2Γ.T @ self.Γ_2_inv['+'] @ (self.R_2['+'].T * self.𝛿['+'].T))

        # residuals from the local quadratic (bandwidth b) fits, used in the variance estimators: ε_y (n, 1), ε_w (n, q)
        self.ε_y = {'+': self.Y - RW_2['+'] @ self.π['+'], '-': self.Y - RW_2['-'] @ self.π['-']}
        self.ε_w = {'+': self.W - self.R_2['+'] @ self.κ_w['+'], '-': self.W - self.R_2['-'] @ self.κ_w['-']}
        # influence scores a_i (n, 1): the linearization ŝ'X_i of Corollary clt_decomp, written with the normalized weights ω, δ.
        # The W-level correction (𝛾_+ - 𝛾_-)'(β̂^w - β^w) is attributed to the '+' side, as in the MSE decomposition.
        get_a = lambda P, Q, sn: P[sn].T * self.ε_y[sn] + (Q.T * self.ε_w['+']) @ self.Δ𝛾 * (sn == '+')
        self.a_us = {'+': get_a(self.P_us, self.Q_us, '+'), '-': get_a(self.P_us, self.Q_us, '-')}
        self.a_bc = {'+': get_a(self.P_bc, self.Q_bc, '+'), '-': get_a(self.P_bc, self.Q_bc, '-')}
        # v² / (n h) is the variance contribution of each side: Var ≈ (1/n²) Σ a_i² = (h/n Σ a_i²) / (n h)
        self.v_rbc = {'+': torch.sqrt((self.h['+'] / self.n) * torch.sum(self.a_bc['+']**2)), '-': torch.sqrt((self.h['-'] / self.n) * torch.sum(self.a_bc['-']**2))}

    def __get_bias(self):
        # IV bias per side e_w'Ψ_1⁻¹ η_IV, and the W-level bias Σ_j (𝛾_{+,j} - 𝛾_{-,j}) e_0'Γ_{+,1}⁻¹ η_{+,w_j}
        bias_IV = {'+': (self.e_w.T @ self.Ψ_1_inv['+'] @ self.η_IV['+'])[0, 0], '-': (self.e_w.T @ self.Ψ_1_inv['-'] @ self.η_IV['-'])[0, 0]}
        bias_w = (self.e_0.T @ self.Γ_1_inv['+'] @ self.η_w['+'] @ self.Δ𝛾)[0, 0]
        return bias_IV, bias_w

    def __global_deriv3(self, Yt, sn, iv = False):
        # Step 2 of Algorithm alg:mse_bandwidth: third derivative at the cutoff, 6 × the coefficient on (D - d*)³ in a global fifth-order
        # polynomial fit on side sn. With iv = True this is the IV regression of Yt on [P(D - d*), W], instrumented by [P(D - d*), Z];
        # otherwise it is the least squares regression of Yt on P(D - d*). The polynomial is fit in (D - d*)/s, with s the range of the
        # side, for numerical stability, so the coefficient on ((D - d*)/s)³ is divided by s³.
        Dm = self.D - self.cutoff
        ind = ((Dm >= 0) if sn == '+' else (Dm < 0)).flatten()
        x = Dm[ind]
        s = torch.max(torch.abs(x))
        P = torch.cat([(x / s)**k for k in range(6)], dim=1)
        if iv:
            A, B = torch.cat([P, self.Z[ind]], dim=1), torch.cat([P, self.W[ind]], dim=1)
            θ = torch.linalg.pinv(A.T @ B) @ (A.T @ Yt[ind])
        else:
            θ = torch.linalg.pinv(P.T @ P) @ (P.T @ Yt[ind])
        return 6 * θ[3, :] / s**3  # (k,) for a (n, k) outcome

    def __bias_bc(self, g_3, μ_3):
        # Step 3: sample analogue of the bias left after bias correction (Proposition prop:mse_band), at the current bandwidths (h, b = h/ξ),
        #   B̂_bc,+ = (ĝ_+^(3)/6) e_w'Ψ̂_{+,1}⁻¹{Ω̂_+^(3) - ξ⁻¹ Ω̂_+ e_2'Ψ̂_{+,2}⁻¹ Θ̂_+} + Σ_j Δ𝛾̂_j (μ̂_{+,w_j}^(3)/6) e_0'Γ̂_{+,1}⁻¹{Λ̂_+^(3) - ξ⁻¹ Λ̂_+ e_2'Γ̂_{+,2}⁻¹ Ξ̂_+},
        #   B̂_bc,- = (ĝ_-^(3)/6) e_w'Ψ̂_{-,1}⁻¹{Ω̂_-^(3) - ξ⁻¹ Ω̂_- e_2'Ψ̂_{-,2}⁻¹ Θ̂_-},
        # with third-order kernel moments Ω̂^(3) = (1/n)Σ ω_i [R_{i,1}; Z_i] u_i³, Θ̂ = (1/n)Σ δ_i [R_{i,2}; Z_i] v_i³, Λ̂^(3) = (1/n)Σ ω_i R_{i,1} u_i³,
        # and Ξ̂ = (1/n)Σ δ_i R_{i,2} v_i³, where u_i = (D_i - d*)/h and v_i = (D_i - d*)/b are the second columns of R_{i,1} and R_{i,2}
        B = {}
        for sn in ('+', '-'):
            u, v = self.R_1[sn][:, [1]], self.R_2[sn][:, [1]]
            RZ_1, RZ_2 = torch.cat([self.R_1[sn], self.Z], dim=1), torch.cat([self.R_2[sn], self.Z], dim=1)
            Ω_3 = (RZ_1.T * self.𝜔[sn].T) @ u**3 / self.n
            Θ = (RZ_2.T * self.𝛿[sn].T) @ v**3 / self.n
            B[sn] = g_3[sn] / 6 * (self.e_w.T @ self.Ψ_1_inv[sn] @ (Ω_3 - self.Ω[sn] @ (self.e_2Ψ.T @ self.Ψ_2_inv[sn] @ Θ) / self.ξ[sn]))[0, 0]
        Λ_3 = (self.R_1['+'].T * self.𝜔['+'].T) @ self.R_1['+'][:, [1]]**3 / self.n
        Ξ = (self.R_2['+'].T * self.𝛿['+'].T) @ self.R_2['+'][:, [1]]**3 / self.n
        w_term = (self.e_0.T @ self.Γ_1_inv['+'] @ (Λ_3 - self.Λ['+'] @ (self.e_2Γ.T @ self.Γ_2_inv['+'] @ Ξ) / self.ξ['+']))[0, 0]
        B['+'] = B['+'] + w_term / 6 * (μ_3.reshape(1, -1) @ self.Δ𝛾)[0, 0]
        return B

    def __get_bandwidth(self):
        # Trade-off bandwidths (Algorithm alg:mse_bandwidth), chosen on each side by weighing the leading coverage loss z φ(z) δ²_{n,±} against
        # the squared length 4 z² V_±/(n h_±), following Section 4.3 of Calonico, Cattaneo and Farrell (2020)
        with torch.no_grad():
            # Step 1: pilot bandwidths c_n = C_K min{sd(D), IQR(D)/1.349} n^{-1/5} and b = c_n/ξ, on both sides
            iqr = torch.quantile(self.D, 0.75) - torch.quantile(self.D, 0.25)
            c_n = self.C_K * torch.minimum(torch.std(self.D), iqr / 1.349) * self.n**(-1/5)
            self.h = {'+': c_n, '-': c_n}
            self.b = {'+': c_n / self.ρ, '-': c_n / self.ρ}
            self.__build_matrices()
            # Step 2: third derivatives ĝ_±^(3)(0) from global IV fits, and μ̂_{+,w_j}^(3)(0) from global fits to the right of the cutoff
            self.g_3 = {sn: self.__global_deriv3(self.Y, sn, iv = True)[0] for sn in ('+', '-')}
            self.μ_3 = self.__global_deriv3(self.W, '+')
            # Step 3: variance components V̂_± and bias constants B̂_bc,± at (c_n, b)
            self.V_pilot = {sn: self.v_rbc[sn]**2 for sn in ('+', '-')}
            self.B_bc = self.__bias_bc(self.g_3, self.μ_3)
            # Step 4: ĥ_TO,± = ((1 - 𝒲)/𝒲 · 4 z V̂²_± / (7 φ(z) max{B̂²_bc,±, ε_reg}))^{1/8} n^{-λ_TO}, truncated at the range of D - d* on each side
            z = norm.ppf(1 - self.alpha.item() / 2)
            const = (1 - self.weight) / self.weight * 4 * z / (7 * norm.pdf(z))
            Dm = self.D - self.cutoff
            h = {}
            for sn in ('+', '-'):
                h_max = torch.max(torch.abs(Dm[(Dm >= 0) if sn == '+' else (Dm < 0)]))
                h[sn] = torch.clamp((const * self.V_pilot[sn]**2 / torch.clamp(self.B_bc[sn]**2, min = self.reg))**(1/8) * self.n**(-self.rate), max = h_max)
            status = all(torch.isfinite(h[sn]).item() and h[sn].item() > 0 for sn in ('+', '-'))
        return h, status

    def fit(self):
        if type(self.custom_bandwidth) != type(None):
            self.h = {'-': self.custom_bandwidth[0], '+': self.custom_bandwidth[1]}
            status = True
        else:
            self.h, status = self.__get_bandwidth()
        if not status:
            warnings.warn('Bandwidth selection returned a non-finite or zero bandwidth.')
        Dm = self.D - self.cutoff
        for sn in ('+', '-'):
            h_max = torch.max(torch.abs(Dm[(Dm >= 0) if sn == '+' else (Dm < 0)]))
            if self.h[sn] >= h_max * (1 - 1e-6):
                warnings.warn(f"Bandwidth h{sn} reached the range of the data on that side; the estimated bias after correction is near zero.")
        # bias-correction bandwidths b_± = h_±/ξ
        self.b = {'+': 1/self.ρ * self.h['+'], '-': 1/self.ρ * self.h['-']}

        self.__build_matrices()
        bias_IV, bias_w = self.__get_bias()
        # τ̂_pdd = e_w'𝜈_+ - e_w'𝜈_-, then subtract the estimated bias (Equation pdd_rbc_def); the W correction is attributed to the '+' side
        est_pos = (self.e_w.T @ self.𝜈['+'])[0, 0] - bias_IV['+'] - bias_w
        est_neg = (self.e_w.T @ self.𝜈['-'])[0, 0] - bias_IV['-']
        est = est_pos - est_neg
        se = torch.sqrt(self.v_rbc['+']**2/(self.n * self.h['+']) + self.v_rbc['-']**2/(self.n * self.h['-']))
        se_pos = torch.sqrt(self.v_rbc['+']**2/(self.n * self.h['+']))
        se_neg = torch.sqrt(self.v_rbc['-']**2/(self.n * self.h['-']))
        # sandwich variance of 𝛾̂_-: 𝛾̂_- - 𝛾_- = S Ψ̂_{-,1}⁻¹ (1/n) Σ_i ω_{i,-} [R_{i,1}; Z_i] ε_{i,y} + (bias), with S = [0_{q×2}, I_q], and the
        # leading bias S Ψ_{-,1}⁻¹ η_{-,IV} is zero. Hence Var(𝛾̂_-) ≈ (1/(n h_-)) S Ψ̂⁻¹ Σ̂^-_{IV,11} Ψ̂⁻ᵀ S' = (1/n²) Σ_i g_i g_i', where
        # g_i = S Ψ̂⁻¹ ω_{i,-} [R_{i,1}; Z_i] ε̂_{i,y} and Σ̂^-_{IV,11} is the first (2+q)×(2+q) block (kernel at h_-) of (1/(n h_-)) Σ_i X̃_{i,-} X̃_{i,-}'
        RZ_neg = torch.cat([self.R_1['-'], self.Z], dim=1)
        g_𝛾 = (self.Ψ_1_inv['-'][2:, :] @ (RZ_neg.T * self.𝜔['-'].T)) * self.ε_y['-'].T  # (q, n)
        cov_gamma = (g_𝛾 @ g_𝛾.T) / self.n**2  # (q, q)
        se_gamma = torch.sqrt(torch.diag(cov_gamma))  # (q,)

        resids = (self.ind['+'] * self.ε_y['+'] + self.ind['-'] * self.ε_y['-']).flatten().detach().cpu().numpy()
        def predict(d) -> np.ndarray:
            # bias-corrected fitted outcome at d, holding W at its right-limit β̂_{+,0}^w; as in est_pos, the W-level
            # bias correction (a constant, since W is held fixed) is attributed to the '+' side
            d = torch.as_tensor(d, dtype=self.dtype, device=self.device)
            if d.ndim == 1: d = d.reshape(-1, 1)
            Ih, dm, one_m = {'+': 1 / self.h['+'], '-': 1 / self.h['-']}, d - self.cutoff, torch.ones((d.shape[0], 1), dtype=self.dtype, device=self.device)
            ind = {'+': dm >= 0, '-': dm < 0}
            β_w0 = self.β_w['+'][[0], :].expand(d.shape[0], -1)
            r = {'+': torch.cat([one_m, Ih['+'] * dm, β_w0], dim=1),
                 '-': torch.cat([one_m, Ih['-'] * dm, β_w0], dim=1)}
            Yhat = {'+': r['+'] @ (self.𝜈['+'] - self.Ψ_1_inv['+'] @ self.η_IV['+']) - bias_w,
                    '-': r['-'] @ (self.𝜈['-'] - self.Ψ_1_inv['-'] @ self.η_IV['-'])}
            pred = ind['+'] * Yhat['+'] + ind['-'] * Yhat['-']
            return pred.flatten().detach().cpu().numpy()

        res = PDResults(model = 'Placebo Discontinuity Design',
                    est = est.item(),
                    PDweight = self.𝛾['-'].flatten().detach().cpu().numpy(),
                    est_pos = est_pos.item(),
                    est_neg = est_neg.item(),
                    se = se.item(),
                    se_PDweight = se_gamma.detach().cpu().numpy(),
                    se_pos = se_pos.item(),
                    se_neg = se_neg.item(),
                    resid = resids,
                    bandwidth = {'+': self.h['+'].item(), '-': self.h['-'].item()},
                    n = self.n,
                    predict = predict,
                    status = status)
        return res

class rdd:
    def __init__(self, Y: np.ndarray, D: np.ndarray, cutoff=0.0, alpha=0.05, kernel='triangle',
                 bandwidth = None, weight = 0.97, rate = 11/56, reg = 1e-10, dtype = torch.float64, device = 'cpu'):
        self.dtype, self.device = dtype, device
        self.Y = torch.as_tensor(Y, dtype=dtype, device=device)
        if self.Y.ndim == 1: self.Y = self.Y.reshape(-1, 1)
        self.D = torch.as_tensor(D, dtype=dtype, device=device)
        if self.D.ndim == 1: self.D = self.D.reshape(-1, 1)
        self.n = int(self.D.shape[0])
        self.cutoff = torch.tensor(cutoff, dtype=dtype, device=device)
        self.alpha = torch.tensor(alpha, dtype=dtype, device=device)
        # ρ = h/b and the rule-of-thumb constant C_K of the kernel, as in the pdd class
        if kernel == 'triangle':
            self.kernel = triangular_kernel
            self.ρ, self.C_K = 0.850, 2.576
        elif kernel == 'rectangle':
            self.kernel = rectangle_kernel
            self.ρ, self.C_K = 1, 1.843
        else:
            self.kernel = epanechnikov_kernel
            self.ρ, self.C_K = 0.898, 2.345
        if type(bandwidth) != type(None):
            self.custom_bandwidth = torch.as_tensor(bandwidth, dtype=dtype, device=device).flatten()
        else:
            self.custom_bandwidth = None
        # trade-off bandwidth controls, with the same meaning and defaults as in the pdd class
        if not 0 < weight < 1:
            raise ValueError('weight must lie in (0, 1)')
        if not 1/7 < rate <= 1/4:
            raise ValueError('rate must lie in (1/7, 1/4]')
        self.weight, self.rate, self.reg = weight, rate, reg

    def __build_matrices(self):
        one_n = torch.ones((self.n, 1), dtype=self.dtype, device=self.device)
        Ih, Ib, Dm = {'+': 1 / self.h['+'], '-': 1 / self.h['-']}, {'+': 1 / self.b['+'], '-': 1 / self.b['-']}, self.D - self.cutoff
        self.ξ = {'+': self.h['+'] / self.b['+'], '-': self.h['-'] / self.b['-']}
        self.R_1 = {'+': torch.cat([one_n, Ih['+'] * Dm], dim=1), '-': torch.cat([one_n, Ih['-'] * Dm], dim=1)}
        self.R_2 = {'+': torch.cat([one_n, Ib['+'] * Dm, (Ib['+'] * Dm)**2], dim=1), '-': torch.cat([one_n, Ib['-'] * Dm, (Ib['-'] * Dm)**2], dim=1)}

        self.ind = {'+': (self.D >= self.cutoff), '-': (self.D < self.cutoff)}
        # nan_to_num: Inf*0=NaN when 1/h overflows for tiny h; kernel should return 0 there
        self.𝜔 = {'+': torch.nan_to_num(Ih['+'] * self.ind['+'] * self.kernel(Ih['+'] * Dm)),
                  '-': torch.nan_to_num(Ih['-'] * self.ind['-'] * self.kernel(Ih['-'] * Dm))}
        self.𝛿 = {'+': torch.nan_to_num(Ib['+'] * self.ind['+'] * self.kernel(Ib['+'] * Dm)),
                  '-': torch.nan_to_num(Ib['-'] * self.ind['-'] * self.kernel(Ib['-'] * Dm))}

        self.Γ_1 = {'+': (1 / self.n) * (self.R_1['+'].T * self.𝜔['+'].T) @ self.R_1['+'], '-': (1 / self.n) * (self.R_1['-'].T * self.𝜔['-'].T) @ self.R_1['-']}
        self.Γ_2 = {'+': (1 / self.n) * (self.R_2['+'].T * self.𝛿['+'].T) @ self.R_2['+'], '-': (1 / self.n) * (self.R_2['-'].T * self.𝛿['-'].T) @ self.R_2['-']}
        self.Γ_1_inv = {'+': torch.linalg.pinv(self.Γ_1['+']), '-': torch.linalg.pinv(self.Γ_1['-'])}
        self.Γ_2_inv = {'+': torch.linalg.pinv(self.Γ_2['+']), '-': torch.linalg.pinv(self.Γ_2['-'])}
        # Λ_1 = (1/n) Σ ω_i R_{i,1} u_i² (Λ_{±,p} of Calonico, Cattaneo and Farrell, 2020)
        self.Λ_1 = {'+': (1 / self.n) * (self.R_1['+'].T * self.𝜔['+'].T) @ (Ih['+'] * Dm)**2, '-': (1 / self.n) * (self.R_1['-'].T * self.𝜔['-'].T) @ (Ih['-'] * Dm)**2}
        self.e_0 = torch.tensor([[1.0], [0.0]], dtype=self.dtype, device=self.device)
        self.e_2 = torch.tensor([[0.0], [0.0], [1.0]], dtype=self.dtype, device=self.device)

        self.B_2β = {'+': self.Γ_2_inv['+'] @ ((self.R_2['+'] * self.𝛿['+']).T @ self.Y) / self.n,
                  '-': self.Γ_2_inv['-'] @ ((self.R_2['-'] * self.𝛿['-']).T @ self.Y) / self.n}
        # residuals of the local quadratic fits at b, used in the variance estimator (Σ̂_BC of Equation S.2.7)
        self.σ = {'+': (self.Y - self.R_2['+'] @ self.B_2β['+']).abs(),  # (n, 1)
                  '-': (self.Y - self.R_2['-'] @ self.B_2β['-']).abs()}  # (n, 1)
        self.P_bc = {'+': self.Γ_1_inv['+'] @ (self.R_1['+'].T * self.𝜔['+'].T) - (self.h['+'] / self.b['+'])**2 * self.Γ_1_inv['+'] @ self.Λ_1['+'] @ self.e_2.T @ self.Γ_2_inv['+'] @ (self.R_2['+'].T * self.𝛿['+'].T),
                     '-': self.Γ_1_inv['-'] @ (self.R_1['-'].T * self.𝜔['-'].T) - (self.h['-'] / self.b['-'])**2 * self.Γ_1_inv['-'] @ self.Λ_1['-'] @ self.e_2.T @ self.Γ_2_inv['-'] @ (self.R_2['-'].T * self.𝛿['-'].T)}
        # e_0.T @ P @ diag(σ²) @ P.T @ e_0 = ||P[0,:] ⊙ σ||² — avoids materialising n×n Σ
        self.v_rbc = {'+': torch.sqrt((self.h['+'] / self.n) * torch.sum(self.P_bc['+'][0, :]**2 * self.σ['+'].flatten()**2)),
                      '-': torch.sqrt((self.h['-'] / self.n) * torch.sum(self.P_bc['-'][0, :]**2 * self.σ['-'].flatten()**2))}

    def __global_deriv3(self, sn):
        # Third derivative of E[Y | D] at the cutoff: 6 × the coefficient on (D - d*)³ in a global fifth-order polynomial least squares fit on
        # side sn (Section S.5.1(d) of Calonico, Cattaneo and Farrell, 2020, with p + 4 = 5), fit in (D - d*)/s for numerical stability
        Dm = self.D - self.cutoff
        ind = ((Dm >= 0) if sn == '+' else (Dm < 0)).flatten()
        x = Dm[ind]
        s = torch.max(torch.abs(x))
        P = torch.cat([(x / s)**k for k in range(6)], dim=1)
        θ = torch.linalg.pinv(P.T @ P) @ (P.T @ self.Y[ind])
        return 6 * θ[3, 0] / s**3

    def __bias_bc(self, μ_3):
        # Bias left after bias correction, B_BC of Equation (S.2.4) of Calonico, Cattaneo and Farrell (2020) with p = 1, q = 2, ν = 0, one side at a time:
        #   B̂_bc,± = (μ̂_±^(3)/6) e_0'Γ̂_{±,1}⁻¹{Λ̂_±^(3) - ξ⁻¹ Λ̂_{±,1} e_2'Γ̂_{±,2}⁻¹ Ξ̂_±},
        # with Λ̂^(3) = (1/n) Σ ω_i R_{i,1} u_i³ (Λ_{±,p,2}) and Ξ̂ = (1/n) Σ δ_i R_{i,2} v_i³ (Λ_{±,q}). This is the '-' side of the pdd
        # bias constant with the IV design matrices replaced by the local polynomial ones.
        B = {}
        for sn in ('+', '-'):
            u, v = self.R_1[sn][:, [1]], self.R_2[sn][:, [1]]
            Λ_3 = (self.R_1[sn].T * self.𝜔[sn].T) @ u**3 / self.n
            Ξ = (self.R_2[sn].T * self.𝛿[sn].T) @ v**3 / self.n
            B[sn] = μ_3[sn] / 6 * (self.e_0.T @ self.Γ_1_inv[sn] @ (Λ_3 - self.Λ_1[sn] @ (self.e_2.T @ self.Γ_2_inv[sn] @ Ξ) / self.ξ[sn]))[0, 0]
        return B

    def __get_bandwidth(self):
        # Trade-off bandwidths of Section 4.3 of Calonico, Cattaneo and Farrell (2020), computed side by side with the same four steps as the pdd class:
        #   ĥ_TO,± = ((1 - 𝒲)/𝒲 · 4 z V̂²_± / (7 φ(z) max{B̂²_bc,±, ε_reg}))^{1/8} n^{-λ_TO},
        # which is their Ĥ_TO with p = 1, ν = 0, since Q_RBC,2 = z φ(z) B²_BC / V_BC
        with torch.no_grad():
            # Step 1: pilot bandwidths c_n = C_K min{sd(D), IQR(D)/1.349} n^{-1/5} and b = c_n/ρ, on both sides
            iqr = torch.quantile(self.D, 0.75) - torch.quantile(self.D, 0.25)
            c_n = self.C_K * torch.minimum(torch.std(self.D), iqr / 1.349) * self.n**(-1/5)
            self.h = {'+': c_n, '-': c_n}
            self.b = {'+': c_n / self.ρ, '-': c_n / self.ρ}
            self.__build_matrices()
            # Step 2: third derivatives μ̂_±^(3)(0) from global fifth-order polynomial fits
            self.μ_3 = {sn: self.__global_deriv3(sn) for sn in ('+', '-')}
            # Step 3: variance components V̂_± and bias constants B̂_bc,± at (c_n, b)
            self.V_pilot = {sn: self.v_rbc[sn]**2 for sn in ('+', '-')}
            self.B_bc = self.__bias_bc(self.μ_3)
            # Step 4: closed-form bandwidths, truncated at the range of D - d* on each side
            z = norm.ppf(1 - self.alpha.item() / 2)
            const = (1 - self.weight) / self.weight * 4 * z / (7 * norm.pdf(z))
            Dm = self.D - self.cutoff
            h = {}
            for sn in ('+', '-'):
                h_max = torch.max(torch.abs(Dm[(Dm >= 0) if sn == '+' else (Dm < 0)]))
                h[sn] = torch.clamp((const * self.V_pilot[sn]**2 / torch.clamp(self.B_bc[sn]**2, min = self.reg))**(1/8) * self.n**(-self.rate), max = h_max)
            status = all(torch.isfinite(h[sn]).item() and h[sn].item() > 0 for sn in ('+', '-'))
        return h, status

    def fit(self):
        if type(self.custom_bandwidth) != type(None):
            self.h = {'-': self.custom_bandwidth[0], '+': self.custom_bandwidth[1]}
            status = True
        else:
            self.h, status = self.__get_bandwidth()
        if not status:
            warnings.warn('Bandwidth selection returned a non-finite or zero bandwidth.')
        Dm = self.D - self.cutoff
        for sn in ('+', '-'):
            h_max = torch.max(torch.abs(Dm[(Dm >= 0) if sn == '+' else (Dm < 0)]))
            if self.h[sn] >= h_max * (1 - 1e-6):
                warnings.warn(f"Bandwidth h{sn} reached the range of the data on that side; the estimated bias after correction is near zero.")
        self.b = {'+': 1/self.ρ * self.h['+'], '-': 1/self.ρ * self.h['-']}
        
        self.__build_matrices()
        # bias-corrected local-linear coefficients (2 x 1); reduce P_bc @ Y before anything else touches it
        β_bc = {'+': (self.P_bc['+'] @ self.Y) / self.n, '-': (self.P_bc['-'] @ self.Y) / self.n}
        est_pos = self.e_0.T @ β_bc['+']
        est_neg = self.e_0.T @ β_bc['-']
        est = est_pos - est_neg

        se = torch.sqrt(self.v_rbc['+']**2/(self.n * self.h['+']) + self.v_rbc['-']**2/(self.n * self.h['-']))
        se_pos = torch.sqrt(self.v_rbc['+']**2/(self.n * self.h['+']))
        se_neg = torch.sqrt(self.v_rbc['-']**2/(self.n * self.h['-']))
        # B_2β = Γ_2_inv @ (R_2' 𝛿) / n @ Y is (3 x 1); multiplying R_2 by it avoids the (n x n) hat matrix
        resid_pos = self.Y - self.R_2['+'] @ self.B_2β['+']
        resid_neg = self.Y - self.R_2['-'] @ self.B_2β['-']
        resids = (self.ind['+'] * resid_pos + self.ind['-'] * resid_neg).flatten().detach().cpu().numpy()
        def predict(d) -> np.ndarray:
            d = torch.as_tensor(d, dtype=self.dtype, device=self.device)
            if d.ndim == 1: d = d.reshape(-1, 1)
            Ih, dm, one_m = {'+': 1 / self.h['+'], '-': 1 / self.h['-']}, d - self.cutoff, torch.ones((d.shape[0], 1), dtype=self.dtype, device=self.device)
            ind = {'+': dm >= 0, '-': dm < 0}
            r = {'+': torch.cat([one_m, Ih['+'] * dm], dim=1),
                '-': torch.cat([one_m, Ih['-'] * dm], dim=1)}
            Yhat = {'+': r['+'] @ β_bc['+'], '-': r['-'] @ β_bc['-']}   # (m x 2) @ (2 x 1), never (m x n)
            pred = ind['+'] * Yhat['+'] + ind['-'] * Yhat['-']
            return pred.flatten().detach().cpu().numpy()

        res = RDResults(model = 'Regression Discontinuity Design',
                    est = est.item(),
                    est_pos = est_pos.item(),
                    est_neg = est_neg.item(),
                    se = se.item(),
                    se_pos = se_pos.item(),
                    se_neg = se_neg.item(),
                    resid = resids,
                    bandwidth = {'+': self.h['+'].item(), '-': self.h['-'].item()},
                    n = self.n,
                    predict = predict,
                    status = status)
        return res
    