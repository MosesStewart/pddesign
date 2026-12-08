import torch, numpy as np
from scipy.stats import norm

def rectangle_kernel(u: torch.Tensor) -> torch.Tensor:
    u = torch.as_tensor(u, dtype=torch.float32)
    a = torch.abs(u)
    return torch.where(a <= 1.0, 1.0, torch.zeros_like(a)).to(torch.float32)

def triangular_kernel(u: torch.Tensor) -> torch.Tensor:
    u = torch.as_tensor(u, dtype=torch.float32)
    a = torch.abs(u)
    return torch.where(a <= 1.0, 1.0 - a, torch.zeros_like(a)).to(torch.float32)

def epanechnikov_kernel(u: torch.Tensor) -> torch.Tensor:
    u = torch.as_tensor(u, dtype=torch.float32)
    a = torch.abs(u)
    return torch.where(a <= 1.0, (3/4) * (1 - a**2), torch.zeros_like(a)).to(torch.float32)

class PDResults():
    def __init__(self, model, est, PDweight, est_pos, est_neg, se, se_PDweight, se_pos, se_neg, resid, bandwidth, n, predict, status):
        self.model = model
        self.est = est
        self.PDweight = np.atleast_1d(np.asarray(PDweight, dtype=float))
        self.se_PDweight = np.atleast_1d(np.asarray(se_PDweight, dtype=float))
        self.left_ci_PDweight = norm.ppf(0.025) * self.se_PDweight + self.PDweight
        self.right_ci_PDweight = norm.ppf(0.975) * self.se_PDweight + self.PDweight
        # test of H_0: 𝛾_{-,j} = 1, one-sided in the direction of the estimate
        self.t_PDweight = (self.PDweight - 1) / self.se_PDweight
        self.pvalue_PDweight = np.where(self.t_PDweight > 0, 1 - norm.cdf(self.t_PDweight), norm.cdf(self.t_PDweight))
        self.est_pos = est_pos
        self.est_neg = est_neg
        self.se = se
        self.se_pos = se_pos
        self.se_neg = se_neg
        self.resid = resid
        self.bandwidth = bandwidth
        self.n = n
        self.predict = predict
        self.status = status
        self.left_ci = norm.ppf(0.025) * self.se + self.est
        self.left_ci_pos = norm.ppf(0.025) * self.se_pos + self.est_pos
        self.left_ci_neg = norm.ppf(0.025) * self.se_neg + self.est_neg
        self.right_ci = norm.ppf(0.975) * self.se + self.est
        self.right_ci_pos = norm.ppf(0.975) * self.se_pos + self.est_pos
        self.right_ci_neg = norm.ppf(0.975) * self.se_neg + self.est_neg
        
        if est > 0:
            self.pvalue = 1 - norm.cdf(est/se)
        if est <= 0:
            self.pvalue = norm.cdf(est/se)
    
    def summary(self):
        output = self.__str__()
        return output
        
    def __str__(self):
        vartype = 'Robust Bias Correct'
        
        length = 100
        output = '\n' + (self.model).center(length) + '\n'
        output += ''.center(length, '=') + '\n'
        output += f'Var. type:'.ljust(20) + vartype.rjust(28) + ''.center(4) +\
                    f'No. Observations:'.ljust(20) + str(self.n).rjust(28) + '\n'
        output += f'Pos. Bandwidth:'.ljust(20) + f'{self.bandwidth['+']:.3f}'.rjust(28) + ''.center(4) +\
                    f'Neg. Bandwidth:'.ljust(20) + f'{self.bandwidth['-']:.3f}'.rjust(28) + '\n'
        output += ''.center(length, '=') + '\n'
        output += ''.center(40) + 'coef'.rjust(10) + 'std err'.rjust(10) + 't'.rjust(10) +\
              'p_1s'.rjust(10) + '[0.05'.rjust(10) + '0.95]'.rjust(10) + '\n'
        output += ''.center(length, '-') + '\n'
        output += 'Treatment Effect'.ljust(40) + f'{self.est:.3f}'.rjust(10) + f'{self.se:.3f}'.rjust(10) +\
              f'{self.est/self.se:.3f}'.rjust(10) + f'{self.pvalue:.3f}'.rjust(10) +\
              f'{self.left_ci:.3f}'.rjust(10) + f'{self.right_ci:.3f}'.rjust(10) + '\n'
        for j in range(len(self.PDweight)):
            output += f'PDD weight {j + 1}'.ljust(40) + f'{self.PDweight[j]:.3f}'.rjust(10) + f'{self.se_PDweight[j]:.3f}'.rjust(10) +\
                  f'{self.t_PDweight[j]:.3f}'.rjust(10) + f'{self.pvalue_PDweight[j]:.3f}'.rjust(10) +\
                  f'{self.left_ci_PDweight[j]:.3f}'.rjust(10) + f'{self.right_ci_PDweight[j]:.3f}'.rjust(10) + '\n'
        output += ''.center(length, '=') + '\n'
        return output

class RDResults():
    def __init__(self, model, est, est_pos, est_neg, se, se_pos, se_neg, resid, bandwidth, n, predict, status):
        self.model = model
        self.est = est
        self.est_pos = est_pos
        self.est_neg = est_neg
        self.se = se
        self.se_pos = se_pos
        self.se_neg = se_neg
        self.resid = resid
        self.bandwidth = bandwidth
        self.n = n
        self.predict = predict
        self.status = status
        self.left_ci = norm.ppf(0.025) * self.se + self.est
        self.left_ci_pos = norm.ppf(0.025) * self.se_pos + self.est_pos
        self.left_ci_neg = norm.ppf(0.025) * self.se_neg + self.est_neg
        self.right_ci = norm.ppf(0.975) * self.se + self.est
        self.right_ci_pos = norm.ppf(0.975) * self.se_pos + self.est_pos
        self.right_ci_neg = norm.ppf(0.975) * self.se_neg + self.est_neg
        
        if est > 0:
            self.pvalue = 1 - norm.cdf(est/se)
        if est <= 0:
            self.pvalue = norm.cdf(est/se)
    
    def summary(self):
        output = self.__str__()
        return output
        
    def __str__(self):
        vartype = 'Robust Bias Correct'
        
        length = 100
        output = '\n' + (self.model).center(length) + '\n'
        output += ''.center(length, '=') + '\n'
        output += f'Var. type:'.ljust(20) + vartype.rjust(28) + ''.center(4) +\
                    f'No. Observations:'.ljust(20) + str(self.n).rjust(28) + '\n'
        output += f'Pos. Bandwidth:'.ljust(20) + f'{self.bandwidth['+']:.3f}'.rjust(28) + ''.center(4) +\
                    f'Neg. Bandwidth:'.ljust(20) + f'{self.bandwidth['-']:.3f}'.rjust(28) + '\n'
        output += ''.center(length, '=') + '\n'
        output += ''.center(40) + 'coef'.rjust(10) + 'std err'.rjust(10) + 't'.rjust(10) +\
              'p_1s'.rjust(10) + '[0.05'.rjust(10) + '0.95]'.rjust(10) + '\n'
        output += ''.center(length, '-') + '\n'
        output += 'Treatment Effect'.ljust(40) + f'{self.est:.3f}'.rjust(10) + f'{self.se:.3f}'.rjust(10) +\
              f'{self.est/self.se:.3f}'.rjust(10) + f'{self.pvalue:.3f}'.rjust(10) +\
              f'{self.left_ci:.3f}'.rjust(10) + f'{self.right_ci:.3f}'.rjust(10) + '\n'
        output += ''.center(length, '=') + '\n'
        return output

class Failure():
    def __init__(self):
        self.success = False
