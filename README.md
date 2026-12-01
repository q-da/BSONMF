# Sparsity-Promoting Matrix Factorization under Strict Nonnegativity and Orthogonality Constraints: Block Update Algorithms and Full-Sequence Convergence

This repository contains the MATLAB implementation and experimental materials for the paper:

> **Sparsity-Promoting Matrix Factorization under Strict Nonnegativity and Orthogonality Constraints: Block Update Algorithms and Full-Sequence Convergence**

The proposed method is referred to as **SONMF-BCD** (Sparsity-promoting Orthogonal Nonnegative Matrix Factorization with Block Coordinate Descent). The repository includes the main algorithm, a demo script on the COIL20 dataset, baseline methods used in the paper, experimental results, visualization outputs, and a supplementary PDF containing detailed derivations.

---

## Repository Structure

```text
codegithub/
├── data/                     # Experimental results and visualization outputs
├── matlabcode/               # MATLAB source code
│   ├── sonmf_bcd.m           # Main function of the proposed SONMF-BCD algorithm
│   ├── demo_coil20.m         # Demo/test script on the COIL20 dataset
│   ├── COIL20/               # COIL20 dataset used in the experiments
│   └── contrast/             # Baseline/contrast algorithms used in the paper
└── ex_supplement.pdf         # Supplementary material with detailed derivations
