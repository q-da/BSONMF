function [kktA, kktB, kktOrth] = compute_kkt_li2020(Y, A, B, lam, gam, eps0)
% COMPUTE_KKT_LI2020  KKT violation for Li et al. (2020) SONMF
%
%   A-side KKT (columns with unit norm after normalization):
%     grad_a_j = a_j*(b_j'b_j) - Y^(j)*b_j + lam*sum_{i!=j}a_i + gam*1
%     Active (a_j > eps): |grad| should vanish
%     Inactive (a_j = eps): grad should be >= 0
%
%   B-side KKT (only nonnegativity):
%     grad_b_j = b_j*(a_j'a_j) - Y'*a_j
%     Active: grad = 0
%     Inactive: grad >= 0
%
%   Orthogonality: || A'A - diag(A'A) ||_F / || A'A ||_F

    [M, r] = size(A);
    tol = 1e-12;

    % ---- A-side ----
    YB_hat = Y * B;         % M x r
    AtA_diag = sum(A.^2, 1); % 1 x r (should be ~ 1)

    kktA_sq = 0;
    for j = 1:r
        bj = B(:, j);
        btb = bj' * bj;
        sumA = sum(A, 2) - A(:, j);
        % Y^(j) * b_j using full Y
        Yb_j = Y * bj - A * (B' * bj) + A(:, j) * btb;
        grad = A(:, j) * btb - Yb_j + lam * sumA + gam * ones(M, 1);
        mask = A(:, j) > eps0 * 10;
        if any(mask)
            kktA_sq = kktA_sq + norm(grad(mask))^2;
        end
        if any(~mask)
            kktA_sq = kktA_sq + norm(min(grad(~mask), 0))^2;
        end
    end
    kktA = sqrt(kktA_sq);

    % ---- B-side ----
    kktB_sq = 0;
    for j = 1:r
        aj = A(:, j);
        ata = aj' * aj;
        Yt_a = Y' * aj - B * (A' * aj) + B(:, j) * ata;
        grad = B(:, j) * ata - Yt_a;
        mask = B(:, j) > eps0 * 10;
        if any(mask)
            kktB_sq = kktB_sq + norm(grad(mask))^2;
        end
        if any(~mask)
            kktB_sq = kktB_sq + norm(min(grad(~mask), 0))^2;
        end
    end
    kktB = sqrt(kktB_sq);

    % ---- Orthogonality ----
    AtA = A' * A;
    off = AtA - diag(diag(AtA));
    kktOrth = norm(off, 'fro') / max(norm(AtA, 'fro'), tol);
end