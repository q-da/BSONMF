function [kktW, kktH, kktCap, kktOrth, kktTotal] = compute_kkt_sconmf(X, W, H, c_bar)
% COMPUTE_KKT_SCONMF  KKT violation measures for SCONMF
%
%   Problem:
%     min_{W,H} ||X - W*H||_F^2
%     s.t. W >= 0, H >= 0, H*H' = diag,  ||H_j||_0 <= c_bar_j
%
%   We treat H as a continuous relaxation in the KKT analysis:
%     - Orthogonality is enforced via a multiplier Lambda = diag(lambda_j)
%     - L0 sparsity is enforced via capacity constraints sum_i |supp(H_j)|
%
%   Four violations are computed:
%     kktW    : W-side stationarity + nonnegativity
%     kktH    : H-side stationarity (with approximate orthogonality multiplier)
%     kktCap  : capacity constraint violation (per feature)
%     kktOrth : orthogonality violation (off-diagonal part of H*H')
%
%   kktTotal = sqrt(kktW^2 + kktH^2 + kktCap^2 + kktOrth^2)

    tol = 1e-12;
    [d, k] = size(W);
    n = size(H, 2);

    if isscalar(c_bar)
        c_bar = c_bar * ones(1, k);
    end

    % =====================================================
    % 1. W-side KKT violation
    % =====================================================
    % Stationarity: grad_W = (W*H - X) * H'
    % Active entries (W > 0): grad_W = 0
    % Inactive entries (W = 0): grad_W >= 0
    grad_W = (W*H - X) * H';
    maskW  = W > tol;

    viol_W = grad_W .* maskW;
    if any(~maskW(:))
        viol_W = viol_W + min(grad_W, 0) .* (1 - maskW);
    end
    kktW = norm(viol_W, 'fro');

    % =====================================================
    % 2. H-side KKT violation
    % =====================================================
    % Stationarity: grad_H + 2*Lambda*H + Gamma = 0
    %   grad_H = W' * (W*H - X)
    %   Lambda = diag(lambda_j) is the multiplier for H*H' = diag
    %   Gamma >= 0 with Gamma .* H = 0 is the nonnegativity multiplier
    %
    % Since each column of H has at most one nonzero entry, we can
    % estimate Lambda columnwise: for the support index j0 of column i,
    %   2*lambda_{j0} * H(j0, i) = -grad_H(j0, i)
    %   => lambda_{j0} = -grad_H(j0, i) / (2 * H(j0, i))
    %
    % We average estimates across all columns assigned to feature j0.

    grad_H = W' * (W*H - X);

    % Collect per-feature lambda estimates
    lambda_est = zeros(k, 1);
    count_j    = zeros(k, 1);
    for i = 1:n
        hi = H(:, i);
        if norm(hi) > tol
            [~, j0] = max(abs(hi));
            if hi(j0) > tol
                lambda_est(j0) = lambda_est(j0) + ...
                    (-grad_H(j0, i) / (2 * hi(j0)));
                count_j(j0) = count_j(j0) + 1;
            end
        end
    end
    lambda_est = lambda_est ./ max(count_j, 1);

    % Build the residual
    Lambda = diag(lambda_est);
    viol_H = grad_H + 2 * Lambda * H;

    % Account for nonnegativity: for entries where H = 0, the residual
    % should be nonnegative (can be absorbed by Gamma >= 0)
    maskH = H > tol;
    viol_H(maskH) = viol_H(maskH);
    if any(~maskH(:))
        viol_H(~maskH) = min(viol_H(~maskH), 0);
    end
    kktH = norm(viol_H, 'fro');

    % =====================================================
    % 3. Capacity constraint violation
    % =====================================================
    row_counts = sum(H ~= 0, 2)';    % 1 x k
    cap_viol   = max(0, row_counts - c_bar);
    kktCap     = norm(cap_viol, 2);  % L2 norm over features

    % =====================================================
    % 4. Orthogonality violation
    % =====================================================
    HHt      = H * H';
    off_diag = HHt - diag(diag(HHt));
    kktOrth  = norm(off_diag, 'fro') / max(norm(HHt, 'fro'), tol);

    % =====================================================
    % Total
    % =====================================================
    kktTotal = sqrt(kktW^2 + kktH^2 + kktCap^2 + kktOrth^2);
end