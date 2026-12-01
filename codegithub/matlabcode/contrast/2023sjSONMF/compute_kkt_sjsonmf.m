function [kktW, kktH] = compute_kkt_sjsonmf(X, W, H, lam, L, s)
% COMPUTE_KKT_SJSONMF  KKT violation for SJSONMF
%
% W-side: grad_W = (W*H - X)*H'
%   Active (W>0): grad = 0 approximately; we also add the projection to OB
%   Inactive: grad >= 0
%
% H-side: grad_H = W'*(W*H - X) + 2*lam*H*L
%   Active rows (in support of s largest rows): grad = 0
%   Inactive rows: entire row is zero

    tol = 1e-12;

    % ---- W-side ----
    grad_W = (W*H - X)*H';
    maskW  = W > tol;
    viol_W = grad_W .* maskW;
    if any(~maskW(:))
        viol_W = viol_W + min(grad_W, 0) .* (1 - maskW);
    end
    kktW = norm(viol_W, 'fro');

    % ---- H-side ----
    grad_H = W'*(W*H - X) + 2*lam*H*L;

    % Determine the active rows (those kept by hard thresholding)
    rn = vecnorm(H, 2, 2);
    [~, ord] = sort(rn, 'descend');
    keep = false(size(rn));
    keep(ord(1:min(s, numel(rn)))) = true;

    viol_H = zeros(size(H));
    % Active rows: gradient should vanish
    viol_H(keep, :)   = grad_H(keep, :);
    % Inactive rows: H is zero there; gradient must be nonnegative
    viol_H(~keep, :)  = min(grad_H(~keep, :), 0);

    kktH = norm(viol_H, 'fro');
end