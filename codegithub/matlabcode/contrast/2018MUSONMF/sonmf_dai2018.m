function [W, H, hist] = sonmf_dai2018(A, r, options)
% SONMF_DAI2018  Sparse orthogonal NMF of Dai et al. (2018)
%
%   min_{W>=0, H>=0} 0.5*||A - W*H||_F^2 + alpha*sum(H(:))
%   s.t. H*H' = I_r  (approximately enforced)
%
%   Reference:
%   L.-Y. Dai, J.-X. Liu, R. Zhu, X.-Z. Kong, M.-X. Hou, S.-S. Yuan,
%   "Sparse Orthogonal Nonnegative Matrix Factorization for Identifying
%   Differentially Expressed Genes and Clustering Tumor Samples",
%   IEEE BIBM, 2018.
%
% Inputs:
%   A       - m x n nonnegative data matrix
%   r       - factorization rank / number of clusters
%   options - struct with fields:
%       .alpha   : L1 regularization parameter (default 0.01)
%       .maxit   : maximum iterations (default 300)
%       .tol     : tolerance on relative objective change (default 1e-6)
%       .verbose : print progress (default false)
%
% Outputs:
%   W, H    - factor matrices (W: m x r, H: r x n)
%   hist    - struct with objective, orthogonality, and time histories

  if ~isfield(options, 'alpha'),   options.alpha = 0.01;    end
    if ~isfield(options, 'maxit'),   options.maxit = 300;     end
    if ~isfield(options, 'tol'),     options.tol = 1e-6;      end
    if ~isfield(options, 'verbose'), options.verbose = false; end

    alpha = options.alpha;
    [m, n] = size(A);
    eps0  = 1e-12;

    % ---- Initialization ----
    W = rand(m, r);
    H = rand(r, n);
    W = max(W, eps0);
    H = max(H, eps0);
    H = H ./ max(vecnorm(H, 2, 2), eps0);

    % ---- History ----
    hist.obj   = zeros(options.maxit, 1);
    hist.orth  = zeros(options.maxit, 1);
    hist.kktW  = zeros(options.maxit, 1);
    hist.kktH  = zeros(options.maxit, 1);
    hist.kkt   = zeros(options.maxit, 1);
    hist.time  = zeros(options.maxit, 1);
    tic;

    for k = 1:options.maxit
        % ---- Multiplicative updates ----
        HHt = H * H';
        W   = W .* (A * H') ./ (W * HHt + eps0);

        WtW = W' * W;
        H   = H .* (W' * A) ./ (WtW * H + alpha/2 + eps0);

        % Row normalization of H (approximate orthogonality)
        H = H ./ max(vecnorm(H, 2, 2), eps0);

        % ---- Objective ----
        obj = 0.5 * norm(A - W*H, 'fro')^2 + alpha * sum(H(:));
        hist.obj(k)  = obj;
        hist.time(k) = toc;

        % ---- Orthogonality measure ----
        HHT = H * H';
        off = HHT - diag(diag(HHT));
        hist.orth(k) = norm(off, 'fro') / max(norm(HHT, 'fro'), eps0);

        % ---- KKT violation ----
        [kW, kH, kO, kT] = compute_kkt_dai(A, W, H, alpha);
        hist.kktW(k) = kW;
        hist.kktH(k) = kH;
        hist.kkt(k)  = kT;

        if options.verbose && mod(k, 20) == 0
            fprintf('iter %4d | obj = %.6e | orth = %.3e | kktW = %.3e | kktH = %.3e | time = %.2fs\n', ...
                k, obj, hist.orth(k), kW, kH, hist.time(k));
        end

        % ---- Stopping ----
        if k > 1
            rel = abs(hist.obj(k) - hist.obj(k-1)) / max(1, abs(hist.obj(k-1)));
            if rel < options.tol
                break;
            end
        end
    end

    hist.iters = k;
    hist.obj   = hist.obj(1:k);
    hist.orth  = hist.orth(1:k);
    hist.kktW  = hist.kktW(1:k);
    hist.kktH  = hist.kktH(1:k);
    hist.kkt   = hist.kkt(1:k);
    hist.time  = hist.time(1:k);
end

function [kktW, kktH, kktOrth, kktTotal] = compute_kkt_dai(A, W, H, alpha)
% COMPUTE_KKT_DAI  KKT violation for Dai et al. (2018) SONMF
%
%   Problem:
%     min_{W>=0, H>=0} 0.5*||A - W*H||_F^2 + alpha*sum(H(:))
%     s.t. H*H' = I_r
%
%   W-side KKT (only nonnegativity):
%     grad_W(i,j) = 0        if W(i,j) > 0
%     grad_W(i,j) >= 0       if W(i,j) = 0
%   where grad_W = (W*H - A) * H'.
%
%   H-side KKT (L1 + nonnegativity + orthogonality):
%     grad_H + alpha*subgrad_H + 2*Lambda*H = 0
%   where grad_H = W' * (W*H - A), subgrad_H is 1 on the support and
%   [0,1] on the zeros, and Lambda is the symmetric multiplier for the
%   orthogonality constraint H*H' = I.
%
%   Orthogonality violation:
%     || H*H' - diag(diag(H*H')) ||_F / || H*H' ||_F
%
% Inputs: A, W, H, alpha
% Outputs:
%   kktW     - W-side KKT violation (Frobenius norm)
%   kktH     - H-side KKT violation (Frobenius norm)
%   kktOrth  - orthogonality violation (relative)
%   kktTotal - sqrt(kktW^2 + kktH^2)

    tol = 1e-12;
    [m, r] = size(W);
    n      = size(H, 2);

    % ---- Gradients of the data-fitting term ----
    WH_A   = W*H - A;
    grad_W = WH_A * H';        % m x r
    grad_H = W' * WH_A;        % r x n

    % ---- W-side KKT violation ----
    maskW   = W > tol;
    viol_W1 = grad_W .* maskW;                    % active entries: grad = 0
    viol_W2 = min(grad_W, 0) .* (1 - maskW);      % inactive: grad >= 0
    kktW    = sqrt(norm(viol_W1, 'fro')^2 + norm(viol_W2, 'fro')^2);

    % ---- H-side KKT violation ----
    % Estimate the orthogonality multiplier Lambda.
    % Under H*H' = I, H' is a right inverse of H.
    % From stationarity on the support:  Lambda = -(grad_H + alpha) * H' / 2
    subgrad_H = double(H > tol);
    RHS       = grad_H + alpha * subgrad_H;
    Lambda    = -RHS * H' / 2;
    Lambda    = (Lambda + Lambda') / 2;           % symmetrize
    LH        = Lambda * H;

    viol_H = zeros(r, n);
    maskH  = H > tol;

    % Active entries: H(i,j) > 0, subgrad = 1, residual must vanish
    viol_H(maskH) = grad_H(maskH) + alpha + 2*LH(maskH);

    % Inactive entries: H(i,j) = 0, subgrad in [0,1]
    % Need  s = -(grad_H + 2*LH) / alpha  in [0,1].
    % Violation is the distance of s from this interval, scaled by alpha.
    base        = grad_H(~maskH) + 2*LH(~maskH);
    s_needed    = -base / alpha;
    viol_inact  = zeros(size(s_needed));
    below       = s_needed < 0;
    above       = s_needed > 1;
    viol_inact(below) = alpha * (-s_needed(below));
    viol_inact(above) = alpha * ( s_needed(above) - 1);
    viol_H(~maskH) = viol_inact;

    kktH = norm(viol_H, 'fro');

    % ---- Orthogonality violation ----
    HHT      = H * H';
    off_diag = HHT - diag(diag(HHT));
    kktOrth  = norm(off_diag, 'fro') / max(norm(HHT, 'fro'), tol);

    % ---- Total ----
    kktTotal = sqrt(kktW^2 + kktH^2);
end