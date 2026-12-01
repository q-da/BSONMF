function [W, H, hist] = sjsonmf_panls(X, r, s, L, options)
% SJSONMF_PANLS  Structured Joint Sparse Orthogonal NMF via PANLS
%
%   min_{W,H} 1/2*||X - W*H||_F^2 + lambda*tr(H*L*H')
%   s.t. W >= 0, W'*W = I_r, H >= 0, ||H||_{2,0} <= s
%
%   Reference:
%   X. Zhang, X. Xiu, C. Zhang,
%   "Structured Joint Sparse Orthogonal Nonnegative Matrix Factorization
%    for Fault Detection", IEEE Trans. Instrum. Meas., vol. 72, 2023.
%
% Inputs:
%   X       - m x n nonnegative data matrix
%   r       - factorization rank
%   s       - number of nonzero rows of H (sparsity level)
%   L       - n x n graph Laplacian matrix (symmetric PSD)
%   options - struct with fields:
%       .lambda  : graph regularization weight (default 0.01)
%       .tau1    : proximal parameter for W (default 0.1)
%       .tau2    : proximal parameter for H (default 0.1)
%       .maxit   : maximum outer iterations (default 500)
%       .tol     : stopping tolerance (default 1e-5)
%       .verbose : print progress (default false)
%
% Outputs:
%   W, H    - factor matrices
%   hist    - history struct

    if ~isfield(options, 'lambda'),  options.lambda = 0.01;    end
    if ~isfield(options, 'tau1'),    options.tau1 = 0.1;       end
    if ~isfield(options, 'tau2'),    options.tau2 = 0.1;       end
    if ~isfield(options, 'maxit'),   options.maxit = 500;      end
    if ~isfield(options, 'tol'),     options.tol = 1e-5;       end
    if ~isfield(options, 'verbose'), options.verbose = false;  end

    lam  = options.lambda;
    tau1 = options.tau1;
    tau2 = options.tau2;
    [m, n] = size(X);

    % ---- Initialization ----
    W = rand(m, r);  W = max(W, 1e-12);
    W = W ./ vecnorm(W, 2, 1);
    H = rand(r, n);  H = max(H, 1e-12);

    % ---- History ----
    hist.obj   = zeros(options.maxit, 1);
    hist.orth  = zeros(options.maxit, 1);
    hist.spar  = zeros(options.maxit, 1);
    hist.kktW  = zeros(options.maxit, 1);
    hist.kktH  = zeros(options.maxit, 1);
    hist.kkt   = zeros(options.maxit, 1);
    hist.time  = zeros(options.maxit, 1);
    tic;

    for k = 1:options.maxit
        % =============== W-step ===============
        W = update_W_pep(X, H, W, tau1, lam, L);

        % =============== H-step ===============
        H = update_H_iht(X, W, H, s, tau2, lam, L);

        % =============== Objective ===============
        obj = 0.5 * norm(X - W*H, 'fro')^2 + lam * trace(H * L * H');
        hist.obj(k)  = obj;
        hist.time(k) = toc;

        % =============== Orthogonality and sparsity ===============
        WtW = W' * W;
        hist.orth(k) = (sum(WtW(:)) - trace(WtW)) / max(trace(WtW), 1e-12);
        hist.spar(k) = sum(W(:) < 1e-16) / numel(W);

        % =============== KKT violations ===============
        [kW, kH] = compute_kkt_sjsonmf(X, W, H, lam, L, s);
        hist.kktW(k) = kW;
        hist.kktH(k) = kH;
        hist.kkt(k)  = sqrt(kW^2 + kH^2);

        if options.verbose && mod(k, 20) == 0
            fprintf('SJSONMF iter %4d | obj = %.6e | orth = %.3e | spar = %.2f%% | kktW = %.3e | kktH = %.3e\n', ...
                k, obj, hist.orth(k), 100*hist.spar(k), kW, kH);
        end

        % =============== Stopping ===============
        if k > 1
            relW = norm(W - W_prev, 'fro') / max(norm(W_prev, 'fro'), 1e-12);
            relH = norm(H - H_prev, 'fro') / max(norm(H_prev, 'fro'), 1e-12);
            if max(relW, relH) < options.tol, break; end
        end
        W_prev = W; H_prev = H;
    end

    hist.iters = k;
    hist.obj   = hist.obj(1:k);
    hist.orth  = hist.orth(1:k);
    hist.spar  = hist.spar(1:k);
    hist.kktW  = hist.kktW(1:k);
    hist.kktH  = hist.kktH(1:k);
    hist.kkt   = hist.kkt(1:k);
    hist.time  = hist.time(1:k);
end