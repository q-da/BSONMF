function [W, H, hist] = sconmf_mep(X, k, c_bar, options)
% SCONMF_MEP  Sparse Constrained Orthogonal NMF via Maximum-Entropy Principle
%
%   Solves approximately
%     min_{W,H} ||X - W*H||_F^2
%     s.t. W >= 0, H >= 0, H*H' is diagonal, ||H_j||_0 <= c_bar_j
%
%   Reference:
%   S. Basiri, A. Bayati, S. M. Salapaka,
%   "Orthogonal Nonnegative Matrix Factorization with Sparsity Constraints",
%   IEEE CDC, 2025.
%
% Inputs:
%   X       - d x n nonnegative data matrix
%   k       - number of features (rank)
%   c_bar   - capacity upper bound, scalar or 1 x k vector (default ceil(0.35*n))
%   options - struct with fields:
%       .beta0    : initial beta (default 0.01)
%       .beta_max : maximum beta (default 1e3)
%       .zeta     : annealing rate (default 1.2)
%       .max_iter_beta : max inner iterations per beta (default 100)
%       .tol      : inner convergence tolerance (default 1e-6)
%       .verbose  : print progress (default false)
%
% Outputs:
%   W, H    - factor matrices
%   hist    - history struct

    if ~isfield(options, 'beta0'),        options.beta0 = 0.01;              end
    if ~isfield(options, 'beta_max'),     options.beta_max = 1e3;            end
    if ~isfield(options, 'zeta'),         options.zeta = 1.2;                end
    if ~isfield(options, 'max_iter_beta'),options.max_iter_beta = 100;       end
    if ~isfield(options, 'tol'),          options.tol = 1e-6;                end
    if ~isfield(options, 'verbose'),      options.verbose = false;           end

    if nargin < 3 || isempty(c_bar)
        c_bar = ceil(0.35 * size(X, 2));
    end
    if isscalar(c_bar)
        c_bar = c_bar * ones(1, k);
    end

    [d, n] = size(X);

    % ---- Initialization: random data points as centroids ----
    % idx = randperm(n, k);
    % W = X(:, idx);          % d x k
    % ---- Initialization ----
    W = X * rand(n, k);
    W = max(W, 1e-12);
    % ----Random Initialization ----
    % W=rand(d,k);

    % Soft assignment probabilities p_{j|i} (k x n)
    P = ones(k, n) / k;

    % ---- History ----
    hist.obj   = [];
    hist.orth  = [];
    hist.spar  = [];
    hist.time  = [];
    tic;

    beta = options.beta0;
    iter_total = 0;

    while beta <= options.beta_max
        % ---- Inner loop: update P and W at fixed beta ----
        for it = 1:options.max_iter_beta
            P_old = P;
            W_old = W;

            % Update P
            D2 = zeros(k, n);
            for j = 1:k
                diff = X - W(:, j);
                D2(j, :) = sum(diff.^2, 1);
            end
            alpha = mean(P, 2);          % k x 1
            alpha = max(alpha, 1e-12);
            logP = -beta * D2 + log(alpha);
            logP = logP - max(logP, [], 1);
            P = exp(logP) ./ sum(exp(logP), 1);
            P = max(P, 1e-12);

            % Update W
            col_sum = sum(P, 2);          % k x 1
            col_sum = max(col_sum, 1e-12);
            W = (X * P') ./ col_sum';     % d x k
            W = max(W, 1e-12);

            % Convergence check
            relP = norm(P - P_old, 'fro') / max(norm(P_old, 'fro'), 1e-12);
            relW = norm(W - W_old, 'fro') / max(norm(W_old, 'fro'), 1e-12);
            if max(relP, relW) < options.tol
                break;
            end
        end

        iter_total = iter_total + it;

        % ---- Record objective at current beta ----
        % Hard assignment for evaluation
        [~, j_idx] = max(P, [], 1);
        obj = 0;
        for i = 1:n
            obj = obj + norm(X(:, i) - W(:, j_idx(i)))^2;
        end
        hist.obj(end+1) = obj;
        hist.time(end+1) = toc;

        if options.verbose
            fprintf('beta = %.4e | iter = %d | obj = %.6e | time = %.2fs\n', ...
                beta, it, obj, hist.time(end));
        end

        beta = beta * options.zeta;
    end

     % ---- Hard assignment with capacity constraints ----
    [H_hard, j_idx] = hard_assignment_capacity(X, W, c_bar);

    % ---- Compute weights theta_i ----
    theta = zeros(1, n);
    for i = 1:n
        j = j_idx(i);
        wj = W(:, j);
        theta(i) = max(0, (X(:, i)' * wj) / max(wj' * wj, 1e-12));
    end
    H = H_hard .* theta;

    % ---- Final orthogonality and sparsity ----
    HHt = H * H';
    off_diag = HHt - diag(diag(HHt));
    hist.orth_final = norm(off_diag, 'fro') / max(norm(HHt, 'fro'), 1e-12);
    hist.spar_final = 1 - sum(H(:) ~= 0) / (k * n);

    % ---- KKT violation ----
    [kW, kH, kC, kO, kT] = compute_kkt_sconmf(X, W, H, c_bar);
    hist.kktW    = kW;
    hist.kktH    = kH;
    hist.kktCap  = kC;
    hist.kktOrth = kO;
    hist.kkt     = kT;

    hist.iters = iter_total;
end