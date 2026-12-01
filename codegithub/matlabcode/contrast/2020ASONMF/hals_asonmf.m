function [W, H, hist] = hals_asonmf(Y, r, options)
% HALS_ASONMF  Hierarchical ALS for sparse orthogonal NMF
%
%   Solves approximately
%     min_{A>=0, B} 1/2 ||Y - A*B'||_F^2 + lambda/2*trace(A' Q A) + gamma*sum_i ||a_i||_1/||a_i||_2
%     with columns of A normalized to unit norm.
%
%   Reference:
%   W. Li, J. Li, X. Liu, L. Dong, "Two fast vector-wise update algorithms
%   for orthogonal nonnegative matrix factorization with sparsity constraint",
%   J. Comput. Appl. Math. 375 (2020) 112785.
%
% Inputs:
%   Y       - M x N nonnegative data matrix
%   r       - factorization rank
%   options - struct with fields:
%       .lambda   : orthogonal parameter (default 8e-6 * ||Y||_F^2)
%       .gamma    : sparse coefficient (default 0.08)
%       .eps      : positive lower bound (default 1e-6)
%       .maxit    : maximum iterations (default 500)
%       .tol      : stopping tolerance (default 1e-6)
%       .verbose  : print progress (default false)
%
% Outputs:
%   W, H    - factor matrices such that Y ~ W*H (W: M x r, H: r x N)
%   hist    - history struct

    if ~isfield(options, 'lambda'),   options.lambda = 8e-6 * norm(Y,'fro')^2; end
    if ~isfield(options, 'gamma'),    options.gamma = 0.08;        end
    if ~isfield(options, 'eps'),      options.eps = 1e-6;          end
    if ~isfield(options, 'maxit'),    options.maxit = 500;         end
    if ~isfield(options, 'tol'),      options.tol = 1e-6;          end
    if ~isfield(options, 'verbose'),  options.verbose = false;     end

    lam = options.lambda;
    gam = options.gamma;
    eps0 = options.eps;
    [M, N] = size(Y);

    % ---- Low-rank approximation of Y ----
    [U, S, V] = svds(Y, r);
    A_tilde = U * S;            % M x r
    B_tilde = V;                % N x r

    % ---- Initialization ----
    A = rand(M, r);
    A = max(A, eps0);
    A = A ./ vecnorm(A, 2, 1);
    B = rand(N, r);
    B = max(B, eps0);

    % ---- History ----
    hist.obj  = zeros(options.maxit, 1);
    hist.orth = zeros(options.maxit, 1);
    hist.kktA = zeros(options.maxit, 1);
    hist.kktB = zeros(options.maxit, 1);
    hist.kkt  = zeros(options.maxit, 1);
    hist.time = zeros(options.maxit, 1);
    tic;

    for k = 1:options.maxit
        % Random order of column updates
        ord = randperm(r);

        % ---- Update A and B columnwise ----
        for idx = 1:r
            j = ord(idx);

            % ---------- A-column update ----------
            bj = B(:, j);
            bt_b = bj' * bj;
            if bt_b < eps0, bt_b = eps0; end

            % A^(k-1) * (B^(k-1)' * B^(k-1))_j
            BtB = B' * B;
            ABtB = A * BtB;

            sumA = sum(A, 2) - A(:, j);     % sum_{i != j} a_i

            newA = (1 / bt_b) * ( A(:, j) * bt_b ...
                    + (A_tilde * B_tilde' * bj) ...
                    - ABtB(:, j) ...
                    - lam * sumA ...
                    - gam * ones(M, 1) );
            A(:, j) = max(newA, eps0);

            % Normalize column
            nj = norm(A(:, j));
            if nj < eps0, nj = eps0; end
            A(:, j) = A(:, j) / nj;

            % ---------- B-column update ----------
            aj = A(:, j);
            at_a = aj' * aj;
            if at_a < eps0, at_a = eps0; end

            AtA = A' * A;
            BAtA = B * AtA;

            newB = (1 / at_a) * ( (B_tilde * A_tilde' * aj) ...
                    - BAtA(:, j) ...
                    + B(:, j) * at_a );
            B(:, j) = max(newB, eps0);
        end

        % ---- Objective ----
        R = 0.5 * norm(Y - A * B', 'fro')^2 ...
            + 0.5 * lam * trace(A' * ((ones(M,1)*ones(M,1)') - eye(M)) * A);
        for ii = 1:r
            ai = A(:, ii);
            R = R + gam * (sum(ai) / max(norm(ai), eps0));
        end
        hist.obj(k)  = R;
        hist.time(k) = toc;

        % ---- Orthogonality and KKT ----
        [kA, kB, kO] = compute_kkt_li2020(Y, A, B, lam, gam, eps0);
        hist.orth(k) = kO;
        hist.kktA(k) = kA;
        hist.kktB(k) = kB;
        hist.kkt(k)  = sqrt(kA^2 + kB^2);

        if options.verbose && mod(k, 50) == 0
            fprintf('HALS-ASONMF iter %4d | obj = %.6e | orth = %.3e | kktA = %.3e | kktB = %.3e\n', ...
                k, R, kO, kA, kB);
        end

        if k > 1
            rel = abs(hist.obj(k) - hist.obj(k-1)) / max(1, abs(hist.obj(k-1)));
            if rel < options.tol, break; end
        end
    end

    hist.iters = k;
    hist.obj   = hist.obj(1:k);
    hist.orth  = hist.orth(1:k);
    hist.kktA  = hist.kktA(1:k);
    hist.kktB  = hist.kktB(1:k);
    hist.kkt   = hist.kkt(1:k);
    hist.time  = hist.time(1:k);

    % ---- Convert to W, H convention: Y ~ W * H ----
    W = A;
    H = B';
end