function [W, H, hist] = bpl_asonmf(Y, r, options)
% BPL_ASONMF  Block Prox-Linear for sparse orthogonal NMF
%
%   Reference:
%   W. Li, J. Li, X. Liu, L. Dong, "Two fast vector-wise update algorithms
%   for orthogonal nonnegative matrix factorization with sparsity constraint",
%   J. Comput. Appl. Math. 375 (2020) 112785.
%
%   See hals_asonmf for input/output conventions.

    if ~isfield(options, 'lambda'),   options.lambda = 8e-6 * norm(Y,'fro')^2; end
    if ~isfield(options, 'gamma'),    options.gamma = 0.08;        end
    if ~isfield(options, 'eps'),      options.eps = 1e-6;          end
    if ~isfield(options, 'delta'),    options.delta = 0.5;         end
    if ~isfield(options, 'maxit'),    options.maxit = 500;         end
    if ~isfield(options, 'tol'),      options.tol = 1e-6;          end
    if ~isfield(options, 'verbose'),  options.verbose = false;     end

    lam  = options.lambda;
    gam  = options.gamma;
    eps0 = options.eps;
    da   = options.delta;
    [M, N] = size(Y);

    % ---- Low-rank approximation ----
    [U, S, V] = svds(Y, r);
    A_tilde = U * S;
    B_tilde = V;

    % ---- Initialization ----
    A = rand(M, r);  A = max(A, eps0);  A = A ./ vecnorm(A, 2, 1);
    B = rand(N, r);  B = max(B, eps0);

    % Extrapolation variables
    A_old = A;    A_new = A;
    t_old = 1;

    hist.obj  = zeros(options.maxit, 1);
    hist.orth = zeros(options.maxit, 1);
    hist.kktA = zeros(options.maxit, 1);
    hist.kktB = zeros(options.maxit, 1);
    hist.kkt  = zeros(options.maxit, 1);
    hist.time = zeros(options.maxit, 1);
    tic;

    for k = 1:options.maxit
        ord = randperm(r);

        % Update t_k
        t_new = 0.5 * (1 + sqrt(1 + 4 * t_old^2));
        omega_bar = (t_old - 1) / t_new;

        for idx = 1:r
            j = ord(idx);

            % ---- A-column update ----
            bj = B(:, j);
            btb = bj' * bj;  if btb < eps0, btb = eps0; end
            L_a = btb;        % Lipschitz constant of gradient
            La_k = max(L_a, eps0);

            % Extrapolation
            if k == 1
                a_hat = A(:, j);
            else
                omega = min(omega_bar + 1, ...
                            da * sqrt(La_k / max(La_k, eps0) + 1));
                omega = max(omega, 0);
                a_hat = A_old(:, j) + omega * (A(:, j) - A_old(:, j));
            end

            % Gradient of smooth part at a_hat
            Yr_b = A_tilde * (B_tilde' * bj) ...
                   - A * (B' * bj) + A(:, j) * btb;
            grad_f = a_hat * btb - Yr_b;

            % Sum_{i != j} a_i
            sumA = sum(A, 2) - A(:, j);

            % Proximal step
            step = (1 / La_k) * (grad_f + lam * sumA + gam * ones(M, 1));
            A(:, j) = max(a_hat - step, eps0);

            % Normalize
            nj = norm(A(:, j)); if nj < eps0, nj = eps0; end
            A(:, j) = A(:, j) / nj;

            % ---- B-column update ----
            aj = A(:, j);
            ata = aj' * aj;  if ata < eps0, ata = eps0; end
            L_b = ata;

            Yt_a = B_tilde * (A_tilde' * aj) ...
                   - B * (A' * aj) + B(:, j) * ata;
            grad_b = B(:, j) * ata - Yt_a;

            B(:, j) = max(B(:, j) - (1 / L_b) * grad_b, eps0);
        end

        % Save for extrapolation
        A_old = A_new;
        A_new = A;
        t_old = t_new;

        % ---- Objective ----
        R = 0.5 * norm(Y - A * B', 'fro')^2 ...
            + 0.5 * lam * trace(A' * ((ones(M,1)*ones(M,1)') - eye(M)) * A);
        for ii = 1:r
            ai = A(:, ii);
            R = R + gam * (sum(ai) / max(norm(ai), eps0));
        end
        hist.obj(k)  = R;
        hist.time(k) = toc;

        [kA, kB, kO] = compute_kkt_li2020(Y, A, B, lam, gam, eps0);
        hist.orth(k) = kO;
        hist.kktA(k) = kA;
        hist.kktB(k) = kB;
        hist.kkt(k)  = sqrt(kA^2 + kB^2);

        if options.verbose && mod(k, 50) == 0
            fprintf('BPL-ASONMF iter %4d | obj = %.6e | orth = %.3e | kktA = %.3e | kktB = %.3e\n', ...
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

    W = A;
    H = B';
end