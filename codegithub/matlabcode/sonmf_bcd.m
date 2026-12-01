function [W, H, hist] = sonmf_bcd(A, r, options)
% SONMF_BCD  Block coordinate descent for spherically constrained SONMF
%
%   min_{W>=0, ||W_{:,i}||=1, H in C_comb} 0.5*||A - W H||_F^2 + lambda*R(W)
%
% Inputs:
%   A       - m x n nonnegative data matrix
%   r       - factorization rank
%   options - struct with fields:
%       .penalty  : 'l1' | 'weighted_l1' | 'elastic_net' | 'l21'
%       .lambda   : regularization parameter
%       .lambda2  : second parameter for elastic net (default 0)
%       .Wweights : m x r weights for weighted_l1 (default ones)
%       .maxit    : maximum iterations (default 200)
%       .tol      : tolerance on relative change of objective (default 1e-6)
%       .verbose  : print progress (default false)
%
% Outputs:
%   W, H    - factor matrices
%   hist    - struct with objective history, timing, and iteration count

     if ~isfield(options, 'penalty'),    options.penalty = 'l1';       end
    if ~isfield(options, 'lambda'),     options.lambda = 0.01;        end
    if ~isfield(options, 'lambda2'),    options.lambda2 = 0;          end
    if ~isfield(options, 'maxit'),      options.maxit = 200;          end
    if ~isfield(options, 'tol'),        options.tol = 1e-6;           end
    if ~isfield(options, 'verbose'),    options.verbose = false;      end

    [m, n] = size(A);
    lam    = options.lambda;

    % ---- Initialization ----
    R_init = rand(n, r);
    W = A * R_init;
    W = W ./ max(vecnorm(W, 2, 1), 1e-12);
    H = rand(r, n);

    % 修复 Bug 2：如果使用 weighted_l1 且未提供权重，在 options 中生成并保存
    if strcmpi(options.penalty, 'weighted_l1')
        if ~isfield(options, 'Wweights')
            options.Wweights = rand(m, r);
        end
        Ww = options.Wweights;
    end

    % ---- History ----
    hist.obj  = zeros(options.maxit, 1);
    hist.time = zeros(options.maxit, 1);
    hist.kktW = zeros(options.maxit, 1);
    hist.kktH = zeros(options.maxit, 1);
    hist.kkt  = zeros(options.maxit, 1);
    tic;

    for k = 1:options.maxit
        % =============== H-block ===============
        G = W' * A;
        G = max(G, 0);
        [~, p_star] = max(G, [], 1);
        H = zeros(r, n);
        lin_idx = sub2ind([r, n], p_star, 1:n);
        H(lin_idx) = G(lin_idx);

        % =============== W-block ===============
        switch lower(options.penalty)
            case 'l1'
                W = update_W_l1(A, H, W, lam);
            case 'weighted_l1'
                W = update_W_weighted_l1(A, H, W, lam, Ww);
            case 'elastic_net'
                W = update_W_l1(A, H, W, lam); 
            case 'l21'
                W = update_W_l21(A, H, W, lam);
            otherwise
                error('Unknown penalty: %s', options.penalty);
        end

        % =============== Objective ===============
        % 修复 Bug 1：把正则项的值存在 reg_val 中，避免覆盖 R_init
        reg_val = compute_penalty(W, options);
        obj = 0.5 * norm(A - W*H, 'fro')^2 + lam * reg_val;
        hist.obj(k)  = obj;
        hist.time(k) = toc;

        % =============== KKT violation ===============
        [kW, kH] = compute_kkt_violation(A, W, H, options);
        hist.kktW(k) = kW;
        hist.kktH(k) = kH;
        hist.kkt(k)  = sqrt(kW^2 + kH^2);

        if options.verbose && mod(k, 10) == 0
            fprintf('iter %4d | obj = %.6e | kkt = %.3e (W: %.3e, H: %.3e) | time = %.2fs\n', ...
                k, obj, hist.kkt(k), kW, kH, hist.time(k));
        end

        % =============== Stopping Criterion ===============
        if k > 1
            % 计算目标函数的相对变化率 (标准做法)
            rel = abs(hist.obj(k) - hist.obj(k-1)) / max(1, abs(hist.obj(k-1)));
            rel1 = abs(hist.kkt(k) - hist.kkt(k-1)) / max(1, abs(hist.kkt(k-1)));
            % 建议：KKT 不用强制要求这么高，可以单独作为一个记录指标。
            % 如果你想强求 KKT < tol，也会导致跑满迭代，建议改为 1e-4 或者直接去掉。
            if rel < options.tol && rel1 < 1e-10
                break;
            end
        end
    end

    hist.iters = k;
    hist.obj   = hist.obj(1:k);
    hist.time  = hist.time(1:k);
    hist.kktW  = hist.kktW(1:k);
    hist.kktH  = hist.kktH(1:k);
    hist.kkt   = hist.kkt(1:k);
end


%% ================== W-block update: elementwise l1 ==================
function W = update_W_l1(A, H, W, lam)
% UPDATE_W_L1  Update W for elementwise l1 penalty.
%
%   Solves  min_{w>=0, ||w||=1} c_j' * w  with
%       c_j = lam * ones - A * h_j,
%   where the identity R_j * h_j = A * h_j follows from the row
%   orthogonality of H (i.e., H * H' is diagonal).
%
%   The solution is  w_j* = (A*h_j - lam)_+ / || (A*h_j - lam)_+ ||.
%   When the positive part vanishes, w_j* = e_i with
%   i = argmax_i (A*h_j)_i.

    [m, r] = size(W);

    % Single matrix multiplication replaces r residual computations.
    AH = A * H';                 % m x r, AH(:,j) = A * h_j

    % Positive part of (A*h_j - lam) for every column at once.
    C = AH - lam;
    C = max(C, 0);               % componentwise positive part

    % Columnwise L2 norms.
    nrm = vecnorm(C, 2, 1);      % 1 x r

    % Normalize, handling degenerate columns.
    for j = 1:r
        if nrm(j) > 1e-12
            W(:,j) = C(:,j) / nrm(j);
        else
            % Degenerate case: all (A*h_j)_i <= lam.
            [~, imax] = max(AH(:,j));
            W(:,j) = 0;
            W(imax, j) = 1;
        end
    end
end

%% ============= W-block update: weighted l1 =============
function W = update_W_weighted_l1(A, H, W, lam, Ww)
% UPDATE_W_WEIGHTED_L1  Update W for weighted l1 penalty.
%
%   R(W) = sum_{i,j} w_{ij} * W_{ij}.
%   Column subproblem:  min_{w>=0, ||w||=1} (lam*Ww(:,j) - A*h_j)' * w.
%   Solution: w_j* = (A*h_j - lam*Ww(:,j))_+ / || ... ||.

    [m, r] = size(W);
    AH = A * H';
    C  = AH - lam * Ww;
    C  = max(C, 0);
    nrm = vecnorm(C, 2, 1);
    for j = 1:r
        if nrm(j) > 1e-12
            W(:,j) = C(:,j) / nrm(j);
        else
            [~, imax] = max(AH(:,j));
            W(:,j) = 0;
            W(imax, j) = 1;
        end
    end
end
%%%%%%%%%%%%%%%%%%%%%%%%update_W_elastic_net
function W = update_W_elastic_net(A, H, W, lam1, lam2)
% UPDATE_W_ELASTIC_NET  Update W for elastic net penalty.
%
%   R(W) = lam1 * sum(W) + lam2 * ||W||_F^2.
%   On the unit sphere, lam2 * ||W||_F^2 = lam2 * r is constant, so the
%   column subproblem is identical to the elementwise l1 case with lam1.

    W = update_W_l1(A, H, W, lam1);
end

%% ============= W-block update: rowwise l21 (proximal gradient) =============
function W = update_W_l21(A, H, W, lam)
    % One proximal gradient step + projection to nonnegative unit sphere
    % Step size: 1 / L, where L = ||H H'||_2
    L  = norm(H * H', 2);
    eta = 1 / max(L, 1e-12);

    G = (W * H - A) * H';        % gradient of 0.5*||A - W H||_F^2
    Z = W - eta * G;

    % Rowwise soft-thresholding
    row_norms = vecnorm(Z, 2, 2);
    scales    = max(0, 1 - eta * lam ./ max(row_norms, 1e-12));
    Z = Z .* scales;

    % Project each column to nonnegative unit sphere
    Z = max(Z, 0);
    col_norms = vecnorm(Z, 2, 1);
    col_norms(col_norms < 1e-12) = 1;
    W = Z ./ col_norms;
end


%% ================== Penalty evaluation ==================
function R = compute_penalty(W, options)
    switch lower(options.penalty)
        case 'l1'
            R = sum(W(:));
        case 'weighted_l1'
            if isfield(options, 'Wweights')
                R = sum(sum(options.Wweights .* W));
            else
                R = sum(W(:));
            end
        case 'elastic_net'
            % 弹性网：R(W) = ||W||_1 + (lambda2/lambda) * ||W||_F^2
            % 这样主函数中的 lam * R(W) 才会正确变成 lam * ||W||_1 + lambda2 * ||W||_F^2
            if options.lambda > 1e-12
                R = sum(W(:)) + (options.lambda2 / options.lambda) * norm(W, 'fro')^2;
            else
                R = sum(W(:));
            end
        case 'l21'
            R = sum(vecnorm(W, 2, 2));
        otherwise
            R = 0;
    end
end

function [violW, violH] = compute_kkt_violation(A, W, H, options)
% COMPUTE_KKT_VIOLATION  Measure KKT violation for the spherically
% constrained SONMF problem.
%
%   The KKT conditions decompose into a W-side and an H-side.
%
%   W-side: For each column j of W, let S_j = {i : W(i,j) > 0}. Then
%       grad_W(:,j) + mu_j * W(:,j) = 0   on S_j,
%       grad_W(:,j) >= 0                  on S_j^c,
%   where grad_W = (W*H - A)*H' + lambda * subgrad_R(W).
%   The violation is the norm of the tangential residual plus the norm
%   of the negative components on the inactive set.
%
%   H-side: For each entry H(p,j),
%       g_H(p,j) = 0     if H(p,j) > 0,
%       g_H(p,j) >= 0    if H(p,j) = 0,
%   where g_H = W' * (W*H - A). The violation is the norm of these
%   residuals.

    lam = options.lambda;
    [m, r] = size(W);
    n      = size(H, 2);
    tol    = 1e-12;

    % ---- W-side (保持不变) ----
    Grad_W = (W*H - A) * H';
    Grad_W = Grad_W + lam * subgrad_R(W, options);

    violW = 0;
    for j = 1:r
        S = W(:,j) > tol;
        g = Grad_W(:,j);
        if any(S)
            wS = W(S,j);
            gS = g(S);
            mu = -(gS' * wS) / max(wS' * wS, tol);
            tang = gS + mu * wS;
            violW = violW + norm(tang)^2;
        end
        if any(~S)
            violW = violW + norm(min(g(~S), 0))^2;
        end
    end
    violW = sqrt(violW);

    % ---- H-side (修正后) ----
    g_H = W' * (W*H - A);
    violH = 0;
    for j = 1:n
        for p = 1:r
            if H(p,j) > tol
                % 只有在非零元处，才要求梯度为0 (相当于等式约束)
                violH = violH + g_H(p,j)^2;
            end
            % 零元处不需要判断，因为法锥完全吸收了它
        end
    end
    violH = sqrt(violH);
end


function S = subgrad_R(W, options)
% SUBGRAD_R  A representative subgradient of R at W (nonneg orthant).
%   For l1 and weighted_l1 we return the subgradient with value 1 (or w_ij)
%   on the support and 0 on the zero set.
%   For elastic_net we add the smooth gradient of the l2 term.
%   For l21 we return the rowwise normalized subgradient.

    [m, r] = size(W);
    tol = 1e-12;

    switch lower(options.penalty)
        case 'l1'
            S = double(W > tol);
        case 'weighted_l1'
            if isfield(options, 'Wweights')
                S = options.Wweights .* double(W > tol);
            else
                S = double(W > tol);
            end
        case 'elastic_net'
            S = double(W > tol) + 2 * options.lambda2 * W;
        case 'l21'
            row_norms = vecnorm(W, 2, 2);
            S = zeros(m, r);
            for i = 1:m
                if row_norms(i) > tol
                    S(i,:) = W(i,:) / row_norms(i);
                end
            end
        otherwise
            S = zeros(m, r);
    end
end