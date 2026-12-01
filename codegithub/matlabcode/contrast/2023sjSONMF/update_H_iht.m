function H = update_H_iht(X, W, H, s, tau2, lam, L)
% UPDATE_H_IHT  H-subproblem via projected gradient with hard thresholding
%
%   min_H q(H) := f(W,H) + tau2/2*||H - H_old||_F^2
%   s.t. H >= 0, ||H||_{2,0} <= s

    H_old = H;
    [~, n] = size(H);

    % Gradient
    G = W'*(W*H - X) + 2*lam*H*L + tau2*(H - H_old);

    % Lipschitz constant estimate
    L_H = norm(W'*W, 2) + tau2 + 2*lam*norm(L, 2);
    rho0 = 1 / max(L_H, 1e-12);

    % Backtracking line search
    beta = 0.5;
    rho  = rho0;
    for it = 1:50
        Hn = max(H - rho * G, 0);
        Hn = project_row_sparse(Hn, s);
        if q_value(X, W, Hn, tau2, H_old, lam, L) <= ...
           q_value(X, W, H,  tau2, H_old, lam, L) - (rho/2)*norm(Hn - H, 'fro')^2
            break;
        end
        rho = rho * beta;
    end
    H = Hn;
end

function q = q_value(X, W, H, tau2, H_old, lam, L)
    q = 0.5*norm(X - W*H, 'fro')^2 + lam*trace(H*L*H') ...
        + (tau2/2)*norm(H - H_old, 'fro')^2;
end

function Hp = project_row_sparse(H, s)
% PROJECT_ROW_SPARSE  Keep the s rows with largest L2 norms
    rn = vecnorm(H, 2, 2);
    [~, ord] = sort(rn, 'descend');
    keep = false(size(rn));
    keep(ord(1:min(s, numel(rn)))) = true;
    Hp = H .* keep;
end