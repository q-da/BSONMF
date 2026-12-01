function W = update_W_pep(X, H, W, tau1, lam, L)
% UPDATE_W_PEP  Solve the W-subproblem using a practical exact-penalty scheme
%
%   min_W l(W) := f(W,H) + tau1/2*||W - W_old||_F^2
%   s.t. W >= 0, W'*W = I_r
%
% We use a projected gradient scheme on the manifold OB_+ (unit column
% norms and nonnegativity), followed by an orthogonal projection.

    W_old = W;
    [m, r] = size(W);

    % Gradient of l(W)
    G = (W*H - X)*H' + tau1*(W - W_old);

    % Lipschitz constant estimate
    L_W = norm(H*H', 2) + tau1;
    step = 1 / max(L_W, 1e-12);

    % Gradient step
    Wn = W - step * G;

    % Project to nonnegative orthant
    Wn = max(Wn, 0);

    % Orthogonal projection: Wn = U*V' where Wn = U*S*V'
    [U, ~, V] = svd(Wn, 'econ');
    Wn = U * V';

    % Re-project to nonnegativity and renormalize columns
    Wn = max(Wn, 0);
    nrm = vecnorm(Wn, 2, 1);
    nrm(nrm < 1e-12) = 1;
    W = Wn ./ nrm;
end