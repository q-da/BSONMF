function nmi = compute_NMI(labels, gnd)
% Normalized mutual information
    labels = labels(:);
    gnd    = gnd(:);
    n      = numel(labels);
    uL     = unique(labels);  K = numel(uL);
    uG     = unique(gnd);     L = numel(uG);

    % Contingency table
    N = zeros(K, L);
    for i = 1:K
        for j = 1:L
            N(i,j) = sum((labels == uL(i)) & (gnd == uG(j)));
        end
    end
    N = N / n;

    pi = sum(N, 2);       % cluster marginals
    pj = sum(N, 1);       % class marginals

    % Mutual information
    MI = 0;
    for i = 1:K
        for j = 1:L
            if N(i,j) > 0
                MI = MI + N(i,j) * log(N(i,j) / (pi(i) * pj(j)));
            end
        end
    end

    % Entropies
    Hi = -sum(pi .* log(pi + eps));
    Hj = -sum(pj .* log(pj + eps));

    nmi = MI / max(sqrt(Hi * Hj), eps);
end