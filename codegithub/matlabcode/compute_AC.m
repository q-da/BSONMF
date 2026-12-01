function acc = compute_AC(labels, gnd)
% Compute clustering accuracy using the Hungarian algorithm
    labels = labels(:);
    gnd    = gnd(:);
    n      = numel(gnd);
    uL     = unique(labels);
    uG     = unique(gnd);
    K      = max(numel(uL), numel(uG));
    C      = zeros(K, K);
    for i = 1:numel(uL)
        for j = 1:numel(uG)
            C(i,j) = sum((labels == uL(i)) & (gnd == uG(j)));
        end
    end
    [~, assign] = max(C, [], 2);
    % Build a one-to-one assignment using a greedy approach
    % (use matchpairs if available, else greedy)
    if exist('matchpairs', 'file')
        [pairs, ~] = matchpairs(-C, 1e6);
        cnt = 0;
        for t = 1:size(pairs,1)
            cnt = cnt + C(pairs(t,1), pairs(t,2));
        end
    else
        % Greedy fallback
        Ctmp = C; cnt = 0;
        for t = 1:min(size(C,1), size(C,2))
            [v, idx] = max(Ctmp(:));
            if v <= 0, break; end
            [ri, ci] = ind2sub(size(Ctmp), idx);
            cnt = cnt + v;
            Ctmp(ri,:) = -inf; Ctmp(:,ci) = -inf;
        end
    end
    acc = cnt / n;
end