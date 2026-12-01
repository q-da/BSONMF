function [H_hard, j_idx] = hard_assignment_capacity(X, W, c_bar)
% HARD_ASSIGNMENT_CAPACITY  Assign each sample to one feature with capacity
%
%   Each sample is assigned to the nearest feature, but no feature can
%   receive more than c_bar_j samples. Excess samples are reassigned to
%   the next nearest feature with available capacity.

    [d, n] = size(X);
    k = size(W, 2);

    % Distance matrix
    D2 = zeros(k, n);
    for j = 1:k
        diff = X - W(:, j);
        D2(j, :) = sum(diff.^2, 1);
    end

    % Sort distances for each sample
    [sorted_D2, sorted_idx] = sort(D2, 1, 'ascend');

    % Current assignment and capacity usage
    j_idx = zeros(1, n);
    cap_used = zeros(1, k);
    assigned = false(1, n);

    % Greedy assignment: iterate over samples sorted by their nearest distance
    % (optional, but helps to satisfy capacity)
    [~, sample_order] = sort(sorted_D2(1, :), 'ascend');

    for ii = 1:n
        i = sample_order(ii);
        for rank = 1:k
            j = sorted_idx(rank, i);
            if cap_used(j) < c_bar(j)
                j_idx(i) = j;
                cap_used(j) = cap_used(j) + 1;
                assigned(i) = true;
                break;
            end
        end
        if ~assigned(i)
            % Fallback: assign to least loaded feature
            [~, j] = min(cap_used ./ c_bar);
            j_idx(i) = j;
            cap_used(j) = cap_used(j) + 1;
        end
    end

    % Build hard assignment matrix
    H_hard = zeros(k, n);
    for i = 1:n
        H_hard(j_idx(i), i) = 1;
    end
end