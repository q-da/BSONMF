function L = build_graph_laplacian(X, k)
% BUILD_GRAPH_LAPLACIAN  k-NN graph Laplacian
%
%   X: m x n data matrix (each column is a sample)
%   k: number of nearest neighbors (default 5)
%
%   L = D - Wg, where Wg is the symmetric k-NN affinity matrix.

    if nargin < 2, k = 5; end
    n = size(X, 2);

    % Pairwise squared distances
    D2 = pdist2(X', X', 'squaredeuclidean');

    % k-NN graph
    [~, idx] = sort(D2, 2, 'ascend');
    Wg = zeros(n, n);
    for i = 1:n
        Wg(i, idx(i, 2:k+1)) = 1;
    end
    Wg = max(Wg, Wg');

    % Remove self-loops
    Wg(1:n+1:end) = 0;

    % Laplacian
    Dg = diag(sum(Wg, 2));
    L  = Dg - Wg;
end