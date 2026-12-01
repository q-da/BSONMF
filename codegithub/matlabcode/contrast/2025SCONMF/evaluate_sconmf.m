function evaluate_sconmf(W, H, gnd, name, hist, X)
    % ONMF-native clustering: argmax over rows of H
    [~, labels] = max(H, [], 1);
    labels = labels(:);

    % Optional K-means (commented out by default)
    % labels = kmeans(H', 20, 'Replicates', 1);

    res = ClusteringMeasure(gnd, labels);
    ACC = res(1);
    NMI = res(2);
    PUR = res(3);

    % Reconstruction error
    E = norm(X - W*H, 'fro') / norm(X, 'fro');

    % Orthogonality (relative to HH')
    HHt = H * H';
    off_diag = HHt - diag(diag(HHt));
    O = 1 - norm(off_diag, 'fro') / max(norm(HHt, 'fro'), 1e-12);

    % Sparsity of H and W
    S_H = 1 - sum(H(:) ~= 0) / (size(H,1) * size(H,2));
    S_W = sum(W(:) < 1e-10) / numel(W);

    fprintf('\n===== %s on COIL20 =====\n', name);
    fprintf('Iterations   : %d\n', hist.iters);
    fprintf('Final obj.   : %.6e\n', hist.obj(end));
    fprintf('Recon. error : %.4f\n', E);
    fprintf('Orthogonality: %.4f\n', O);
    fprintf('Sparsity (H) : %.2f%%\n', 100*S_H);
    fprintf('nnc：%.2f%%, Sparsity (W) : %.2f%%\n', 100*sum(double(W~=0),"all")/(size(W,1)*size(W,2)), 100*S_W);
    fprintf('KKT (W-side) : %.3e\n', hist.kktW);
    fprintf('KKT (H-side) : %.3e\n', hist.kktH);
    fprintf('KKT (capacity): %.3e\n', hist.kktCap);
    fprintf('KKT (orth)   : %.3e\n', hist.kktOrth);
    fprintf('KKT (total)  : %.3e\n', hist.kkt);
    fprintf('AC           : %.4f\n', ACC);
    fprintf('NMI          : %.4f\n', NMI);
    fprintf('PUR          : %.4f\n', PUR);
end