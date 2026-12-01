%% ================ Helper functions ================
function evaluate_sonmf(W, H, gnd, name, hist)
    [~, labels0] = max(H, [], 1);  labels = labels0(:);
    nTrials = 10;
    ACC = zeros(nTrials, 1);
    NMI = zeros(nTrials, 1);
    for k = 1:nTrials
        % labels = kmeans(H', 20, 'Replicates', 1);
        res = ClusteringMeasure(gnd, labels);
        ACC(k) = res(1);
        NMI(k) = res(2);
        PUR(k) = res(3);
    end
    fprintf('\n===== %s on COIL20 =====\n', name);
    fprintf('Iterations   : %d\n', hist.iters);
    fprintf('Final obj.   : %.6e\n', hist.obj(end));
    fprintf('Orthogonality: %.3e\n', hist.orth(end));
    fprintf('KKT (A-side) : %.3e\n', hist.kktA(end));
    fprintf('KKT (B-side) : %.3e\n', hist.kktB(end));
    fprintf('KKT (total)  : %.3e\n', hist.kkt(end));
    fprintf('nnc：%.2f%%, Sparsity of W: %.2f%%\n', 100*sum(double(W~=0),"all")/(size(W,1)*size(W,2)), 100 * mean(W(:) < 1e-10));
    fprintf('AC  (mean)   : %.4f\n', mean(ACC));
    fprintf('NMI (mean)   : %.4f\n', mean(NMI));
end

