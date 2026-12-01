%% run_coil20_sjsonmf.m
% Compare SJSONMF (Zhang et al. 2023) on COIL20
clear; clc; rng(0);

%% Load COIL20
load('COIL20.mat');
A_data = double(fea);
[m, n] = size(A_data);
if max(A_data(:)) > 1
    A_data = A_data / max(A_data(:));
end

%% Parameters
r        = 20;
s        = 20;              % sparsity level (number of nonzero rows of H)
lambda   = 0.01;
knn      = 5;
maxit    = 500;
tol      = 1e-5;

L = build_graph_laplacian(A_data, knn);

opts = struct('lambda', lambda, 'tau1', 0.1, 'tau2', 0.1, ...
              'maxit', maxit, 'tol', tol, 'verbose', true);

%% Run SJSONMF
[W, H, hist] = sjsonmf_panls(A_data, r, s, L, opts);

%% Evaluation
evaluate_sonmf(W, H, gnd, 'SJSONMF (Zhang 2023)', hist);

%% Figures
plot_hist_sjsonmf(hist, 'SJSONMF');


%% ================ Helper functions ================
function evaluate_sonmf(W, H, gnd, name, hist)
    % ONMF-native clustering: argmax over rows of H
    [~, labels] = max(H, [], 1);
    labels = labels(:);

    % Optional K-means (commented out by default)
    % labels = kmeans(H', 20, 'Replicates', 1);

    res = ClusteringMeasure(gnd, labels);
    ACC = res(1);
    NMI = res(2);
    PUR = res(3);

    fprintf('\n===== %s on COIL20 =====\n', name);
    fprintf('Iterations   : %d\n', hist.iters);
    fprintf('Final obj.   : %.6e\n', hist.obj(end));
    fprintf('Orthogonality: %.3e\n', hist.orth(end));
    fprintf('KKT (W-side) : %.3e\n', hist.kktW(end));
    fprintf('KKT (H-side) : %.3e\n', hist.kktH(end));
    fprintf('KKT (total)  : %.3e\n', hist.kkt(end));
    fprintf('nnz ratio    : %.2f%%\n', 100 * sum(double(W~=0), "all") / numel(W));
    fprintf('Sparsity of W: %.2f%%\n', 100 * mean(W(:) < 1e-10));
    fprintf('AC           : %.4f\n', ACC);
    fprintf('NMI          : %.4f\n', NMI);
    fprintf('PUR          : %.4f\n', PUR);
end

function plot_hist_sjsonmf(hist, name)
    figure('Position', [100 100 1500 400]);

    subplot(1,5,1);
    semilogy(hist.obj, 'LineWidth', 1.5);
    xlabel('Iteration'); ylabel('Objective'); grid on;
    title([name ' : Objective']);

    subplot(1,5,2);
    plot(hist.orth, 'LineWidth', 1.5);
    xlabel('Iteration'); ylabel('Orthogonality'); grid on;
    title([name ' : Orthogonality']);

    subplot(1,5,3);
    plot(100*hist.spar, 'LineWidth', 1.5);
    xlabel('Iteration'); ylabel('Sparsity (%)'); grid on;
    title([name ' : W sparsity']);

    subplot(1,5,4);
    semilogy(hist.kktW, 'LineWidth', 1.5); hold on;
    semilogy(hist.kktH, 'LineWidth', 1.5);
    semilogy(hist.kkt,  'k--', 'LineWidth', 1.5);
    xlabel('Iteration'); ylabel('KKT violation'); grid on;
    legend('W-side', 'H-side', 'total', 'Location', 'best');
    title([name ' : KKT']);

    subplot(1,5,5);
    plot(hist.time, hist.kkt, 'LineWidth', 1.5);
    xlabel('CPU time (s)'); ylabel('KKT violation'); grid on;
    title([name ' : KKT vs time']);
end