%% run_coil20_dai.m
% Compare Dai et al. (2018) SONMF on COIL20
clear; clc; rng(0);

%% Load COIL20
% The .mat file should contain:
%   A   : 1024 x 1440 nonnegative data matrix
%   gnd : 1440 x 1 ground truth labels (1..20)
if ~exist('COIL20.mat', 'file')
    error('COIL20.mat not found. Please provide the dataset.');
end
load('COIL20.mat');
A = double(fea);
[m, n] = size(A);

% Normalize data to [0,1] if necessary
if max(A(:)) > 1
    A = A / max(A(:));
end

%% Parameters
r       = 20;         % number of clusters
alpha   = 0.01;       % L1 regularization parameter
maxit   = 300;
tol     = 1e-6;

%% Run Dai et al. SONMF
options = struct('alpha', alpha, 'maxit', maxit, 'tol', tol, 'verbose', true);
[W, H, hist] = sonmf_dai2018(A', r, options);

%% Clustering evaluation
[~, labels] = max(H, [], 1);
labels = labels(:);
for k4=1:10
    % labels = kmeans(H',r);
    % labels =bestMap(gnd,labels);
    result = ClusteringMeasure(gnd,labels);
    NMI(k4)=result(2);
    ACC(k4)=result(1);
    PUR(k4)=result(3);
end
meanNMI=mean(mean( NMI));
meanACC=mean(mean(ACC));
meanPUR=mean(mean(PUR));
 stdMIGNT=std2( missing);
 stdACGNT=std2(ACC);
 stdPUR=std2(PUR);

fprintf('\n===== Dai et al. SONMF on COIL20 =====\n');
fprintf('alpha        : %.4f\n', alpha);
fprintf('Iterations   : %d\n', hist.iters);
fprintf('Final obj.   : %.6e\n', hist.obj(end));
fprintf('Orthogonality: %.3e\n', hist.orth(end));
fprintf('KKT (W-side) : %.3e\n', hist.kktW(end));
fprintf('KKT (H-side) : %.3e\n', hist.kktH(end));
fprintf('KKT (total)  : %.3e\n', hist.kkt(end));
fprintf('nnc：%.2f%%, Sparsity of W: %.2f%%\n', 100*sum(double(W~=0),"all")/(size(W,1)*size(W,2)), 100 * mean(W(:) < 1e-10));
fprintf('AC           : %.4f\n', meanACC);
fprintf('NMI          : %.4f\n', meanNMI);

figure('Position', [100 100 1400 400]);

subplot(1,4,1);
semilogy(hist.obj, 'LineWidth', 1.5);
xlabel('Iteration'); ylabel('Objective'); grid on;
title('Objective');

subplot(1,4,2);
semilogy(hist.orth, 'LineWidth', 1.5);
xlabel('Iteration'); ylabel('Orthogonality'); grid on;
title('Orthogonality');

subplot(1,4,3);
semilogy(hist.kktW, 'LineWidth', 1.5); hold on;
semilogy(hist.kktH, 'LineWidth', 1.5);
semilogy(hist.kkt,  'k--', 'LineWidth', 1.5);
xlabel('Iteration'); ylabel('KKT violation'); grid on;
legend('W-side', 'H-side', 'total', 'Location', 'best');
title('KKT violation');

subplot(1,4,4);
plot(hist.time, hist.kkt, 'LineWidth', 1.5);
xlabel('CPU time (s)'); ylabel('KKT violation'); grid on;
title('KKT vs time');