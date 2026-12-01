%% run_coil20.m
% Test the proposed spherical SONMF on COIL20
clear; clc; rng(0);

%% Load COIL20
% The dataset should be saved as a .mat file containing:
%   A: 1024 x 1440 data matrix (each column is a vectorized 32x32 image)
%   gnd: 1440 x 1 ground truth labels (1..20)
load('COIL20.mat');
A=fea;
% A=rand(size(fea,1),20)*rand(20,size(fea,2));
A = double(A);
[m, n] = size(A);

%% Parameters
r      = 20;         % number of clusters / factorization rank
lambda = 0.01;       % regularization strength
penalty = 'l1';      % 'l1', 'weighted_l1', 'elastic_net', 'l21'
maxit  = 26;
tol    = 1e-10;

%% Run algorithm
options = struct('penalty', penalty, 'lambda', lambda, ...
                 'maxit', maxit, 'tol', tol, 'verbose', true);
[W, H, hist] = sonmf_bcd(A', r, options);

%% Evaluation
[~, labels] = max(H, [], 1);
labels = labels(:);
labels =bestMap(gnd,labels);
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

fprintf('\n===== Results on COIL20 =====\n');
fprintf('Penalty      : %s\n', penalty);
fprintf('lambda       : %.4f\n', lambda);
fprintf('Iterations   : %d\n', hist.iters);
fprintf('Final obj.   : %.6e\n', hist.obj(end));
fprintf('nnc：%.2f%%, Sparsity of W: %.2f%%\n', 100*sum(double(W~=0),"all")/(size(W,1)*size(W,2)), 100 * mean(W(:) < 1e-10));
fprintf('AC           : %.4f\n', meanACC);
fprintf('NMI          : %.4f\n', meanNMI);

%% Visualization
figure('Position', [100 100 900 350]);
subplot(1,2,1);
semilogy(hist.obj, 'LineWidth', 1.5);
xlabel('Iteration'); ylabel('Objective'); grid on;
title('Objective vs iteration');

subplot(1,2,2);
plot(hist.time, hist.obj, 'LineWidth', 1.5);
xlabel('CPU time (s)'); ylabel('Objective'); grid on;
title('Objective vs CPU time');


fprintf('KKT (W-side) : %.3e\n', hist.kktW(end));
fprintf('KKT (H-side) : %.3e\n', hist.kktH(end));
fprintf('KKT (total)  : %.3e\n', hist.kkt(end));
fprintf('Cons  : %.2f\n', norm((H*H'-diag(diag(H*H')))/norm(H*H','fro'),'fro'));%Constraint error of orthogonality

norm(A'-W*H,'fro')/norm(A,'fro')

norm((H*H'-diag(diag(H*H')))/norm(H*H','fro'),'fro')

figure('Position', [100 100 1200 400]);

subplot(1,3,1);
semilogy(hist.obj, 'LineWidth', 1.5);
xlabel('Iteration'); ylabel('Objective'); grid on;
title('Objective');

subplot(1,3,2);
semilogy(hist.kktW, 'LineWidth', 1.5); hold on;
semilogy(hist.kktH, 'LineWidth', 1.5);
semilogy(hist.kkt,  'k--', 'LineWidth', 1.5);
xlabel('Iteration'); ylabel('KKT violation'); grid on;
legend('W-side', 'H-side', 'total', 'Location', 'best');
title('KKT violation');

subplot(1,3,3);
plot(hist.time, hist.kkt, 'LineWidth', 1.5);
xlabel('CPU time (s)'); ylabel('KKT violation'); grid on;
title('KKT violation vs time');