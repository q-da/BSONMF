%% run_coil20_sconmf.m
% Compare SCONMF (Basiri et al. 2025) on COIL20
clear; clc; rng(0);

%% Load COIL20
load('COIL20.mat');
A_data = double(fea);
[m, n] = size(A_data);
if max(A_data(:)) > 1
    A_data = A_data / max(A_data(:));
end

%% Parameters
k       = 20;              % number of features / clusters
c_bar   = ceil(0.35 * n);  % capacity upper bound per feature
beta0   = 0.01;
beta_max= 50;
zeta    = 1.2;
max_iter_beta = 10;
tol     = 1e-6;

opts = struct('beta0', beta0, 'beta_max', beta_max, 'zeta', zeta, ...
              'max_iter_beta', max_iter_beta, 'tol', tol, 'verbose', true);

%% Run SCONMF-MEP
[W, H, hist] = sconmf_mep(A_data', k, c_bar, opts);

%% Evaluation
evaluate_sconmf(W, H, gnd, 'SCONMF-MEP (Basiri 2025)', hist, A_data');

%% Figures
plot_hist_sconmf(hist, 'SCONMF-MEP');




