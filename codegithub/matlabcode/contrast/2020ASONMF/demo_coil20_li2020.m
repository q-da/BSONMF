%% run_coil20_li2020.m
% Compare HALS-ASONMF and BPL-ASONMF (Li et al. 2020) on COIL20
clear; clc; rng(0);

%% Load COIL20
load('COIL20.mat');
A_data = double(fea);
[m, n] = size(A_data);
if max(A_data(:)) > 1
    A_data = A_data / max(A_data(:));
end

% Convert to (Y, r) with the paper convention: Y is M x N (features x samples)
% Here m = features, n = samples. So Y = A_data directly.

%% Parameters
r     = 20;
lam   = 8e-6 * norm(A_data, 'fro')^2;
gam   = 0.08;
maxit = 500;
tol   = 1e-6;

% % Alternatively, test stronger sparsity
% gam = 400;

%% Run HALS-ASONMF
opts_hals = struct('lambda', lam, 'gamma', gam, 'maxit', maxit, ...
                   'tol', tol, 'verbose', true);
[W1, H1, hist1] = hals_asonmf(A_data', r, opts_hals);

%% Run BPL-ASONMF
opts_bpl  = struct('lambda', lam, 'gamma', gam, 'maxit', maxit, ...
                   'tol', tol, 'verbose', true);
[W2, H2, hist2] = bpl_asonmf(A_data', r, opts_bpl);

%% Clustering evaluation
evaluate_sonmf(W1, H1, gnd, 'HALS-ASONMF', hist1);
evaluate_sonmf(W2, H2, gnd, 'BPL-ASONMF',  hist2);

%% Figures
plot_hist(hist1, 'HALS-ASONMF');
plot_hist(hist2, 'BPL-ASONMF');


