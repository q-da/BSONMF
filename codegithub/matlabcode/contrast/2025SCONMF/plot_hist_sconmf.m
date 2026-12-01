function plot_hist_sconmf(hist, name)
    figure('Position', [100 100 1200 400]);

    subplot(1,3,1);
    semilogy(hist.obj, 'LineWidth', 1.5);
    xlabel('Annealing step'); ylabel('Objective'); grid on;
    title([name ' : Objective']);

    subplot(1,3,2);
    plot(hist.time, hist.obj, 'LineWidth', 1.5);
    xlabel('CPU time (s)'); ylabel('Objective'); grid on;
    title([name ' : Objective vs time']);

    subplot(1,3,3);
    bar([hist.orth_final, hist.spar_final]);
    set(gca, 'XTickLabel', {'Orthogonality', 'Sparsity'});
    ylim([0 1]); grid on;
    title([name ' : Final metrics']);
end