function plot_hist(hist, name)
    figure('Position', [100 100 1400 400]);
    subplot(1,4,1);
    semilogy(hist.obj, 'LineWidth', 1.5);
    xlabel('Iteration'); ylabel('Objective'); grid on;
    title([name ' : Objective']);

    subplot(1,4,2);
    semilogy(hist.orth, 'LineWidth', 1.5);
    xlabel('Iteration'); ylabel('Orthogonality'); grid on;
    title([name ' : Orthogonality']);

    subplot(1,4,3);
    semilogy(hist.kktA, 'LineWidth', 1.5); hold on;
    semilogy(hist.kktB, 'LineWidth', 1.5);
    semilogy(hist.kkt,  'k--', 'LineWidth', 1.5);
    xlabel('Iteration'); ylabel('KKT violation'); grid on;
    legend('A-side', 'B-side', 'total', 'Location', 'best');
    title([name ' : KKT']);

    subplot(1,4,4);
    plot(hist.time, hist.kkt, 'LineWidth', 1.5);
    xlabel('CPU time (s)'); ylabel('KKT violation'); grid on;
    title([name ' : KKT vs time']);
end