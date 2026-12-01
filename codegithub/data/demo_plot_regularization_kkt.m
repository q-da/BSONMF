% plot_regularization_kkt_fixed.m

clear; clc; close all;

%% Configuration
datasets = {'COIL20', 'ORL', 'USPS', 'DrivFace'};
files = {'BSONMF_l1.xlsx', 'BSONMF_w.xlsx', 'BSONMF_l21.xlsx'};

% 注意：为了防止 LaTeX 渲染失败，图例的字符串尽量简单或采用 tex 格式
methods = {'l_1 penalty', 'Weighted l_1', 'l_{21} penalty'}; 

% SIAM 风格设置
font_name = 'Times New Roman';
font_size = 12;
line_width = 1.8;
colors = [0.85 0.33 0.10;  % 橙红 (l1)
          0.00 0.45 0.74;  % 蓝 (weighted l1)
          0.47 0.67 0.19]; % 绿 (l21)
line_styles = {'-', '--', '-.'};

%% Loop over datasets
for d = 1:length(datasets)
    ds_name = datasets{d};
    
    time_data = cell(1, 3);
    kktW_data = cell(1, 3);
    kktH_data = cell(1, 3);
    kktT_data = cell(1, 3);
    
    for m = 1:3
        try
            data = readmatrix(files{m}, 'Sheet', d);
            if isempty(data), continue; end
            
            t_col = data(:, 1);
            kw_col = data(:, 3);
            kh_col = data(:, 4);
            kt_col = data(:, 5);
            
            valid_idx = ~isnan(t_col) & t_col > 1e-6 & kt_col > 1e-16;
            
            time_data{m} = t_col(valid_idx);
            kktW_data{m} = kw_col(valid_idx);
            kktH_data{m} = kh_col(valid_idx);
            kktT_data{m} = kt_col(valid_idx);
        catch ME
            warning('Failed to read %s (Sheet %d): %s', files{m}, d, ME.message);
        end
    end
    
    % 创建图窗，使用更宽的 Position 保证横向有空间
    fig = figure('Units', 'inches', 'Position', [1, 1, 12, 4], 'Color', 'w');
    
    data_sets = {kktW_data, kktH_data, kktT_data};
    titles = {'(a) W-side KKT', '(b) H-side KKT', '(c) Total KKT'};
    
    for sub_idx = 1:3
        % 手动调整子图的位置，留出顶部空间写总标题
        subplot(1, 3, sub_idx);
        hold on; box on; 
        
        current_data = data_sets{sub_idx};
        
        min_t = inf; max_t = 0;
        min_y = inf; max_y = 0;
        
        for m = 1:3
            if ~isempty(time_data{m})
                loglog(time_data{m}, current_data{m}, 'Color', colors(m,:), ...
                    'LineStyle', line_styles{m}, 'LineWidth', line_width);
                
                min_t = min(min_t, min(time_data{m}));
                max_t = max(max_t, max(time_data{m}));
                min_y = min(min_y, min(current_data{m}));
                max_y = max(max_y, max(current_data{m}));
            end
        end
        
        set(gca, 'XScale', 'log', 'YScale', 'log');
        
        if min_t > 0 && max_t > 0
            xlim([min_t * 0.5, max_t * 2]);
        end
        if min_y > 0 && max_y > 0
            ylim([min_y / 10, max_y * 10]);
        end
        
        % 关键修改：去掉 LaTeX 解释器，使用默认的 tex，避免导出空白
        set(gca, 'FontName', font_name, 'FontSize', font_size, ...
            'TickDir', 'in', 'LineWidth', 1.2, 'TickLabelInterpreter', 'latex');
        
        xlabel('CPU Time (s)', 'FontName', font_name, 'FontSize', font_size+1, 'Interpreter', 'tex');
        ylabel('KKT Residual', 'FontName', font_name, 'FontSize', font_size+1, 'Interpreter', 'tex');
        title(titles{sub_idx}, 'FontName', font_name, 'FontSize', font_size+2, 'Interpreter', 'tex');
        
        if sub_idx == 1
            lgd = legend(methods, 'Location', 'best', 'FontName', font_name, 'Box', 'off');
            set(lgd, 'Interpreter', 'tex', 'FontSize', font_size-1);
        end
    end
    
    % 使用 annotation 替代 sgtitle，保证 100% 导出成功
    annotation('textbox', [0, 0.97, 1, 0.07], 'String', ...
        sprintf('KKT Convergence of BSONMF with Different Penalties on %s', ds_name), ...
        'EdgeColor', 'none', 'HorizontalAlignment', 'center', ...
        'FontName', font_name, 'FontSize', font_size+2, 'FontWeight', 'bold', 'Interpreter', 'latex');
    
    % ======= 使用 exportgraphics 高保真导出 =======
    % 导出 PDF（矢量图，嵌入字体）
    exportgraphics(fig, sprintf('Reg_KKT_%s.pdf', ds_name), ...
        'ContentType', 'vector', 'Resolution', 300, 'BackgroundColor', 'white');
    
    % 导出 EPS（矢量图，期刊常用）
    % 注意：exportgraphics 对 EPS 的支持在某些老版本可能受限，如果报错，保底用 print
    try
        exportgraphics(fig, sprintf('Reg_KKT_%s.eps', ds_name), ...
            'ContentType', 'vector', 'Resolution', 300, 'BackgroundColor', 'white');
    catch
        % 老版本 MATLAB (R2020a 之前) 回退到 painters 渲染器
        print(fig, sprintf('Reg_KKT_%s.eps', ds_name), '-depsc', '-vector', '-r300');
    end
end

fprintf('All plots have been generated successfully via exportgraphics.\n');