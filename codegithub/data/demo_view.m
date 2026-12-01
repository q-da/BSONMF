% plot_siam_results.m
% Generate SIAM-style publication plots for SONMF experiments.

clear; clc; close all;

%% Configuration
datasets = {'COIL20', 'ORL', 'USPS', 'DrivFace'};
% 建议使用安全 tex 写法，避免 latex 编译失败
methods = {'BSONMF (Proposed)', 'MUSONMF', 'HALS-ASONMF', 'BPL-ASONMF'};
files = {'BSONMF_l1.xlsx', 'MUSONMF.xlsx', 'HALS_ASONMF.xlsx', 'BPL_ASONMF.xlsx'};

% 设置 SIAM 风格的全局字体与线型
font_name = 'Times New Roman';
font_size = 12;
line_width = 1.8;
colors = [0.85 0.33 0.10;  % 橙红 (Proposed)
          0.00 0.45 0.74;  % 蓝 (MU)
          0.47 0.67 0.19;  % 绿 (HALS)
          0.49 0.18 0.56]; % 紫 (BPL)
line_styles = {'-', '--', '-.', ':'};

%% Loop over datasets
for d = 1:length(datasets)
    ds_name = datasets{d};
    
    time_data = cell(1, 4);
    obj_data  = cell(1, 4);
    kkt_data  = cell(1, 4);
    min_time  = 1e5;
    max_time  = 0;
    min_kkt   = 1e5;
    max_obj   = 0;
    
    for m = 1:4
        try
            data = readmatrix(files{m}, 'Sheet', d);
            if isempty(data), continue; end
            
            % 强制转换为列向量
            t_col = data(:, 1);
            o_col = data(:, 2);
            k_col = data(:, 5);
            
            % 剔除 NaN，防止出错
            valid_idx = ~isnan(t_col) & ~isnan(o_col) & ~isnan(k_col);
            t_col = t_col(valid_idx);
            o_col = o_col(valid_idx);
            k_col = k_col(valid_idx);
            
            % 针对对数坐标，过滤掉时间 <= 0 的点
            log_valid_idx = t_col > 0;
            time_data{m} = t_col(log_valid_idx);
            obj_data{m}  = o_col(log_valid_idx);
            kkt_data{m}  = k_col(log_valid_idx);
            
            % 记录极值，方便设置坐标轴范围
            if ~isempty(time_data{m})
                min_time = min(min_time, min(time_data{m}));
                max_time = max(max_time, max(time_data{m}));
                max_obj  = max(max_obj,  max(obj_data{m}));
                
                valid_k = kkt_data{m}(kkt_data{m} > 0);
                if ~isempty(valid_k)
                    min_kkt = min(min_kkt, min(valid_k));
                end
            end
        catch ME
            warning('Failed to read %s (Sheet %d): %s', files{m}, d, ME.message);
        end
    end
    
    if max_time == 0, continue; end
    
    % ================= 绘图 1：目标函数 vs 时间 (Log-Log) =================
    fig1 = figure('Units', 'inches', 'Position', [1, 1, 6, 4.5], 'Color', 'w');
    hold on; box on; 
    
    for m = 1:4
        if ~isempty(time_data{m})
            valid_idx = obj_data{m} > 0; 
            plot(time_data{m}(valid_idx), obj_data{m}(valid_idx), ...
                'Color', colors(m,:), 'LineStyle', line_styles{m}, 'LineWidth', line_width);
        end
    end
    
    set(gca, 'XScale', 'log', 'YScale', 'log');
    set(gca, 'FontName', font_name, 'FontSize', font_size, ...
        'TickDir', 'in', 'LineWidth', 1.2, 'Layer', 'top', 'TickLabelInterpreter', 'tex');
    
    xlabel('CPU Time (seconds) - Log Scale', 'FontName', font_name, 'FontSize', font_size+2, 'Interpreter', 'tex');
    ylabel('Objective Function Value (Log Scale)', 'FontName', font_name, 'FontSize', font_size+2, 'Interpreter', 'tex');
    title(sprintf('Objective Value on %s', ds_name), 'FontName', font_name, 'FontSize', font_size+2, 'Interpreter', 'tex');
    
    valid_methods = methods(~cellfun('isempty', time_data));
    lgd1 = legend(valid_methods, 'Location', 'best', 'FontName', font_name, ...
        'FontSize', font_size-1, 'Box', 'off');
    set(lgd1, 'Interpreter', 'tex'); % 改用 tex 防止导出缺失
    
    xlim([min_time * 0.5, max_time * 2]);
    ylim([max(1e-4, max_obj * 1e-5), max_obj * 3]); 
    
    % 使用 exportgraphics 导出矢量图
    exportgraphics(fig1, sprintf('Obj_%s_log.pdf', ds_name), ...
        'ContentType', 'vector', 'Resolution', 300, 'BackgroundColor', 'white');
    exportgraphics(fig1, sprintf('Obj_%s_log.eps', ds_name), ...
        'ContentType', 'vector', 'Resolution', 300, 'BackgroundColor', 'white');
    
    % ================= 绘图 2：KKT 残差 vs 时间 (Log-Log) =================
    fig2 = figure('Units', 'inches', 'Position', [1, 1, 6, 4.5], 'Color', 'w');
    hold on; box on; 
    
    for m = 1:4
        if ~isempty(time_data{m})
            valid_idx = kkt_data{m} > 1e-16; 
            plot(time_data{m}(valid_idx), kkt_data{m}(valid_idx), ...
                'Color', colors(m,:), 'LineStyle', line_styles{m}, 'LineWidth', line_width);
        end
    end
    
    set(gca, 'XScale', 'log', 'YScale', 'log');
    set(gca, 'FontName', font_name, 'FontSize', font_size, ...
        'TickDir', 'in', 'LineWidth', 1.2, 'Layer', 'top', 'TickLabelInterpreter', 'tex');
    
    xlabel('CPU Time (seconds) - Log Scale', 'FontName', font_name, 'FontSize', font_size+2, 'Interpreter', 'tex');
    ylabel('KKT Residual (Log Scale)', 'FontName', font_name, 'FontSize', font_size+2, 'Interpreter', 'tex');
    title(sprintf('KKT Violation on %s', ds_name), 'FontName', font_name, 'FontSize', font_size+2, 'Interpreter', 'tex');
    
    lgd2 = legend(valid_methods, 'Location', 'best', 'FontName', font_name, ...
        'FontSize', font_size-1, 'Box', 'off');
    set(lgd2, 'Interpreter', 'tex');
 
    xlim([min_time * 0.5, max_time * 2]);
    ylim([min_kkt / 10, 1e5]); 
    
    % 使用 exportgraphics 导出矢量图
    exportgraphics(fig2, sprintf('KKT_%s_log.pdf', ds_name), ...
        'ContentType', 'vector', 'Resolution', 300, 'BackgroundColor', 'white');
    exportgraphics(fig2, sprintf('KKT_%s_log.eps', ds_name), ...
        'ContentType', 'vector', 'Resolution', 300, 'BackgroundColor', 'white');
end

fprintf('All plots with Log-Scale axes have been generated successfully using exportgraphics.\n');